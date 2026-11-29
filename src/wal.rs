use std::{
    collections::{BTreeMap, HashSet},
    fs::{File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicU64, Ordering},
        mpsc,
    },
    thread::{self, JoinHandle},
};

use crate::{
    checksum::{FxHashMap, crc32c},
    dql_err,
    error::{DqlResult, ErrorCode},
    storage::{BufferPool, PageStore, PageType, SlottedPage},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum WalRecordType {
    Begin = 1,
    Insert = 2,
    Update = 3,
    Delete = 4,
    Commit = 5,
    Rollback = 6,
    Checkpoint = 7,
    Clr = 8,
    PageInit = 9,
    /// Physical page pruning by VACUUM. `redo_data` is a list of little-endian `u16` slot IDs
    /// that were removed before the page was compacted. Not part of any transaction (txn_id 0).
    PageVacuum = 10,
}

impl WalRecordType {
    fn from_u8(value: u8) -> DqlResult<Self> {
        match value {
            1 => Ok(Self::Begin),
            2 => Ok(Self::Insert),
            3 => Ok(Self::Update),
            4 => Ok(Self::Delete),
            5 => Ok(Self::Commit),
            6 => Ok(Self::Rollback),
            7 => Ok(Self::Checkpoint),
            8 => Ok(Self::Clr),
            9 => Ok(Self::PageInit),
            10 => Ok(Self::PageVacuum),
            _ => Err(dql_err!(
                ErrorCode::WalError,
                "wal_record_type",
                "invalid WAL record type {}",
                value
            )),
        }
    }
}

pub const WAL_RECORD_HEADER_SIZE: usize = 43;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WalRecord {
    pub lsn: u64,
    pub prev_lsn: u64,
    pub txn_id: u64,
    pub record_type: WalRecordType,
    pub table_id: u32,
    pub page_id: u32,
    pub slot_id: u16,
    pub redo_data: Vec<u8>,
    pub undo_data: Vec<u8>,
    pub checksum: u32,
}

impl WalRecord {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(
            WAL_RECORD_HEADER_SIZE + self.redo_data.len() + self.undo_data.len() + 4,
        );
        out.extend_from_slice(&self.lsn.to_le_bytes());
        out.extend_from_slice(&self.prev_lsn.to_le_bytes());
        out.extend_from_slice(&self.txn_id.to_le_bytes());
        out.push(self.record_type as u8);
        out.extend_from_slice(&self.table_id.to_le_bytes());
        out.extend_from_slice(&self.page_id.to_le_bytes());
        out.extend_from_slice(&self.slot_id.to_le_bytes());
        out.extend_from_slice(&(self.redo_data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.undo_data.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.redo_data);
        out.extend_from_slice(&self.undo_data);
        let checksum = crc32c(&out);
        out.extend_from_slice(&checksum.to_le_bytes());
        out
    }

    pub fn decode(bytes: &[u8]) -> DqlResult<(Self, usize)> {
        if bytes.len() < WAL_RECORD_HEADER_SIZE + 4 {
            return Err(dql_err!(
                ErrorCode::WalError,
                "wal::decode",
                "record too short"
            ));
        }
        let lsn = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
        let prev_lsn = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
        let txn_id = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
        let record_type = WalRecordType::from_u8(bytes[24])?;
        let table_id = u32::from_le_bytes(bytes[25..29].try_into().unwrap());
        let page_id = u32::from_le_bytes(bytes[29..33].try_into().unwrap());
        let slot_id = u16::from_le_bytes(bytes[33..35].try_into().unwrap());
        let redo_len = u32::from_le_bytes(bytes[35..39].try_into().unwrap()) as usize;
        let undo_len = u32::from_le_bytes(bytes[39..43].try_into().unwrap()) as usize;
        let total = WAL_RECORD_HEADER_SIZE
            .checked_add(redo_len)
            .and_then(|v| v.checked_add(undo_len))
            .and_then(|v| v.checked_add(4))
            .ok_or_else(|| dql_err!(ErrorCode::WalError, "wal::decode", "length overflow"))?;
        if bytes.len() < total {
            return Err(dql_err!(
                ErrorCode::WalError,
                "wal::decode",
                "truncated WAL record"
            ));
        }
        let redo_start = WAL_RECORD_HEADER_SIZE;
        let undo_start = redo_start + redo_len;
        let checksum = u32::from_le_bytes(bytes[total - 4..total].try_into().unwrap());
        let actual = crc32c(&bytes[..total - 4]);
        if checksum != actual {
            return Err(dql_err!(
                ErrorCode::WalError,
                "wal::decode",
                "WAL checksum mismatch at LSN {}",
                lsn
            ));
        }
        Ok((
            Self {
                lsn,
                prev_lsn,
                txn_id,
                record_type,
                table_id,
                page_id,
                slot_id,
                redo_data: bytes[redo_start..redo_start + redo_len].to_vec(),
                undo_data: bytes[undo_start..undo_start + undo_len].to_vec(),
                checksum,
            },
            total,
        ))
    }

    /// Encode ARIES Checkpoint payload containing Active Transaction Table and Dirty Page Table.
    pub fn encode_checkpoint_payload(
        active_txns: &BTreeMap<u64, u64>,
        dirty_pages: &FxHashMap<u32, u64>,
    ) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + active_txns.len() * 16 + dirty_pages.len() * 12);
        out.extend_from_slice(&(active_txns.len() as u32).to_le_bytes());
        for (&txn_id, &last_lsn) in active_txns {
            out.extend_from_slice(&txn_id.to_le_bytes());
            out.extend_from_slice(&last_lsn.to_le_bytes());
        }
        out.extend_from_slice(&(dirty_pages.len() as u32).to_le_bytes());
        for (&page_id, &rec_lsn) in dirty_pages {
            out.extend_from_slice(&page_id.to_le_bytes());
            out.extend_from_slice(&rec_lsn.to_le_bytes());
        }
        out
    }

    pub fn decode_checkpoint_payload(
        bytes: &[u8],
    ) -> DqlResult<(BTreeMap<u64, u64>, FxHashMap<u32, u64>)> {
        let mut cursor = 0usize;
        if bytes.len() < 4 {
            return Ok((BTreeMap::new(), FxHashMap::default()));
        }
        let att_len = u32::from_le_bytes(bytes[cursor..cursor + 4].try_into().unwrap()) as usize;
        cursor += 4;
        let mut active_txns = BTreeMap::new();
        for _ in 0..att_len {
            if cursor + 16 > bytes.len() {
                return Err(dql_err!(
                    ErrorCode::WalError,
                    "wal::decode_checkpoint",
                    "truncated ATT"
                ));
            }
            let txn_id = u64::from_le_bytes(bytes[cursor..cursor + 8].try_into().unwrap());
            let last_lsn = u64::from_le_bytes(bytes[cursor + 8..cursor + 16].try_into().unwrap());
            cursor += 16;
            active_txns.insert(txn_id, last_lsn);
        }
        if cursor + 4 > bytes.len() {
            return Err(dql_err!(
                ErrorCode::WalError,
                "wal::decode_checkpoint",
                "truncated DPT header"
            ));
        }
        let dpt_len = u32::from_le_bytes(bytes[cursor..cursor + 4].try_into().unwrap()) as usize;
        cursor += 4;
        let mut dirty_pages = FxHashMap::default();
        for _ in 0..dpt_len {
            if cursor + 12 > bytes.len() {
                return Err(dql_err!(
                    ErrorCode::WalError,
                    "wal::decode_checkpoint",
                    "truncated DPT"
                ));
            }
            let page_id = u32::from_le_bytes(bytes[cursor..cursor + 4].try_into().unwrap());
            let rec_lsn = u64::from_le_bytes(bytes[cursor + 4..cursor + 12].try_into().unwrap());
            cursor += 12;
            dirty_pages.insert(page_id, rec_lsn);
        }
        Ok((active_txns, dirty_pages))
    }

    /// Encode a list of vacuumed `slot_id`s for a `PageVacuum` WAL record.
    pub fn encode_vacuum_slots(slots: &[u16]) -> Vec<u8> {
        let mut out = Vec::with_capacity(slots.len() * 2);
        for &s in slots {
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    /// Decode a list of vacuumed `slot_id`s from a `PageVacuum` WAL record.
    pub fn decode_vacuum_slots(bytes: &[u8]) -> DqlResult<Vec<u16>> {
        if !bytes.len().is_multiple_of(2) {
            return Err(dql_err!(
                ErrorCode::WalError,
                "wal::decode_vacuum_slots",
                "odd vacuum payload length {}",
                bytes.len()
            ));
        }
        let mut out = Vec::with_capacity(bytes.len() / 2);
        for i in (0..bytes.len()).step_by(2) {
            out.push(u16::from_le_bytes([bytes[i], bytes[i + 1]]));
        }
        Ok(out)
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RecoveryState {
    /// Active (uncommitted / loser) transactions mapped to their latest LSN.
    pub active_txns: BTreeMap<u64, u64>,
    pub committed_txns: HashSet<u64>,
    pub aborted_txns: HashSet<u64>,
    /// Dirty page table: `page_id -> rec_lsn` (earliest LSN that dirtied the page).
    pub dirty_pages: FxHashMap<u32, u64>,
    pub max_txn_id: u64,
    pub max_lsn: u64,
    pub redo_applied: usize,
    pub undo_applied: usize,
    pub truncated_tail_bytes: usize,
}

#[derive(Debug)]
pub struct WalManager {
    shared: Arc<SharedState>,
    flushed_lsn: Arc<AtomicU64>,
    writer: Option<JoinHandle<()>>,
    path: PathBuf,
    sync_on_commit: bool,
}

#[derive(Debug)]
struct SharedState {
    mutex: Mutex<WriterState>,
    condvar: Condvar,
}

#[derive(Debug)]
struct WriterState {
    next_lsn: u64,
    queue: Vec<PendingWrite>,
    shutdown: bool,
}

#[derive(Debug)]
struct PendingWrite {
    bytes: Vec<u8>,
    sync: bool,
    ack: Option<mpsc::SyncSender<DqlResult<u64>>>,
    lsn: u64,
}

impl WalManager {
    pub fn open(path: impl AsRef<Path>) -> DqlResult<Self> {
        Self::open_with_options(path, true)
    }

    pub fn open_with_options(path: impl AsRef<Path>, sync_on_commit: bool) -> DqlResult<Self> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|err| {
                dql_err!(
                    ErrorCode::WalError,
                    "wal_manager::open",
                    "create wal dir failed: {}",
                    err
                )
            })?;
        }
        let (records, _) = read_valid_records_and_repair(&path)?;
        let existing_lsn = records.last().map(|r| r.lsn).unwrap_or(0);
        let flushed_lsn = Arc::new(AtomicU64::new(existing_lsn));
        let shared = Arc::new(SharedState {
            mutex: Mutex::new(WriterState {
                next_lsn: existing_lsn + 1,
                queue: Vec::new(),
                shutdown: false,
            }),
            condvar: Condvar::new(),
        });
        let writer_shared = Arc::clone(&shared);
        let writer_flushed = Arc::clone(&flushed_lsn);
        let writer_path = path.clone();
        let writer = thread::spawn(move || writer_loop(writer_path, writer_shared, writer_flushed));
        Ok(Self {
            shared,
            flushed_lsn,
            writer: Some(writer),
            path,
            sync_on_commit,
        })
    }

    #[inline]
    pub fn flushed_lsn(&self) -> u64 {
        self.flushed_lsn.load(Ordering::Acquire)
    }

    /// Append a WAL record asynchronously to the writer queue without blocking on fsync.
    /// Used for non-commit DML records; durability barrier happens on `COMMIT` or `flush()`.
    pub fn append(&self, mut record: WalRecord) -> DqlResult<u64> {
        let mut state =
            self.shared.mutex.lock().map_err(|_| {
                dql_err!(ErrorCode::Internal, "wal_manager::append", "lock poisoned")
            })?;
        record.lsn = state.next_lsn;
        state.next_lsn += 1;
        let bytes = record.encode();
        let lsn = record.lsn;
        state.queue.push(PendingWrite {
            bytes,
            sync: false,
            ack: None,
            lsn,
        });
        self.shared.condvar.notify_one();
        Ok(lsn)
    }

    /// Append a WAL record and block until it (and all prior queued records in the group-commit batch)
    /// are durably written (and `fdatasync`'d when `sync_on_commit` is enabled).
    pub fn append_and_flush(&self, mut record: WalRecord) -> DqlResult<u64> {
        let (tx, rx) = mpsc::sync_channel(1);
        let lsn = {
            let mut state = self.shared.mutex.lock().map_err(|_| {
                dql_err!(
                    ErrorCode::Internal,
                    "wal_manager::append_and_flush",
                    "lock poisoned"
                )
            })?;
            record.lsn = state.next_lsn;
            state.next_lsn += 1;
            let bytes = record.encode();
            let lsn = record.lsn;
            state.queue.push(PendingWrite {
                bytes,
                sync: self.sync_on_commit,
                ack: Some(tx),
                lsn,
            });
            self.shared.condvar.notify_one();
            lsn
        };
        rx.recv().map_err(|_| {
            dql_err!(
                ErrorCode::WalError,
                "wal_manager::append_and_flush",
                "writer thread stopped"
            )
        })??;
        Ok(lsn)
    }

    /// Force all previously queued WAL records to disk (enforces WAL-before-data rule before page flush).
    pub fn flush(&self) -> DqlResult<u64> {
        let (tx, rx) = mpsc::sync_channel(1);
        {
            let mut state = self.shared.mutex.lock().map_err(|_| {
                dql_err!(ErrorCode::Internal, "wal_manager::flush", "lock poisoned")
            })?;
            let current_lsn = state.next_lsn.saturating_sub(1);
            if state.queue.is_empty() && self.flushed_lsn.load(Ordering::Acquire) >= current_lsn {
                return Ok(current_lsn);
            }
            state.queue.push(PendingWrite {
                bytes: Vec::new(),
                sync: true,
                ack: Some(tx),
                lsn: current_lsn,
            });
            self.shared.condvar.notify_one();
        }
        rx.recv().map_err(|_| {
            dql_err!(
                ErrorCode::WalError,
                "wal_manager::flush",
                "writer thread stopped"
            )
        })?
    }

    pub fn write_checkpoint(
        &self,
        active_txns: &BTreeMap<u64, u64>,
        dirty_pages: &FxHashMap<u32, u64>,
    ) -> DqlResult<u64> {
        let payload = WalRecord::encode_checkpoint_payload(active_txns, dirty_pages);
        self.append_and_flush(WalRecord {
            lsn: 0,
            prev_lsn: 0,
            txn_id: 0,
            record_type: WalRecordType::Checkpoint,
            table_id: 0,
            page_id: 0,
            slot_id: 0,
            redo_data: payload,
            undo_data: Vec::new(),
            checksum: 0,
        })
    }

    pub fn read_all(&self) -> DqlResult<Vec<WalRecord>> {
        self.flush()?;
        let (records, _) = read_valid_records_and_repair(&self.path)?;
        Ok(records)
    }

    /// ARIES Phase 1 (Analysis): reconstruct Active Transaction Table, Committed/Aborted Txns, and Dirty Page Table.
    pub fn analyze(&self) -> DqlResult<RecoveryState> {
        self.flush()?;
        let (records, truncated_tail_bytes) = read_valid_records_and_repair(&self.path)?;
        let mut state = RecoveryState {
            truncated_tail_bytes,
            ..RecoveryState::default()
        };

        // Find last valid checkpoint to seed ATT & DPT (or scan from beginning).
        let mut start_idx = 0usize;
        for (idx, rec) in records.iter().enumerate() {
            state.max_txn_id = state.max_txn_id.max(rec.txn_id);
            state.max_lsn = state.max_lsn.max(rec.lsn);
            if rec.record_type == WalRecordType::Commit {
                state.committed_txns.insert(rec.txn_id);
            } else if rec.record_type == WalRecordType::Rollback {
                state.aborted_txns.insert(rec.txn_id);
            }
            if rec.record_type == WalRecordType::Checkpoint
                && let Ok((att, dpt)) = WalRecord::decode_checkpoint_payload(&rec.redo_data)
            {
                state.active_txns = att;
                state.dirty_pages = dpt;
                start_idx = idx + 1;
            }
        }

        for record in &records[start_idx..] {
            state.max_txn_id = state.max_txn_id.max(record.txn_id);
            state.max_lsn = state.max_lsn.max(record.lsn);
            match record.record_type {
                WalRecordType::Begin => {
                    state.active_txns.insert(record.txn_id, record.lsn);
                }
                WalRecordType::Commit => {
                    state.active_txns.remove(&record.txn_id);
                    state.committed_txns.insert(record.txn_id);
                }
                WalRecordType::Rollback => {
                    state.active_txns.remove(&record.txn_id);
                    state.aborted_txns.insert(record.txn_id);
                }
                WalRecordType::Insert
                | WalRecordType::Update
                | WalRecordType::Delete
                | WalRecordType::Clr => {
                    // Always update active transaction's last_lsn (fixes bug where or_insert froze at first LSN!).
                    state.active_txns.insert(record.txn_id, record.lsn);
                    if record.page_id != 0 {
                        state
                            .dirty_pages
                            .entry(record.page_id)
                            .or_insert(record.lsn);
                    }
                }
                WalRecordType::PageInit | WalRecordType::PageVacuum => {
                    if record.page_id != 0 {
                        state
                            .dirty_pages
                            .entry(record.page_id)
                            .or_insert(record.lsn);
                    }
                }
                WalRecordType::Checkpoint => {}
            }
        }
        Ok(state)
    }

    /// Backwards-compatible alias for Analysis phase.
    pub fn recover(&self) -> DqlResult<RecoveryState> {
        self.analyze()
    }

    /// Full 3-Phase ARIES Crash Recovery (Analysis -> Redo "Repeating History" -> Undo Losers with CLRs).
    pub fn recover_into_buffer_pool<S: PageStore>(
        &self,
        pool: &mut BufferPool<S>,
        page_size: usize,
    ) -> DqlResult<RecoveryState> {
        self.flush()?;
        let (records, truncated_tail_bytes) = read_valid_records_and_repair(&self.path)?;
        let mut state = self.analyze()?;
        state.truncated_tail_bytes = truncated_tail_bytes;
        if records.is_empty() {
            return Ok(state);
        }

        // Index records by LSN for O(1) prev_lsn traversal during Undo.
        let mut by_lsn: FxHashMap<u64, &WalRecord> = FxHashMap::default();
        for rec in &records {
            by_lsn.insert(rec.lsn, rec);
        }

        // Phase 2: REDO ("Repeating History") starting from smallest rec_lsn in DPT.
        let redo_start_lsn = state.dirty_pages.values().copied().min().unwrap_or(1);
        for rec in &records {
            if rec.lsn < redo_start_lsn {
                continue;
            }
            match rec.record_type {
                WalRecordType::PageInit => {
                    let exists = pool.with_page(rec.page_id, |_| Ok(()))?.is_some();
                    if !exists {
                        let mut page =
                            SlottedPage::new(rec.page_id, PageType::Data, rec.table_id, page_size)?;
                        page.set_lsn(rec.lsn)?;
                        pool.insert_page(page)?;
                        state.redo_applied += 1;
                    }
                }
                WalRecordType::Insert
                | WalRecordType::Update
                | WalRecordType::Delete
                | WalRecordType::Clr
                | WalRecordType::PageVacuum => {
                    if rec.page_id == 0 {
                        continue;
                    }
                    // Ensure page exists (it might have been allocated right before crash).
                    let exists = pool.with_page(rec.page_id, |_| Ok(()))?.is_some();
                    if !exists {
                        let page =
                            SlottedPage::new(rec.page_id, PageType::Data, rec.table_id, page_size)?;
                        pool.insert_page(page)?;
                    }
                    let page_lsn = pool.with_page(rec.page_id, |p| Ok(p.lsn()))?.unwrap_or(0);
                    if page_lsn >= rec.lsn {
                        continue; // Already reflected on disk!
                    }
                    pool.with_page_mut(rec.page_id, |page| {
                        apply_redo_to_page(page, rec)?;
                        page.set_lsn(rec.lsn)?;
                        Ok(())
                    })?;
                    state.redo_applied += 1;
                }
                _ => {}
            }
        }

        // Phase 3: UNDO all loser (uncommitted) transactions in reverse LSN order, writing CLRs.
        let losers: Vec<(u64, u64)> = state
            .active_txns
            .iter()
            .map(|(&txn_id, &last_lsn)| (txn_id, last_lsn))
            .collect();
        for (txn_id, mut cur_lsn) in losers {
            let mut last_clr_lsn = cur_lsn;
            while cur_lsn != 0 {
                let Some(rec) = by_lsn.get(&cur_lsn).copied() else {
                    break;
                };
                match rec.record_type {
                    WalRecordType::Insert | WalRecordType::Update | WalRecordType::Delete
                        if rec.page_id != 0 =>
                    {
                        let clr_lsn = self.append(WalRecord {
                            lsn: 0,
                            prev_lsn: last_clr_lsn,
                            txn_id,
                            record_type: WalRecordType::Clr,
                            table_id: rec.table_id,
                            page_id: rec.page_id,
                            slot_id: rec.slot_id,
                            redo_data: rec.undo_data.clone(),
                            undo_data: Vec::new(),
                            checksum: 0,
                        })?;
                        last_clr_lsn = clr_lsn;
                        let exists = pool.with_page(rec.page_id, |_| Ok(()))?.is_some();
                        if exists {
                            pool.with_page_mut(rec.page_id, |page| {
                                apply_undo_to_page(page, rec)?;
                                page.set_lsn(clr_lsn)?;
                                Ok(())
                            })?;
                        }
                        state.undo_applied += 1;
                    }
                    _ => {}
                }
                cur_lsn = rec.prev_lsn;
            }
            let _ = self.append_and_flush(WalRecord {
                lsn: 0,
                prev_lsn: last_clr_lsn,
                txn_id,
                record_type: WalRecordType::Rollback,
                table_id: 0,
                page_id: 0,
                slot_id: 0,
                redo_data: Vec::new(),
                undo_data: Vec::new(),
                checksum: 0,
            })?;
            state.active_txns.remove(&txn_id);
            state.aborted_txns.insert(txn_id);
        }

        pool.flush_all()?;
        Ok(state)
    }

    /// Full 3-Phase ARIES Crash Recovery directly into a concurrent [`crate::storage::ShardedBufferPool`].
    pub fn recover_into_sharded_pool<S: PageStore>(
        &self,
        pool: &crate::storage::ShardedBufferPool<S>,
        page_size: usize,
    ) -> DqlResult<RecoveryState> {
        self.flush()?;
        let (records, truncated_tail_bytes) = read_valid_records_and_repair(&self.path)?;
        let mut state = self.analyze()?;
        state.truncated_tail_bytes = truncated_tail_bytes;
        if records.is_empty() {
            return Ok(state);
        }

        let mut by_lsn: FxHashMap<u64, &WalRecord> = FxHashMap::default();
        for rec in &records {
            by_lsn.insert(rec.lsn, rec);
        }

        // Phase 2: REDO ("Repeating History")
        let redo_start_lsn = state.dirty_pages.values().copied().min().unwrap_or(1);
        for rec in &records {
            if rec.lsn < redo_start_lsn {
                continue;
            }
            match rec.record_type {
                WalRecordType::PageInit => {
                    if pool.with_page(rec.page_id, |_| Ok(()))?.is_none() {
                        let mut page =
                            SlottedPage::new(rec.page_id, PageType::Data, rec.table_id, page_size)?;
                        page.set_lsn(rec.lsn)?;
                        pool.insert_page(page)?;
                        state.redo_applied += 1;
                    }
                }
                WalRecordType::Insert
                | WalRecordType::Update
                | WalRecordType::Delete
                | WalRecordType::Clr
                | WalRecordType::PageVacuum => {
                    if rec.page_id == 0 {
                        continue;
                    }
                    if pool.with_page(rec.page_id, |_| Ok(()))?.is_none() {
                        let page =
                            SlottedPage::new(rec.page_id, PageType::Data, rec.table_id, page_size)?;
                        pool.insert_page(page)?;
                    }
                    let page_lsn = pool.with_page(rec.page_id, |p| Ok(p.lsn()))?.unwrap_or(0);
                    if page_lsn >= rec.lsn {
                        continue;
                    }
                    pool.with_page_mut(rec.page_id, |page| {
                        apply_redo_to_page(page, rec)?;
                        page.set_lsn(rec.lsn)?;
                        Ok(())
                    })?;
                    state.redo_applied += 1;
                }
                _ => {}
            }
        }

        // Phase 3: UNDO losers with CLRs
        let losers: Vec<(u64, u64)> = state
            .active_txns
            .iter()
            .map(|(&txn_id, &last_lsn)| (txn_id, last_lsn))
            .collect();
        for (txn_id, mut cur_lsn) in losers {
            let mut last_clr_lsn = cur_lsn;
            while cur_lsn != 0 {
                let Some(rec) = by_lsn.get(&cur_lsn).copied() else {
                    break;
                };
                match rec.record_type {
                    WalRecordType::Insert | WalRecordType::Update | WalRecordType::Delete
                        if rec.page_id != 0 =>
                    {
                        let clr_lsn = self.append(WalRecord {
                            lsn: 0,
                            prev_lsn: last_clr_lsn,
                            txn_id,
                            record_type: WalRecordType::Clr,
                            table_id: rec.table_id,
                            page_id: rec.page_id,
                            slot_id: rec.slot_id,
                            redo_data: rec.undo_data.clone(),
                            undo_data: Vec::new(),
                            checksum: 0,
                        })?;
                        last_clr_lsn = clr_lsn;
                        if pool.with_page(rec.page_id, |_| Ok(()))?.is_some() {
                            pool.with_page_mut(rec.page_id, |page| {
                                apply_undo_to_page(page, rec)?;
                                page.set_lsn(clr_lsn)?;
                                Ok(())
                            })?;
                        }
                        state.undo_applied += 1;
                    }
                    _ => {}
                }
                cur_lsn = rec.prev_lsn;
            }
            let _ = self.append_and_flush(WalRecord {
                lsn: 0,
                prev_lsn: last_clr_lsn,
                txn_id,
                record_type: WalRecordType::Rollback,
                table_id: 0,
                page_id: 0,
                slot_id: 0,
                redo_data: Vec::new(),
                undo_data: Vec::new(),
                checksum: 0,
            })?;
            state.active_txns.remove(&txn_id);
            state.aborted_txns.insert(txn_id);
        }

        pool.flush_all()?;
        Ok(state)
    }
}

fn apply_redo_to_page(page: &mut SlottedPage, rec: &WalRecord) -> DqlResult<()> {
    let result = if rec.record_type == WalRecordType::PageVacuum {
        let slots = WalRecord::decode_vacuum_slots(&rec.redo_data)?;
        for slot_id in slots {
            if page.get_slot(slot_id)?.is_some() {
                page.delete_record(slot_id)?;
            }
        }
        page.compact()
    } else if rec.redo_data.is_empty() {
        // Empty redo_data represents physical slot deletion (e.g. CLR undoing an Insert).
        if page.get_slot(rec.slot_id)?.is_some() {
            page.delete_record(rec.slot_id)
        } else {
            Ok(())
        }
    } else {
        // Full tuple image redo (works for Insert, Update, MVCC Delete xmax patch, and CLR).
        page.restore_slot(rec.slot_id, &rec.redo_data)
    };
    result.map_err(|err| {
        dql_err!(
            err.error_code,
            "wal::redo",
            "redo failed at LSN {} ({:?}, page {}, slot {}): {}",
            rec.lsn,
            rec.record_type,
            rec.page_id,
            rec.slot_id,
            err.message
        )
    })
}

fn apply_undo_to_page(page: &mut SlottedPage, rec: &WalRecord) -> DqlResult<()> {
    let result = if rec.undo_data.is_empty() {
        // Undo of Insert removes the inserted tuple slot.
        if page.get_slot(rec.slot_id)?.is_some() {
            page.delete_record(rec.slot_id)
        } else {
            Ok(())
        }
    } else {
        // Undo of Delete/Update restores the before-image bytes.
        page.restore_slot(rec.slot_id, &rec.undo_data)
    };
    result.map_err(|err| {
        dql_err!(
            err.error_code,
            "wal::undo",
            "undo failed at LSN {} ({:?}, page {}, slot {}): {}",
            rec.lsn,
            rec.record_type,
            rec.page_id,
            rec.slot_id,
            err.message
        )
    })
}

impl Drop for WalManager {
    fn drop(&mut self) {
        if let Ok(mut state) = self.shared.mutex.lock() {
            state.shutdown = true;
            self.shared.condvar.notify_one();
        }
        if let Some(handle) = self.writer.take() {
            let _ = handle.join();
        }
    }
}

fn writer_loop(path: PathBuf, shared: Arc<SharedState>, flushed_lsn: Arc<AtomicU64>) {
    let mut file = match OpenOptions::new()
        .create(true)
        .append(true)
        .read(true)
        .open(&path)
    {
        Ok(file) => file,
        Err(_) => return,
    };
    loop {
        let batch = {
            let mut state = match shared.mutex.lock() {
                Ok(guard) => guard,
                Err(_) => return,
            };
            while state.queue.is_empty() && !state.shutdown {
                state = match shared.condvar.wait(state) {
                    Ok(guard) => guard,
                    Err(_) => return,
                };
            }
            if state.shutdown && state.queue.is_empty() {
                return;
            }
            std::mem::take(&mut state.queue)
        };
        let needs_sync = batch.iter().any(|p| p.sync);
        let max_lsn = batch.iter().map(|p| p.lsn).max().unwrap_or(0);
        let result = write_batch(&mut file, &batch, needs_sync);
        if result.is_ok() && max_lsn > 0 {
            flushed_lsn.fetch_max(max_lsn, Ordering::Release);
        }
        for pending in batch {
            if let Some(ack) = pending.ack {
                let send_result = result
                    .as_ref()
                    .map(|_| pending.lsn)
                    .map_err(|err| err.clone());
                let _ = ack.send(send_result);
            }
        }
    }
}

fn write_batch(file: &mut File, batch: &[PendingWrite], sync: bool) -> DqlResult<()> {
    // Coalesce contiguous batch writes into one buffer to minimize write() syscalls.
    let total_bytes: usize = batch.iter().map(|p| p.bytes.len()).sum();
    if total_bytes > 0 {
        let mut combined = Vec::with_capacity(total_bytes);
        for pending in batch {
            combined.extend_from_slice(&pending.bytes);
        }
        file.write_all(&combined).map_err(|err| {
            dql_err!(
                ErrorCode::WalError,
                "wal_writer::write_batch",
                "write failed: {}",
                err
            )
        })?;
    }
    if sync {
        file.sync_data().map_err(|err| {
            dql_err!(
                ErrorCode::WalError,
                "wal_writer::write_batch",
                "fdatasync failed: {}",
                err
            )
        })?;
    }
    Ok(())
}

/// Torn-write safe WAL reader: stops cleanly at any truncated/corrupt tail record left by a crash
/// and truncates the invalid tail bytes so future appends remain cleanly aligned.
fn read_valid_records_and_repair(path: &Path) -> DqlResult<(Vec<WalRecord>, usize)> {
    if !path.exists() {
        let _ = File::create(path).map_err(|err| {
            dql_err!(
                ErrorCode::WalError,
                "wal::read_all",
                "create failed: {}",
                err
            )
        })?;
        return Ok((Vec::new(), 0));
    }
    let bytes = {
        let mut file = File::open(path).map_err(|err| {
            dql_err!(ErrorCode::WalError, "wal::read_all", "open failed: {}", err)
        })?;
        let mut buf = Vec::new();
        file.read_to_end(&mut buf).map_err(|err| {
            dql_err!(ErrorCode::WalError, "wal::read_all", "read failed: {}", err)
        })?;
        buf
    };

    let mut records = Vec::new();
    let mut offset = 0usize;
    while offset < bytes.len() {
        match WalRecord::decode(&bytes[offset..]) {
            Ok((record, consumed)) => {
                records.push(record);
                offset += consumed;
            }
            Err(_) => {
                // Torn tail write from an abrupt crash: truncate file to last valid record boundary.
                let truncated = bytes.len() - offset;
                if let Ok(file) = OpenOptions::new().write(true).truncate(false).open(path) {
                    let _ = file.set_len(offset as u64);
                    let _ = file.sync_data();
                }
                return Ok((records, truncated));
            }
        }
    }
    Ok((records, 0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::MemoryPageStore;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_path(name: &str) -> PathBuf {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("{}_{}.wal", name, stamp))
    }

    #[test]
    fn aries_full_redo_and_undo_recovery_with_torn_tail() {
        let path = temp_path("dappsql_aries");
        let wal = WalManager::open(&path).unwrap();

        // Txn 1 (committed): inserts "committed_row" into page 1 slot 0.
        let l1 = wal
            .append(WalRecord {
                lsn: 0,
                prev_lsn: 0,
                txn_id: 1,
                record_type: WalRecordType::Begin,
                table_id: 0,
                page_id: 0,
                slot_id: 0,
                redo_data: Vec::new(),
                undo_data: Vec::new(),
                checksum: 0,
            })
            .unwrap();
        let l2 = wal
            .append(WalRecord {
                lsn: 0,
                prev_lsn: l1,
                txn_id: 1,
                record_type: WalRecordType::Insert,
                table_id: 10,
                page_id: 1,
                slot_id: 0,
                redo_data: b"committed_row".to_vec(),
                undo_data: Vec::new(),
                checksum: 0,
            })
            .unwrap();
        wal.append_and_flush(WalRecord {
            lsn: 0,
            prev_lsn: l2,
            txn_id: 1,
            record_type: WalRecordType::Commit,
            table_id: 0,
            page_id: 0,
            slot_id: 0,
            redo_data: Vec::new(),
            undo_data: Vec::new(),
            checksum: 0,
        })
        .unwrap();

        // Txn 2 (uncommitted loser): inserts "uncommitted_row" into page 1 slot 1, then crashes!
        let l4 = wal
            .append(WalRecord {
                lsn: 0,
                prev_lsn: 0,
                txn_id: 2,
                record_type: WalRecordType::Begin,
                table_id: 0,
                page_id: 0,
                slot_id: 0,
                redo_data: Vec::new(),
                undo_data: Vec::new(),
                checksum: 0,
            })
            .unwrap();
        wal.append_and_flush(WalRecord {
            lsn: 0,
            prev_lsn: l4,
            txn_id: 2,
            record_type: WalRecordType::Insert,
            table_id: 10,
            page_id: 1,
            slot_id: 1,
            redo_data: b"uncommitted_row".to_vec(),
            undo_data: Vec::new(),
            checksum: 0,
        })
        .unwrap();
        drop(wal);

        // Append torn/garbage bytes to simulate mid-write power failure.
        {
            let mut f = OpenOptions::new().append(true).open(&path).unwrap();
            f.write_all(&[0xDE, 0xAD, 0xBE, 0xEF, 0x01]).unwrap();
        }

        // Reopen WAL and run full ARIES recovery against an empty post-crash BufferPool.
        let wal = WalManager::open(&path).unwrap();
        let mut pool = BufferPool::new(16, 2, MemoryPageStore::default());
        let state = wal.recover_into_buffer_pool(&mut pool, 4096).unwrap();

        assert!(state.committed_txns.contains(&1));
        assert!(state.aborted_txns.contains(&2));
        assert!(state.active_txns.is_empty());
        assert!(state.redo_applied >= 2);
        assert_eq!(state.undo_applied, 1);

        // Slot 0 ("committed_row") must be present; slot 1 ("uncommitted_row") must be undone!
        let s0 = pool
            .with_page(1, |p| Ok(p.read_record_slice(0)?.map(|s| s.to_vec())))
            .unwrap()
            .unwrap();
        let s1 = pool
            .with_page(1, |p| Ok(p.read_record_slice(1)?.map(|s| s.to_vec())))
            .unwrap()
            .unwrap();
        assert_eq!(s0.as_deref(), Some(b"committed_row".as_slice()));
        assert_eq!(s1, None);

        let _ = std::fs::remove_file(path);
    }
}
