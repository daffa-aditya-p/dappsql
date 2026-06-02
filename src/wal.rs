use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fs::{File, OpenOptions},
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::{Arc, Condvar, Mutex, mpsc},
    thread::{self, JoinHandle},
};

use crate::{
    dql_err,
    error::{DqlResult, ErrorCode},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WalRecordType {
    Begin = 1,
    Insert = 2,
    Update = 3,
    Delete = 4,
    Commit = 5,
    Rollback = 6,
    Checkpoint = 7,
    Clr = 8,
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
            _ => Err(dql_err!(
                ErrorCode::WalError,
                "wal_record_type",
                "invalid WAL record type {}",
                value
            )),
        }
    }
}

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
        let mut out = Vec::with_capacity(43 + self.redo_data.len() + self.undo_data.len());
        out.extend_from_slice(&self.lsn.to_be_bytes());
        out.extend_from_slice(&self.prev_lsn.to_be_bytes());
        out.extend_from_slice(&self.txn_id.to_be_bytes());
        out.push(self.record_type as u8);
        out.extend_from_slice(&self.table_id.to_be_bytes());
        out.extend_from_slice(&self.page_id.to_be_bytes());
        out.extend_from_slice(&self.slot_id.to_be_bytes());
        out.extend_from_slice(&(self.redo_data.len() as u32).to_be_bytes());
        out.extend_from_slice(&(self.undo_data.len() as u32).to_be_bytes());
        out.extend_from_slice(&self.redo_data);
        out.extend_from_slice(&self.undo_data);
        let checksum = checksum32(&out);
        out.extend_from_slice(&checksum.to_be_bytes());
        out
    }

    pub fn decode(bytes: &[u8]) -> DqlResult<(Self, usize)> {
        if bytes.len() < 43 {
            return Err(dql_err!(
                ErrorCode::WalError,
                "wal::decode",
                "record too short"
            ));
        }
        let lsn = u64::from_be_bytes(bytes[0..8].try_into().unwrap());
        let prev_lsn = u64::from_be_bytes(bytes[8..16].try_into().unwrap());
        let txn_id = u64::from_be_bytes(bytes[16..24].try_into().unwrap());
        let record_type = WalRecordType::from_u8(bytes[24])?;
        let table_id = u32::from_be_bytes(bytes[25..29].try_into().unwrap());
        let page_id = u32::from_be_bytes(bytes[29..33].try_into().unwrap());
        let slot_id = u16::from_be_bytes(bytes[33..35].try_into().unwrap());
        let redo_len = u32::from_be_bytes(bytes[35..39].try_into().unwrap()) as usize;
        let undo_len = u32::from_be_bytes(bytes[39..43].try_into().unwrap()) as usize;
        let total = 43 + redo_len + undo_len + 4;
        if bytes.len() < total {
            return Err(dql_err!(
                ErrorCode::WalError,
                "wal::decode",
                "truncated WAL record"
            ));
        }
        let redo_start = 43;
        let undo_start = redo_start + redo_len;
        let checksum = u32::from_be_bytes(bytes[total - 4..total].try_into().unwrap());
        let actual = checksum32(&bytes[..total - 4]);
        if checksum != actual {
            return Err(dql_err!(
                ErrorCode::WalError,
                "wal::decode",
                "WAL checksum mismatch"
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
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RecoveryState {
    pub active_txns: BTreeMap<u64, u64>,
    pub committed_txns: HashSet<u64>,
    pub dirty_pages: HashMap<u32, u64>,
}

#[derive(Debug)]
pub struct WalManager {
    shared: Arc<SharedState>,
    writer: Option<JoinHandle<()>>,
    path: PathBuf,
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
    ack: mpsc::SyncSender<DqlResult<u64>>,
    lsn: u64,
}

impl WalManager {
    pub fn open(path: impl AsRef<Path>) -> DqlResult<Self> {
        let path = path.as_ref().to_path_buf();
        let existing_lsn = read_last_lsn(&path)?;
        let shared = Arc::new(SharedState {
            mutex: Mutex::new(WriterState {
                next_lsn: existing_lsn + 1,
                queue: Vec::new(),
                shutdown: false,
            }),
            condvar: Condvar::new(),
        });
        let writer_shared = Arc::clone(&shared);
        let writer_path = path.clone();
        let writer = thread::spawn(move || writer_loop(writer_path, writer_shared));
        Ok(Self {
            shared,
            writer: Some(writer),
            path,
        })
    }

    pub fn append_and_flush(&self, mut record: WalRecord) -> DqlResult<u64> {
        let (tx, rx) = mpsc::sync_channel(1);
        let lsn = {
            let mut state = self.shared.mutex.lock().map_err(|_| {
                dql_err!(ErrorCode::Internal, "wal_manager::append", "lock poisoned")
            })?;
            record.lsn = state.next_lsn;
            state.next_lsn += 1;
            let bytes = record.encode();
            let lsn = record.lsn;
            state.queue.push(PendingWrite {
                bytes,
                ack: tx,
                lsn,
            });
            self.shared.condvar.notify_one();
            lsn
        };
        rx.recv().map_err(|_| {
            dql_err!(
                ErrorCode::WalError,
                "wal_manager::append",
                "writer thread stopped"
            )
        })??;
        Ok(lsn)
    }

    pub fn read_all(&self) -> DqlResult<Vec<WalRecord>> {
        read_all_records(&self.path)
    }

    pub fn recover(&self) -> DqlResult<RecoveryState> {
        let records = self.read_all()?;
        let mut state = RecoveryState::default();
        for record in records {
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
                }
                WalRecordType::Insert
                | WalRecordType::Update
                | WalRecordType::Delete
                | WalRecordType::Clr => {
                    state.active_txns.entry(record.txn_id).or_insert(record.lsn);
                    state
                        .dirty_pages
                        .entry(record.page_id)
                        .or_insert(record.lsn);
                }
                WalRecordType::Checkpoint => {}
            }
        }
        Ok(state)
    }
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

fn writer_loop(path: PathBuf, shared: Arc<SharedState>) {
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
        let result = write_batch(&mut file, &batch);
        for pending in batch {
            let send_result = result
                .as_ref()
                .map(|_| pending.lsn)
                .map_err(|err| err.clone());
            let _ = pending.ack.send(send_result);
        }
    }
}

fn write_batch(file: &mut File, batch: &[PendingWrite]) -> DqlResult<()> {
    for pending in batch {
        file.write_all(&pending.bytes).map_err(|err| {
            dql_err!(
                ErrorCode::WalError,
                "wal_writer::write_batch",
                "write failed: {}",
                err
            )
        })?;
    }
    file.sync_all().map_err(|err| {
        dql_err!(
            ErrorCode::WalError,
            "wal_writer::write_batch",
            "fsync failed: {}",
            err
        )
    })?;
    Ok(())
}

fn read_all_records(path: &Path) -> DqlResult<Vec<WalRecord>> {
    if !path.exists() {
        let _ = File::create(path).map_err(|err| {
            dql_err!(
                ErrorCode::WalError,
                "wal::read_all",
                "create failed: {}",
                err
            )
        })?;
    }
    let mut file = OpenOptions::new()
        .read(true)
        .write(true)
        .truncate(false)
        .open(path)
        .map_err(|err| dql_err!(ErrorCode::WalError, "wal::read_all", "open failed: {}", err))?;
    file.seek(SeekFrom::Start(0))
        .map_err(|err| dql_err!(ErrorCode::WalError, "wal::read_all", "seek failed: {}", err))?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)
        .map_err(|err| dql_err!(ErrorCode::WalError, "wal::read_all", "read failed: {}", err))?;
    let mut records = Vec::new();
    let mut offset = 0;
    while offset < bytes.len() {
        let (record, consumed) = WalRecord::decode(&bytes[offset..])?;
        records.push(record);
        offset += consumed;
    }
    Ok(records)
}

fn read_last_lsn(path: &Path) -> DqlResult<u64> {
    if !path.exists() {
        return Ok(0);
    }
    Ok(read_all_records(path)?
        .last()
        .map(|record| record.lsn)
        .unwrap_or(0))
}

fn checksum32(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for &byte in bytes {
        crc ^= byte as u32;
        for _ in 0..8 {
            let mask = 0_u32.wrapping_sub(crc & 1);
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_path(name: &str) -> PathBuf {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("{}_{}.wal", name, stamp))
    }

    #[test]
    fn wal_round_trip_and_recovery_state() {
        let path = temp_path("dappsql_wal");
        let wal = WalManager::open(&path).unwrap();
        wal.append_and_flush(WalRecord {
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
        wal.append_and_flush(WalRecord {
            lsn: 0,
            prev_lsn: 1,
            txn_id: 1,
            record_type: WalRecordType::Insert,
            table_id: 10,
            page_id: 9,
            slot_id: 3,
            redo_data: b"new".to_vec(),
            undo_data: Vec::new(),
            checksum: 0,
        })
        .unwrap();
        wal.append_and_flush(WalRecord {
            lsn: 0,
            prev_lsn: 2,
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
        let records = wal.read_all().unwrap();
        assert_eq!(records.len(), 3);
        let recovery = wal.recover().unwrap();
        assert!(recovery.active_txns.is_empty());
        assert!(recovery.committed_txns.contains(&1));
        assert_eq!(recovery.dirty_pages.get(&9), Some(&2));
        let _ = std::fs::remove_file(path);
    }
}
