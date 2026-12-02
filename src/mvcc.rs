use std::{
    collections::BTreeSet,
    sync::atomic::{AtomicU64, Ordering},
};

use crate::{
    checksum::{FxHashMap, FxHashSet},
    dql_err,
    error::{DqlResult, ErrorCode},
    storage::TupleHeader,
};

pub type TxnId = u64;
pub type CommandId = u32;

/// Unique physical row pointer (heap page ID + slot ID).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TupleId {
    pub page_id: u32,
    pub slot_id: u16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IsolationLevel {
    ReadCommitted,
    RepeatableRead,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TxnStatus {
    Active,
    Committed,
    Aborted,
}

/// PostgreSQL-style MVCC Snapshot (`xmin:xmax:xip_list` + current txn & command ID).
#[derive(Debug, Clone)]
pub struct Snapshot {
    /// Oldest active transaction ID when the snapshot was taken (all txns < xmin are finished).
    pub xmin: TxnId,
    /// First unassigned transaction ID when the snapshot was taken (all txns >= xmax are invisible).
    pub xmax: TxnId,
    /// Set of transaction IDs that were still active when the snapshot was taken.
    pub active_txns: FxHashSet<TxnId>,
    /// Current transaction executing the statement (0 for read-only snapshot outside a txn).
    pub current_txn: TxnId,
    /// Current command ID within `current_txn` (prevents Halloween problem & enables savepoints).
    pub current_cmd: CommandId,
}

/// Undo action recorded inside an active transaction so ROLLBACK and ROLLBACK TO SAVEPOINT
/// can restore exact in-memory / buffer-pool state cleanly.
#[derive(Debug, Clone)]
pub enum TxnUndoAction {
    /// Undo an INSERT: mark the inserted tuple aborted/deleted and remove index entries.
    UndoInsert { table_id: u32, tuple_id: TupleId },
    /// Undo a DELETE (xmax patch): restore xmax = 0, cmax = 0 on the tuple.
    UndoDelete {
        table_id: u32,
        tuple_id: TupleId,
        prev_xmax: TxnId,
        prev_cmax: CommandId,
    },
}

#[derive(Debug, Clone)]
pub struct Savepoint {
    pub name: String,
    pub cmd_id: CommandId,
    pub undo_len: usize,
}

#[derive(Debug, Clone)]
pub struct ActiveTransaction {
    pub txn_id: TxnId,
    pub isolation: IsolationLevel,
    pub snapshot: Snapshot,
    pub cmd_id: CommandId,
    pub last_lsn: u64,
    pub undo_log: Vec<TxnUndoAction>,
    pub savepoints: Vec<Savepoint>,
    pub locked_tuples: Vec<TupleId>,
    /// True after any statement fails inside this transaction (PostgreSQL `25P02` abort-on-error).
    /// Cleared only by `ROLLBACK` or `ROLLBACK TO SAVEPOINT`.
    pub aborted: bool,
}

/// Multi-Version Concurrency Control (MVCC) Transaction Manager.
/// Manages Transaction ID allocation, Commit Log (CLOG), Snapshot generation,
/// Tuple Visibility evaluation, Write-Write Conflict detection, and VACUUM horizons.
#[derive(Debug)]
pub struct TransactionManager {
    next_txn_id: AtomicU64,
    clog: FxHashMap<TxnId, TxnStatus>,
    /// All transactions with `1 <= txn_id < clog_committed_watermark` that are not explicitly
    /// recorded in `clog` as `Aborted` are committed. Persisted inside Checkpoint v2 records
    /// so WAL truncation can safely discard old `Commit` records without losing visibility!
    clog_committed_watermark: TxnId,
    active: BTreeSet<TxnId>,
    /// Active tuple-level write locks (`TupleId -> holding TxnId`) for first-writer-wins conflict detection.
    row_locks: FxHashMap<TupleId, TxnId>,
}

impl Default for TransactionManager {
    fn default() -> Self {
        Self::new(1)
    }
}

impl TransactionManager {
    pub fn new(start_txn_id: TxnId) -> Self {
        Self {
            next_txn_id: AtomicU64::new(start_txn_id.max(1)),
            clog: FxHashMap::default(),
            clog_committed_watermark: 1,
            active: BTreeSet::new(),
            row_locks: FxHashMap::default(),
        }
    }

    /// Seed CLOG and watermark from ARIES WAL recovery state.
    pub fn restore_from_recovery(
        &mut self,
        max_txn_id: TxnId,
        committed: impl IntoIterator<Item = TxnId>,
        aborted: impl IntoIterator<Item = TxnId>,
    ) {
        self.restore_from_recovery_v2(max_txn_id, 1, committed, aborted);
    }

    /// Seed CLOG, committed watermark (from Checkpoint v2), and next_txn_id from ARIES recovery.
    pub fn restore_from_recovery_v2(
        &mut self,
        max_txn_id: TxnId,
        committed_watermark: TxnId,
        committed: impl IntoIterator<Item = TxnId>,
        aborted: impl IntoIterator<Item = TxnId>,
    ) {
        self.clog_committed_watermark = self
            .clog_committed_watermark
            .max(committed_watermark.max(1));
        for tx in committed {
            self.clog.insert(tx, TxnStatus::Committed);
        }
        for tx in aborted {
            self.clog.insert(tx, TxnStatus::Aborted);
        }
        let next = max_txn_id
            .max(self.clog_committed_watermark.saturating_sub(1))
            .saturating_add(1)
            .max(1);
        self.next_txn_id.fetch_max(next, Ordering::AcqRel);
    }

    /// Number of currently active (in-flight) transactions.
    pub fn active_count(&self) -> usize {
        self.active.len()
    }

    /// Current highest allocated transaction ID (`next_txn_id - 1`).
    pub fn max_allocated_txn_id(&self) -> TxnId {
        self.next_txn_id.load(Ordering::Acquire).saturating_sub(1)
    }

    /// Export compact CLOG snapshot `(max_txn_id, committed_watermark, aborted_txns)` for Checkpoint v2.
    /// Every txn `< committed_watermark` not in `aborted_txns` is guaranteed Committed.
    /// Requires no active transactions below `committed_watermark`.
    pub fn export_clog_state(&self) -> (TxnId, TxnId, Vec<TxnId>) {
        let next_id = self.next_txn_id.load(Ordering::Acquire);
        let max_txn_id = next_id.saturating_sub(1);
        let watermark = self.active.iter().next().copied().unwrap_or(next_id).max(1);
        let mut aborted: Vec<TxnId> = self
            .clog
            .iter()
            .filter_map(|(&tx, &st)| {
                if st == TxnStatus::Aborted && tx < watermark {
                    Some(tx)
                } else {
                    None
                }
            })
            .collect();
        // Also record any gap txns < watermark that were never committed (if above previous watermark).
        // Any txn explicitly marked Active shouldn't be < watermark because watermark <= min(active).
        for tx in self.clog_committed_watermark..watermark {
            if self.status(tx) != TxnStatus::Committed && !aborted.contains(&tx) {
                aborted.push(tx);
            }
        }
        aborted.sort_unstable();
        aborted.dedup();
        (max_txn_id, watermark, aborted)
    }

    #[inline]
    pub fn status(&self, txn_id: TxnId) -> TxnStatus {
        if txn_id == 0 {
            return TxnStatus::Committed; // Bootstrap/frozen tuples
        }
        if let Some(&st) = self.clog.get(&txn_id) {
            return st;
        }
        if txn_id < self.clog_committed_watermark {
            TxnStatus::Committed
        } else {
            TxnStatus::Aborted
        }
    }

    #[inline]
    pub fn is_committed(&self, txn_id: TxnId) -> bool {
        self.status(txn_id) == TxnStatus::Committed
    }

    pub fn begin(&mut self, isolation: IsolationLevel) -> ActiveTransaction {
        let txn_id = self.next_txn_id.fetch_add(1, Ordering::AcqRel);
        self.clog.insert(txn_id, TxnStatus::Active);
        self.active.insert(txn_id);
        let snapshot = self.take_snapshot(txn_id, 0);
        ActiveTransaction {
            txn_id,
            isolation,
            snapshot,
            cmd_id: 0,
            last_lsn: 0,
            undo_log: Vec::new(),
            savepoints: Vec::new(),
            locked_tuples: Vec::new(),
            aborted: false,
        }
    }

    /// Take a point-in-time MVCC snapshot for `current_txn` at `current_cmd`.
    pub fn take_snapshot(&self, current_txn: TxnId, current_cmd: CommandId) -> Snapshot {
        let xmax = self.next_txn_id.load(Ordering::Acquire);
        let xmin = self.active.iter().next().copied().unwrap_or(xmax);
        let mut active_txns = FxHashSet::default();
        for &tx in &self.active {
            if tx != current_txn {
                active_txns.insert(tx);
            }
        }
        Snapshot {
            xmin,
            xmax,
            active_txns,
            current_txn,
            current_cmd,
        }
    }

    /// Acquire an exclusive write lock on a tuple for UPDATE/DELETE (first-writer-wins).
    pub fn lock_tuple(&mut self, txn: &mut ActiveTransaction, tuple_id: TupleId) -> DqlResult<()> {
        if let Some(&holder) = self.row_locks.get(&tuple_id) {
            if holder != txn.txn_id {
                return Err(dql_err!(
                    ErrorCode::SerializationConflict,
                    "mvcc::lock_tuple",
                    "write-write conflict on tuple ({},{}) held by txn {}",
                    tuple_id.page_id,
                    tuple_id.slot_id,
                    holder
                ));
            }
            return Ok(());
        }
        self.row_locks.insert(tuple_id, txn.txn_id);
        txn.locked_tuples.push(tuple_id);
        Ok(())
    }

    pub fn commit(&mut self, txn: &mut ActiveTransaction) {
        self.clog.insert(txn.txn_id, TxnStatus::Committed);
        self.active.remove(&txn.txn_id);
        for tid in txn.locked_tuples.drain(..) {
            if self.row_locks.get(&tid) == Some(&txn.txn_id) {
                self.row_locks.remove(&tid);
            }
        }
    }

    pub fn abort(&mut self, txn: &mut ActiveTransaction) {
        self.clog.insert(txn.txn_id, TxnStatus::Aborted);
        self.active.remove(&txn.txn_id);
        for tid in txn.locked_tuples.drain(..) {
            if self.row_locks.get(&tid) == Some(&txn.txn_id) {
                self.row_locks.remove(&tid);
            }
        }
    }

    /// Oldest transaction ID still active (or next_txn_id if none).
    /// Tuples deleted by a committed transaction with `xmax < vacuum_horizon()` are dead for all snapshots
    /// and can be reclaimed permanently by VACUUM.
    pub fn vacuum_horizon(&self) -> TxnId {
        self.active
            .iter()
            .next()
            .copied()
            .unwrap_or_else(|| self.next_txn_id.load(Ordering::Acquire))
    }

    /// PostgreSQL-accurate MVCC visibility check on a 24-byte `TupleHeader`.
    #[inline]
    pub fn is_visible(&self, header: TupleHeader, snap: &Snapshot) -> bool {
        // Step 1: Check whether creating transaction `xmin` is visible to `snap`.
        let xmin_visible = if header.xmin == 0 {
            true
        } else if header.xmin == snap.current_txn {
            // Own transaction: only visible if created by an earlier command (prevents Halloween problem)
            // or if this is a read after write within the same transaction.
            header.cmin < snap.current_cmd
        } else {
            header.xmin < snap.xmax
                && !snap.active_txns.contains(&header.xmin)
                && self.is_committed(header.xmin)
        };

        if !xmin_visible {
            return false;
        }

        // Step 2: Check whether deleting/updating transaction `xmax` hides this tuple from `snap`.
        if header.xmax == 0 {
            return true;
        }
        if header.xmax == snap.current_txn {
            // Deleted by our own transaction: still visible only if deleted in a future/current command.
            return header.cmax >= snap.current_cmd;
        }
        // Deleted by another transaction: tuple is STILL visible if `xmax` is NOT committed in our snapshot.
        if header.xmax >= snap.xmax || snap.active_txns.contains(&header.xmax) {
            return true;
        }
        !self.is_committed(header.xmax)
    }

    /// Returns true if a tuple is dead across ALL possible active and future snapshots (safe for VACUUM).
    #[inline]
    pub fn is_dead_for_vacuum(&self, header: TupleHeader, horizon: TxnId) -> bool {
        if header.xmin != 0 && self.status(header.xmin) == TxnStatus::Aborted {
            return true;
        }
        if header.xmax != 0 && header.xmax < horizon && self.is_committed(header.xmax) {
            return true;
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mvcc_repeatable_read_and_read_committed_isolation() {
        let mut tm = TransactionManager::default();

        // T1 inserts a tuple at cmd 0 and commits.
        let mut t1 = tm.begin(IsolationLevel::ReadCommitted);
        let h1 = TupleHeader {
            xmin: t1.txn_id,
            xmax: 0,
            cmin: 0,
            cmax: 0,
        };
        // T1 does NOT see its own tuple within cmd 0 (Halloween protection), DOES see it at cmd 1.
        let s_t1_c0 = tm.take_snapshot(t1.txn_id, 0);
        let s_t1_c1 = tm.take_snapshot(t1.txn_id, 1);
        assert!(!tm.is_visible(h1, &s_t1_c0));
        assert!(tm.is_visible(h1, &s_t1_c1));

        // T2 starts RepeatableRead BEFORE T1 commits.
        let t2 = tm.begin(IsolationLevel::RepeatableRead);
        assert!(!tm.is_visible(h1, &t2.snapshot));

        // T1 commits!
        tm.commit(&mut t1);

        // T2 (RepeatableRead) STILL does not see T1's tuple!
        assert!(!tm.is_visible(h1, &t2.snapshot));

        // New statement snapshot (ReadCommitted) DOES see T1's tuple!
        let s_rc = tm.take_snapshot(0, 1);
        assert!(tm.is_visible(h1, &s_rc));
    }

    #[test]
    fn mvcc_detects_write_write_conflict() {
        let mut tm = TransactionManager::default();
        let mut t1 = tm.begin(IsolationLevel::ReadCommitted);
        let mut t2 = tm.begin(IsolationLevel::ReadCommitted);
        let tid = TupleId {
            page_id: 1,
            slot_id: 0,
        };
        tm.lock_tuple(&mut t1, tid).unwrap();
        let err = tm.lock_tuple(&mut t2, tid).unwrap_err();
        assert_eq!(err.error_code, ErrorCode::SerializationConflict);
        tm.commit(&mut t1);
        // After T1 commits, T2 can acquire the lock.
        tm.lock_tuple(&mut t2, tid).unwrap();
        tm.abort(&mut t2);
    }
}
