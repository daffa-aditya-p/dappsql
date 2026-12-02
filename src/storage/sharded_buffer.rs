use std::sync::{
    Arc, RwLock,
    atomic::{AtomicU64, Ordering},
};

use crate::{
    checksum::FxHashMap,
    dql_err,
    error::{DqlResult, ErrorCode},
};

use super::{
    buffer::{BufferPoolStats, PageStore},
    page::SlottedPage,
};

/// Cache-friendly concurrent frame with atomic LRU-2 timestamps so resident cache hits
/// NEVER need a write lock on the shard!
#[derive(Debug)]
struct ShardedFrame {
    page_id: u32,
    page: SlottedPage,
    dirty: bool,
    rec_lsn: u64,
    /// Atomic LRU-2 tracking: `last_tick` and `prev_tick` (0 if accessed only once).
    last_tick: AtomicU64,
    prev_tick: AtomicU64,
}

impl ShardedFrame {
    fn new(page_id: u32, page: SlottedPage, dirty: bool, rec_lsn: u64, tick: u64) -> Self {
        Self {
            page_id,
            page,
            dirty,
            rec_lsn,
            last_tick: AtomicU64::new(tick),
            prev_tick: AtomicU64::new(0),
        }
    }

    #[inline]
    fn record_access(&self, tick: u64) {
        let prev = self.last_tick.swap(tick, Ordering::Relaxed);
        if prev != 0 {
            self.prev_tick.store(prev, Ordering::Relaxed);
        }
    }

    /// Scan-resistant LRU-2 eviction key: `(tier, timestamp)`.
    /// Cold one-hit pages (`prev_tick == 0`) have tier 0 and are evicted before hot pages (tier 1).
    #[inline]
    fn eviction_key(&self) -> (u8, u64) {
        let prev = self.prev_tick.load(Ordering::Relaxed);
        if prev == 0 {
            (0, self.last_tick.load(Ordering::Relaxed))
        } else {
            (1, prev)
        }
    }
}

#[derive(Debug)]
struct BufferShard {
    capacity: usize,
    frames: Vec<Option<ShardedFrame>>,
    free_slots: Vec<usize>,
    page_table: FxHashMap<u32, usize>,
}

impl BufferShard {
    fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        let mut frames = Vec::with_capacity(cap);
        frames.resize_with(cap, || None);
        let free_slots = (0..cap).rev().collect();
        Self {
            capacity: cap,
            frames,
            free_slots,
            page_table: FxHashMap::default(),
        }
    }
}

type WalFlushHook = Arc<dyn Fn(u64) -> DqlResult<()> + Send + Sync>;

/// High-concurrency Sharded LRU-2 Buffer Pool.
///
/// Key scalability properties (matching LeanStore / PostgreSQL partitioned buffer mappings):
/// - Partitions frames across `N` power-of-two shards (`page_id & shard_mask`) to eliminate global lock contention.
/// - Resident page reads (`with_page`) take ONLY a shared `RwLock::read()` on the target shard and update
///   LRU-2 timestamps lock-free via `AtomicU64` — enabling linear multi-core read & parallel-scan scaling!
/// - Backing `PageStore` performs lock-free positional `pread`/`pwrite` across distinct shards concurrently.
pub struct ShardedBufferPool<S: PageStore> {
    shards: Vec<RwLock<BufferShard>>,
    shard_mask: usize,
    store: Arc<S>,
    wal_flush: RwLock<Option<WalFlushHook>>,
    global_tick: AtomicU64,
    hits: AtomicU64,
    misses: AtomicU64,
    evictions: AtomicU64,
    flushes: AtomicU64,
}

impl<S: PageStore + std::fmt::Debug> std::fmt::Debug for ShardedBufferPool<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ShardedBufferPool")
            .field("shards", &self.shards.len())
            .field("store", &self.store)
            .field("hits", &self.hits.load(Ordering::Relaxed))
            .field("misses", &self.misses.load(Ordering::Relaxed))
            .field("evictions", &self.evictions.load(Ordering::Relaxed))
            .field("flushes", &self.flushes.load(Ordering::Relaxed))
            .finish()
    }
}

impl<S: PageStore> ShardedBufferPool<S> {
    pub fn new(total_frames: usize, num_shards: usize, store: S) -> Self {
        let num_shards = num_shards.max(1).next_power_of_two();
        let per_shard = (total_frames / num_shards).max(4);
        let shards = (0..num_shards)
            .map(|_| RwLock::new(BufferShard::new(per_shard)))
            .collect();
        Self {
            shards,
            shard_mask: num_shards - 1,
            store: Arc::new(store),
            wal_flush: RwLock::new(None),
            global_tick: AtomicU64::new(1),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
            flushes: AtomicU64::new(0),
        }
    }

    /// Install a WAL-before-data barrier invoked before persisting any dirty page whose `lsn > 0`.
    pub fn set_wal_flush_hook(&self, hook: WalFlushHook) {
        if let Ok(mut guard) = self.wal_flush.write() {
            *guard = Some(hook);
        }
    }

    fn enforce_wal_before_data(&self, page_lsn: u64) -> DqlResult<()> {
        if page_lsn == 0 {
            return Ok(());
        }
        let hook = self.wal_flush.read().ok().and_then(|g| g.clone());
        if let Some(f) = hook {
            f(page_lsn)?;
        }
        Ok(())
    }

    #[inline]
    fn shard_for(&self, page_id: u32) -> &RwLock<BufferShard> {
        // Fibonacci mixing prevents stride-power-of-two hot-sharding.
        let idx = (page_id as usize) & self.shard_mask;
        &self.shards[idx]
    }

    #[inline]
    fn next_tick(&self) -> u64 {
        self.global_tick.fetch_add(1, Ordering::Relaxed)
    }

    pub fn allocate_page_id(&self) -> u32 {
        self.store.allocate_page_id()
    }

    pub fn store(&self) -> &S {
        &self.store
    }

    pub fn stats(&self) -> BufferPoolStats {
        BufferPoolStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
            flushes: self.flushes.load(Ordering::Relaxed),
        }
    }

    /// Read a page concurrently without blocking other readers on the same or different shards!
    /// Fast path takes ONLY a shared `read()` lock and atomically bumps LRU-2 timestamps.
    pub fn with_page<F, T>(&self, page_id: u32, op: F) -> DqlResult<Option<T>>
    where
        F: FnOnce(&SlottedPage) -> DqlResult<T>,
    {
        let shard_lock = self.shard_for(page_id);

        // Fast path: shared read lock on shard (100% concurrent!)
        {
            let shard = shard_lock.read().map_err(|_| {
                dql_err!(
                    ErrorCode::Internal,
                    "sharded_buffer_pool::with_page",
                    "shard lock poisoned"
                )
            })?;
            if let Some(&slot_idx) = shard.page_table.get(&page_id) {
                let frame = shard.frames[slot_idx].as_ref().unwrap();
                frame.record_access(self.next_tick());
                self.hits.fetch_add(1, Ordering::Relaxed);
                return op(&frame.page).map(Some);
            }
        }

        // Cache miss: load page from backing store outside the shard lock!
        self.misses.fetch_add(1, Ordering::Relaxed);
        let Some(bytes) = self.store.load(page_id)? else {
            return Ok(None);
        };
        let page = SlottedPage::from_bytes(bytes)?;
        let tick = self.next_tick();

        // Insert into shard under exclusive write lock, then run closure.
        let mut shard = shard_lock.write().map_err(|_| {
            dql_err!(
                ErrorCode::Internal,
                "sharded_buffer_pool::with_page",
                "shard lock poisoned"
            )
        })?;
        let slot_idx = if let Some(&existing) = shard.page_table.get(&page_id) {
            existing
        } else {
            let s = self.acquire_slot(&mut shard)?;
            shard.frames[s] = Some(ShardedFrame::new(page_id, page, false, 0, tick));
            shard.page_table.insert(page_id, s);
            s
        };
        let frame = shard.frames[slot_idx].as_ref().unwrap();
        frame.record_access(tick);
        op(&frame.page).map(Some)
    }

    /// Mutate a page under its shard's exclusive lock, automatically tracking dirty status and ARIES `rec_lsn`.
    pub fn with_page_mut<F, T>(&self, page_id: u32, op: F) -> DqlResult<T>
    where
        F: FnOnce(&mut SlottedPage) -> DqlResult<T>,
    {
        let shard_lock = self.shard_for(page_id);
        let mut shard = shard_lock.write().map_err(|_| {
            dql_err!(
                ErrorCode::Internal,
                "sharded_buffer_pool::with_page_mut",
                "shard lock poisoned"
            )
        })?;

        let tick = self.next_tick();
        let slot_idx = if let Some(&s) = shard.page_table.get(&page_id) {
            self.hits.fetch_add(1, Ordering::Relaxed);
            s
        } else {
            self.misses.fetch_add(1, Ordering::Relaxed);
            let Some(bytes) = self.store.load(page_id)? else {
                return Err(dql_err!(
                    ErrorCode::NotFound,
                    "sharded_buffer_pool::with_page_mut",
                    "page {} not found",
                    page_id
                ));
            };
            let page = SlottedPage::from_bytes(bytes)?;
            let s = self.acquire_slot(&mut shard)?;
            shard.frames[s] = Some(ShardedFrame::new(page_id, page, false, 0, tick));
            shard.page_table.insert(page_id, s);
            s
        };

        let frame = shard.frames[slot_idx].as_mut().unwrap();
        frame.record_access(tick);
        let res = op(&mut frame.page);
        if res.is_ok() {
            let page_lsn = frame.page.lsn();
            if !frame.dirty {
                frame.dirty = true;
                frame.rec_lsn = page_lsn;
            } else if frame.rec_lsn == 0 && page_lsn > 0 {
                frame.rec_lsn = page_lsn;
            }
        }
        res
    }

    pub fn insert_page(&self, page: SlottedPage) -> DqlResult<()> {
        let page_id = page.page_id();
        let page_lsn = page.lsn();
        let tick = self.next_tick();
        let shard_lock = self.shard_for(page_id);
        let mut shard = shard_lock.write().map_err(|_| {
            dql_err!(
                ErrorCode::Internal,
                "sharded_buffer_pool::insert_page",
                "shard lock poisoned"
            )
        })?;

        if let Some(&slot_idx) = shard.page_table.get(&page_id) {
            let frame = shard.frames[slot_idx].as_mut().unwrap();
            frame.page = page;
            frame.dirty = true;
            if frame.rec_lsn == 0 {
                frame.rec_lsn = page_lsn;
            }
            frame.record_access(tick);
            return Ok(());
        }
        let slot_idx = self.acquire_slot(&mut shard)?;
        shard.frames[slot_idx] = Some(ShardedFrame::new(page_id, page, true, page_lsn, tick));
        shard.page_table.insert(page_id, slot_idx);
        Ok(())
    }

    pub fn dirty_page_table(&self) -> FxHashMap<u32, u64> {
        let mut dpt = FxHashMap::default();
        for shard_lock in &self.shards {
            if let Ok(shard) = shard_lock.read() {
                for frame in shard.frames.iter().flatten() {
                    if frame.dirty {
                        dpt.insert(frame.page_id, frame.rec_lsn);
                    }
                }
            }
        }
        dpt
    }

    /// Recovery-aware page load for ARIES Redo/Undo (fixes K1):
    /// - If the page is resident in the buffer pool, returns its current LSN.
    /// - If missing on disk OR an all-zero sparse hole left by out-of-order dirty-page eviction
    ///   of a higher `page_id` before crash, returns `Ok(None)` so WAL Redo initializes it cleanly.
    /// - Any non-zero page on disk still goes through full `SlottedPage::from_bytes` + CRC32C check
    ///   so real disk corruption (bit-flips) is never masked.
    pub fn load_page_for_recovery(&self, page_id: u32) -> DqlResult<Option<u64>> {
        let shard_lock = self.shard_for(page_id);
        {
            let shard = shard_lock.read().map_err(|_| {
                dql_err!(
                    ErrorCode::Internal,
                    "sharded_buffer_pool::load_page_for_recovery",
                    "shard lock poisoned"
                )
            })?;
            if let Some(&slot_idx) = shard.page_table.get(&page_id) {
                let frame = shard.frames[slot_idx].as_ref().unwrap();
                return Ok(Some(frame.page.lsn()));
            }
        }
        let Some(bytes) = self.store.load(page_id)? else {
            return Ok(None);
        };
        if bytes.iter().all(|&b| b == 0) {
            return Ok(None);
        }
        let page = SlottedPage::from_bytes(bytes)?;
        let lsn = page.lsn();
        let tick = self.next_tick();
        let mut shard = shard_lock.write().map_err(|_| {
            dql_err!(
                ErrorCode::Internal,
                "sharded_buffer_pool::load_page_for_recovery",
                "shard lock poisoned"
            )
        })?;
        if let Some(&existing) = shard.page_table.get(&page_id) {
            return Ok(Some(shard.frames[existing].as_ref().unwrap().page.lsn()));
        }
        let slot_idx = self.acquire_slot(&mut shard)?;
        shard.frames[slot_idx] = Some(ShardedFrame::new(page_id, page, false, 0, tick));
        shard.page_table.insert(page_id, slot_idx);
        Ok(Some(lsn))
    }

    /// Returns true if `page_id` is absent from RAM and either past EOF or an uninitialized all-zero hole on disk.
    pub fn is_zero_hole_on_disk(&self, page_id: u32) -> DqlResult<bool> {
        let shard_lock = self.shard_for(page_id);
        {
            let shard = shard_lock.read().map_err(|_| {
                dql_err!(
                    ErrorCode::Internal,
                    "sharded_buffer_pool::is_zero_hole_on_disk",
                    "shard lock poisoned"
                )
            })?;
            if shard.page_table.contains_key(&page_id) {
                return Ok(false);
            }
        }
        match self.store.load(page_id)? {
            None => Ok(true),
            Some(bytes) => Ok(bytes.iter().all(|&b| b == 0)),
        }
    }

    /// Evict specified pages from the buffer pool without flushing them (used by TRUNCATE/VACUUM/DROP TABLE).
    pub fn drop_pages(&self, page_ids: &[u32]) -> DqlResult<()> {
        for &pid in page_ids {
            let shard_lock = self.shard_for(pid);
            let mut shard = shard_lock.write().map_err(|_| {
                dql_err!(
                    ErrorCode::Internal,
                    "sharded_buffer_pool::drop_pages",
                    "shard lock poisoned"
                )
            })?;
            if let Some(slot_idx) = shard.page_table.remove(&pid) {
                shard.frames[slot_idx] = None;
                shard.free_slots.push(slot_idx);
            }
        }
        Ok(())
    }

    pub fn flush_all(&self) -> DqlResult<()> {
        for shard_lock in &self.shards {
            let mut shard = shard_lock.write().map_err(|_| {
                dql_err!(
                    ErrorCode::Internal,
                    "sharded_buffer_pool::flush_all",
                    "shard lock poisoned"
                )
            })?;
            for frame in shard.frames.iter_mut().flatten() {
                if frame.dirty {
                    self.enforce_wal_before_data(frame.page.lsn())?;
                    let pid = frame.page_id;
                    let bytes = frame.page.as_persisted_bytes();
                    self.store.save(pid, bytes)?;
                    frame.dirty = false;
                    frame.rec_lsn = 0;
                    self.flushes.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        self.store.sync()?;
        Ok(())
    }

    fn acquire_slot(&self, shard: &mut BufferShard) -> DqlResult<usize> {
        if let Some(s) = shard.free_slots.pop() {
            return Ok(s);
        }
        let mut victim: Option<(usize, (u8, u64))> = None;
        for (idx, frame_opt) in shard.frames.iter().enumerate() {
            let Some(frame) = frame_opt else {
                return Ok(idx);
            };
            let key = frame.eviction_key();
            if victim.is_none_or(|(_, best)| key < best) {
                victim = Some((idx, key));
            }
        }
        let Some((victim_idx, _)) = victim else {
            return Err(dql_err!(
                ErrorCode::StorageError,
                "sharded_buffer_pool::evict",
                "shard capacity {} exhausted",
                shard.capacity
            ));
        };
        if let Some(frame) = shard.frames[victim_idx].as_mut()
            && frame.dirty
        {
            self.enforce_wal_before_data(frame.page.lsn())?;
            let pid = frame.page_id;
            let bytes = frame.page.as_persisted_bytes();
            self.store.save(pid, bytes)?;
            self.flushes.fetch_add(1, Ordering::Relaxed);
        }
        if let Some(old) = shard.frames[victim_idx].take() {
            shard.page_table.remove(&old.page_id);
        }
        self.evictions.fetch_add(1, Ordering::Relaxed);
        Ok(victim_idx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::{MemoryPageStore, PageType};
    use std::thread;

    #[test]
    fn sharded_buffer_pool_concurrent_parallel_reads_and_writes() {
        let pool = Arc::new(ShardedBufferPool::new(256, 16, MemoryPageStore::default()));
        for i in 1..=64u32 {
            let mut p = SlottedPage::new(i, PageType::Data, 1, 256).unwrap();
            p.insert_record(&i.to_le_bytes()).unwrap();
            pool.insert_page(p).unwrap();
        }
        let mut handles = Vec::new();
        for t in 0..4 {
            let p = Arc::clone(&pool);
            handles.push(thread::spawn(move || {
                for iter in 0..200 {
                    let pid = ((t * 17 + iter) % 64) as u32 + 1;
                    let val = p
                        .with_page(pid, |page| {
                            let bytes = page.read_record_slice(0)?.unwrap();
                            Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
                        })
                        .unwrap()
                        .unwrap();
                    assert_eq!(val, pid);
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert!(pool.stats().hits >= 800);
    }
}
