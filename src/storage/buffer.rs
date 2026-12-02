use std::{
    collections::BTreeSet,
    sync::{
        RwLock,
        atomic::{AtomicU32, Ordering},
    },
};

use crate::{
    checksum::{FxHashMap, FxHashSet},
    dql_err,
    error::{DqlResult, ErrorCode},
};

use super::page::SlottedPage;

/// Thread-safe PageStore trait supporting concurrent positional reads and writes across buffer pool shards.
pub trait PageStore: Send + Sync {
    fn allocate_page_id(&self) -> u32;
    fn load(&self, page_id: u32) -> DqlResult<Option<Vec<u8>>>;
    fn save(&self, page_id: u32, bytes: &[u8]) -> DqlResult<()>;
    fn sync(&self) -> DqlResult<()> {
        Ok(())
    }
    fn all_page_ids(&self) -> Vec<u32>;
    /// Shrink the backing page file/map down to `new_page_count` pages (1..=new_page_count).
    fn truncate_pages(&self, _new_page_count: u32) -> DqlResult<()> {
        Ok(())
    }
}

#[derive(Debug)]
pub struct MemoryPageStore {
    pages: RwLock<FxHashMap<u32, Vec<u8>>>,
    next_page_id: AtomicU32,
}

impl Default for MemoryPageStore {
    fn default() -> Self {
        Self {
            pages: RwLock::new(FxHashMap::default()),
            next_page_id: AtomicU32::new(1),
        }
    }
}

impl Clone for MemoryPageStore {
    fn clone(&self) -> Self {
        let snapshot = self.pages.read().map(|g| g.clone()).unwrap_or_default();
        Self {
            pages: RwLock::new(snapshot),
            next_page_id: AtomicU32::new(self.next_page_id.load(Ordering::Acquire)),
        }
    }
}

impl PageStore for MemoryPageStore {
    fn allocate_page_id(&self) -> u32 {
        self.next_page_id.fetch_add(1, Ordering::AcqRel)
    }

    fn load(&self, page_id: u32) -> DqlResult<Option<Vec<u8>>> {
        let guard = self.pages.read().map_err(|_| {
            dql_err!(
                ErrorCode::Internal,
                "memory_page_store::load",
                "lock poisoned"
            )
        })?;
        Ok(guard.get(&page_id).cloned())
    }

    fn save(&self, page_id: u32, bytes: &[u8]) -> DqlResult<()> {
        let mut guard = self.pages.write().map_err(|_| {
            dql_err!(
                ErrorCode::Internal,
                "memory_page_store::save",
                "lock poisoned"
            )
        })?;
        guard.insert(page_id, bytes.to_vec());
        drop(guard);
        let mut cur = self.next_page_id.load(Ordering::Acquire);
        while cur <= page_id {
            match self.next_page_id.compare_exchange_weak(
                cur,
                page_id + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
        Ok(())
    }

    fn all_page_ids(&self) -> Vec<u32> {
        let mut ids: Vec<u32> = self
            .pages
            .read()
            .map(|g| g.keys().copied().collect())
            .unwrap_or_default();
        ids.sort_unstable();
        ids
    }

    fn truncate_pages(&self, new_page_count: u32) -> DqlResult<()> {
        let mut guard = self.pages.write().map_err(|_| {
            dql_err!(
                ErrorCode::Internal,
                "memory_page_store::truncate_pages",
                "lock poisoned"
            )
        })?;
        guard.retain(|&pid, _| pid <= new_page_count);
        self.next_page_id
            .store(new_page_count + 1, Ordering::Release);
        Ok(())
    }
}

/// Polymorphic page store so `Database` can run transparently on disk or in-memory.
#[derive(Debug)]
pub enum AnyPageStore {
    Memory(MemoryPageStore),
    Disk(super::disk::DiskPageStore),
}

impl PageStore for AnyPageStore {
    fn allocate_page_id(&self) -> u32 {
        match self {
            Self::Memory(m) => m.allocate_page_id(),
            Self::Disk(d) => d.allocate_page_id(),
        }
    }

    fn load(&self, page_id: u32) -> DqlResult<Option<Vec<u8>>> {
        match self {
            Self::Memory(m) => m.load(page_id),
            Self::Disk(d) => d.load(page_id),
        }
    }

    fn save(&self, page_id: u32, bytes: &[u8]) -> DqlResult<()> {
        match self {
            Self::Memory(m) => m.save(page_id, bytes),
            Self::Disk(d) => d.save(page_id, bytes),
        }
    }

    fn sync(&self) -> DqlResult<()> {
        match self {
            Self::Memory(m) => m.sync(),
            Self::Disk(d) => d.sync(),
        }
    }

    fn all_page_ids(&self) -> Vec<u32> {
        match self {
            Self::Memory(m) => m.all_page_ids(),
            Self::Disk(d) => d.all_page_ids(),
        }
    }

    fn truncate_pages(&self, new_page_count: u32) -> DqlResult<()> {
        match self {
            Self::Memory(m) => m.truncate_pages(new_page_count),
            Self::Disk(d) => d.truncate_pages(new_page_count),
        }
    }
}

/// Stack-allocated ring buffer for true LRU-K tracking (zero heap allocation per frame).
const MAX_LRU_K: usize = 4;

#[derive(Debug, Clone)]
struct AccessHistory {
    stamps: [u64; MAX_LRU_K],
    count: u8,
    head: u8,
    k: u8,
}

impl AccessHistory {
    fn new(k: usize, first_tick: u64) -> Self {
        let k = k.clamp(1, MAX_LRU_K) as u8;
        let mut stamps = [0u64; MAX_LRU_K];
        stamps[0] = first_tick;
        Self {
            stamps,
            count: 1,
            head: 1 % k,
            k,
        }
    }

    #[inline]
    fn record(&mut self, tick: u64) {
        self.stamps[self.head as usize] = tick;
        self.head = (self.head + 1) % self.k;
        if self.count < self.k {
            self.count += 1;
        }
    }

    #[inline]
    fn eviction_key(&self) -> (u8, u64) {
        if self.count < self.k {
            (0, self.stamps[0])
        } else {
            (1, self.stamps[self.head as usize])
        }
    }
}

#[derive(Debug, Clone)]
struct Frame {
    page_id: u32,
    page: SlottedPage,
    pin_count: usize,
    dirty: bool,
    rec_lsn: u64,
    history: AccessHistory,
}

#[derive(Debug, Default, Clone, Copy)]
pub struct BufferPoolStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub flushes: u64,
}

/// Single-threaded / shard-internal scan-resistant LRU-K Buffer Pool.
/// For concurrent multi-core workloads, use [`super::ShardedBufferPool`].
#[derive(Debug)]
pub struct BufferPool<S: PageStore> {
    capacity: usize,
    lru_k: usize,
    tick: u64,
    store: S,
    frames: Vec<Option<Frame>>,
    free_slots: Vec<usize>,
    page_table: FxHashMap<u32, usize>,
    stats: BufferPoolStats,
}

impl<S: PageStore> BufferPool<S> {
    pub fn new(capacity: usize, lru_k: usize, store: S) -> Self {
        let capacity = capacity.max(1);
        let mut frames = Vec::with_capacity(capacity);
        frames.resize_with(capacity, || None);
        let free_slots = (0..capacity).rev().collect();
        Self {
            capacity,
            lru_k: lru_k.clamp(1, MAX_LRU_K),
            tick: 0,
            store,
            frames,
            free_slots,
            page_table: FxHashMap::default(),
            stats: BufferPoolStats::default(),
        }
    }

    pub fn stats(&self) -> BufferPoolStats {
        self.stats
    }

    pub fn allocate_page_id(&self) -> u32 {
        self.store.allocate_page_id()
    }

    pub fn store(&self) -> &S {
        &self.store
    }

    pub fn into_store(self) -> S {
        self.store
    }

    pub fn dirty_page_table(&self) -> FxHashMap<u32, u64> {
        let mut dpt = FxHashMap::default();
        for frame in self.frames.iter().flatten() {
            if frame.dirty {
                dpt.insert(frame.page_id, frame.rec_lsn);
            }
        }
        dpt
    }

    pub fn with_page<F, T>(&mut self, page_id: u32, op: F) -> DqlResult<Option<T>>
    where
        F: FnOnce(&SlottedPage) -> DqlResult<T>,
    {
        let Some(slot_idx) = self.ensure_resident(page_id)? else {
            return Ok(None);
        };
        let frame = self.frames[slot_idx].as_mut().unwrap();
        frame.pin_count += 1;
        let res = op(&frame.page);
        let frame = self.frames[slot_idx].as_mut().unwrap();
        frame.pin_count = frame.pin_count.saturating_sub(1);
        res.map(Some)
    }

    /// Recovery-safe page loader: treats all-zero sparse holes on disk as non-existent (`Ok(None)`)
    /// while preserving full CRC32C checks for all non-zero pages.
    pub fn load_page_for_recovery(&mut self, page_id: u32) -> DqlResult<Option<u64>> {
        self.tick += 1;
        if let Some(&slot_idx) = self.page_table.get(&page_id) {
            self.stats.hits += 1;
            let frame = self.frames[slot_idx].as_mut().unwrap();
            frame.history.record(self.tick);
            return Ok(Some(frame.page.lsn()));
        }
        self.stats.misses += 1;
        let Some(bytes) = self.store.load(page_id)? else {
            return Ok(None);
        };
        if bytes.iter().all(|&b| b == 0) {
            return Ok(None);
        }
        let page = SlottedPage::from_bytes(bytes)?;
        let lsn = page.lsn();
        let slot_idx = self.acquire_frame_slot()?;
        self.frames[slot_idx] = Some(Frame {
            page_id,
            page,
            pin_count: 0,
            dirty: false,
            rec_lsn: 0,
            history: AccessHistory::new(self.lru_k, self.tick),
        });
        self.page_table.insert(page_id, slot_idx);
        Ok(Some(lsn))
    }

    pub fn with_page_mut<F, T>(&mut self, page_id: u32, op: F) -> DqlResult<T>
    where
        F: FnOnce(&mut SlottedPage) -> DqlResult<T>,
    {
        let slot_idx = self.ensure_resident(page_id)?.ok_or_else(|| {
            dql_err!(
                ErrorCode::NotFound,
                "buffer_pool::with_page_mut",
                "page {} not found",
                page_id
            )
        })?;
        let frame = self.frames[slot_idx].as_mut().unwrap();
        frame.pin_count += 1;
        let res = op(&mut frame.page);
        let frame = self.frames[slot_idx].as_mut().unwrap();
        if res.is_ok() {
            let page_lsn = frame.page.lsn();
            if !frame.dirty {
                frame.dirty = true;
                frame.rec_lsn = page_lsn;
            } else if frame.rec_lsn == 0 && page_lsn > 0 {
                frame.rec_lsn = page_lsn;
            }
        }
        frame.pin_count = frame.pin_count.saturating_sub(1);
        res
    }

    pub fn insert_page(&mut self, page: SlottedPage) -> DqlResult<()> {
        let page_id = page.page_id();
        let page_lsn = page.lsn();
        self.tick += 1;
        if let Some(&slot_idx) = self.page_table.get(&page_id) {
            let frame = self.frames[slot_idx].as_mut().unwrap();
            frame.page = page;
            frame.dirty = true;
            if frame.rec_lsn == 0 {
                frame.rec_lsn = page_lsn;
            }
            frame.history.record(self.tick);
            return Ok(());
        }
        let slot_idx = self.acquire_frame_slot()?;
        self.frames[slot_idx] = Some(Frame {
            page_id,
            page,
            pin_count: 0,
            dirty: true,
            rec_lsn: page_lsn,
            history: AccessHistory::new(self.lru_k, self.tick),
        });
        self.page_table.insert(page_id, slot_idx);
        Ok(())
    }

    pub fn flush_all(&mut self) -> DqlResult<()> {
        for slot_idx in 0..self.frames.len() {
            if self.frames[slot_idx].as_ref().is_some_and(|f| f.dirty) {
                self.flush_slot(slot_idx)?;
            }
        }
        self.store.sync()?;
        Ok(())
    }

    fn ensure_resident(&mut self, page_id: u32) -> DqlResult<Option<usize>> {
        self.tick += 1;
        if let Some(&slot_idx) = self.page_table.get(&page_id) {
            self.stats.hits += 1;
            self.frames[slot_idx]
                .as_mut()
                .unwrap()
                .history
                .record(self.tick);
            return Ok(Some(slot_idx));
        }
        self.stats.misses += 1;
        let Some(bytes) = self.store.load(page_id)? else {
            return Ok(None);
        };
        let page = SlottedPage::from_bytes(bytes)?;
        let slot_idx = self.acquire_frame_slot()?;
        self.frames[slot_idx] = Some(Frame {
            page_id,
            page,
            pin_count: 0,
            dirty: false,
            rec_lsn: 0,
            history: AccessHistory::new(self.lru_k, self.tick),
        });
        self.page_table.insert(page_id, slot_idx);
        Ok(Some(slot_idx))
    }

    fn acquire_frame_slot(&mut self) -> DqlResult<usize> {
        if let Some(slot_idx) = self.free_slots.pop() {
            return Ok(slot_idx);
        }
        self.evict_lru_k()
    }

    fn flush_slot(&mut self, slot_idx: usize) -> DqlResult<()> {
        if let Some(frame) = self.frames[slot_idx].as_mut()
            && frame.dirty
        {
            let page_id = frame.page_id;
            let persisted = frame.page.as_persisted_bytes();
            self.store.save(page_id, persisted)?;
            frame.dirty = false;
            frame.rec_lsn = 0;
            self.stats.flushes += 1;
        }
        Ok(())
    }

    fn evict_lru_k(&mut self) -> DqlResult<usize> {
        let mut victim: Option<(usize, (u8, u64))> = None;
        for (idx, frame_opt) in self.frames.iter().enumerate() {
            let Some(frame) = frame_opt else {
                return Ok(idx);
            };
            if frame.pin_count > 0 {
                continue;
            }
            let key = frame.history.eviction_key();
            if victim.is_none_or(|(_, best)| key < best) {
                victim = Some((idx, key));
            }
        }
        let Some((victim_idx, _)) = victim else {
            return Err(dql_err!(
                ErrorCode::StorageError,
                "buffer_pool::evict_lru_k",
                "all {} buffer frames are pinned",
                self.capacity
            ));
        };
        self.flush_slot(victim_idx)?;
        if let Some(old) = self.frames[victim_idx].take() {
            self.page_table.remove(&old.page_id);
        }
        self.stats.evictions += 1;
        Ok(victim_idx)
    }
}

/// O(log N) Free Space Map backed by a BTreeSet ordered by `(free_bytes, page_id)`.
#[derive(Debug, Clone, Default)]
pub struct FreeSpaceMap {
    by_page: FxHashMap<u32, usize>,
    by_space: BTreeSet<(usize, u32)>,
}

impl FreeSpaceMap {
    pub fn update(&mut self, page_id: u32, free_bytes: usize) {
        if let Some(old) = self.by_page.insert(page_id, free_bytes) {
            self.by_space.remove(&(old, page_id));
        }
        self.by_space.insert((free_bytes, page_id));
    }

    pub fn remove(&mut self, page_id: u32) {
        if let Some(old) = self.by_page.remove(&page_id) {
            self.by_space.remove(&(old, page_id));
        }
    }

    pub fn find_page_with_space(&self, required: usize) -> Option<u32> {
        self.by_space
            .range((required, 0)..)
            .next()
            .map(|&(_, page_id)| page_id)
    }
}

#[derive(Debug, Clone, Default)]
pub struct VisibilityMap {
    all_visible: FxHashSet<u32>,
}

impl VisibilityMap {
    pub fn mark_all_visible(&mut self, page_id: u32) {
        self.all_visible.insert(page_id);
    }

    pub fn clear(&mut self, page_id: u32) {
        self.all_visible.remove(&page_id);
    }

    pub fn is_all_visible(&self, page_id: u32) -> bool {
        self.all_visible.contains(&page_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::page::{PageType, SlottedPage};

    #[test]
    fn buffer_pool_lru_k_resists_scan_pollution() {
        let store = MemoryPageStore::default();
        let mut pool = BufferPool::new(2, 2, store);

        let mut p1 = SlottedPage::new(1, PageType::Data, 1, 256).unwrap();
        p1.insert_record(b"hot").unwrap();
        pool.insert_page(p1).unwrap();
        pool.with_page(1, |_| Ok(())).unwrap();

        let mut p2 = SlottedPage::new(2, PageType::Data, 1, 256).unwrap();
        p2.insert_record(b"cold").unwrap();
        pool.insert_page(p2).unwrap();

        let mut p3 = SlottedPage::new(3, PageType::Data, 1, 256).unwrap();
        p3.insert_record(b"new").unwrap();
        pool.insert_page(p3).unwrap();

        assert!(pool.page_table.contains_key(&1));
        assert!(!pool.page_table.contains_key(&2));
        assert!(pool.page_table.contains_key(&3));

        let reloaded = pool
            .with_page(2, |p| Ok(p.read_record_slice(0)?.unwrap().to_vec()))
            .unwrap()
            .unwrap();
        assert_eq!(reloaded, b"cold");
    }

    #[test]
    fn free_space_map_best_fit_log_n() {
        let mut fsm = FreeSpaceMap::default();
        fsm.update(5, 100);
        fsm.update(2, 80);
        fsm.update(9, 200);
        assert_eq!(fsm.find_page_with_space(90), Some(5));
        assert_eq!(fsm.find_page_with_space(150), Some(9));
        assert_eq!(fsm.find_page_with_space(201), None);
        fsm.update(5, 10);
        assert_eq!(fsm.find_page_with_space(90), Some(9));
    }
}
