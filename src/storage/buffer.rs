use std::collections::{HashMap, HashSet, VecDeque};

use crate::{
    dql_err,
    error::{DqlResult, ErrorCode},
};

use super::page::SlottedPage;

pub trait PageStore {
    fn load(&self, page_id: u32) -> DqlResult<Option<Vec<u8>>>;
    fn save(&mut self, page_id: u32, bytes: &[u8]) -> DqlResult<()>;
}

#[derive(Debug, Default, Clone)]
pub struct MemoryPageStore {
    pages: HashMap<u32, Vec<u8>>,
}

impl PageStore for MemoryPageStore {
    fn load(&self, page_id: u32) -> DqlResult<Option<Vec<u8>>> {
        Ok(self.pages.get(&page_id).cloned())
    }

    fn save(&mut self, page_id: u32, bytes: &[u8]) -> DqlResult<()> {
        self.pages.insert(page_id, bytes.to_vec());
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct Frame {
    page: SlottedPage,
    pin_count: usize,
    dirty: bool,
    accesses: VecDeque<u64>,
    clock_ref: bool,
}

#[derive(Debug, Clone)]
pub struct BufferPool<S: PageStore> {
    capacity: usize,
    lru_k: usize,
    clock_hand: usize,
    tick: u64,
    store: S,
    frames: HashMap<u32, Frame>,
    order: Vec<u32>,
}

#[derive(Debug, Clone, Default)]
pub struct FreeSpaceMap {
    free_bytes: HashMap<u32, usize>,
}

#[derive(Debug, Clone, Default)]
pub struct VisibilityMap {
    all_visible: HashSet<u32>,
}

impl<S: PageStore> BufferPool<S> {
    pub fn new(capacity: usize, lru_k: usize, store: S) -> Self {
        Self {
            capacity,
            lru_k: lru_k.max(1),
            clock_hand: 0,
            tick: 0,
            store,
            frames: HashMap::new(),
            order: Vec::new(),
        }
    }

    pub fn fetch_page(&mut self, page_id: u32) -> DqlResult<Option<&SlottedPage>> {
        self.touch(page_id);
        if self.frames.contains_key(&page_id) {
            let frame = self.frames.get_mut(&page_id).unwrap();
            frame.pin_count += 1;
            frame.clock_ref = true;
            return Ok(self.frames.get(&page_id).map(|frame| &frame.page));
        }
        let Some(bytes) = self.store.load(page_id)? else {
            return Ok(None);
        };
        if self.frames.len() >= self.capacity {
            self.evict_one()?;
        }
        let page = SlottedPage::from_bytes(bytes)?;
        self.frames.insert(
            page_id,
            Frame {
                page,
                pin_count: 1,
                dirty: false,
                accesses: VecDeque::from(vec![self.tick]),
                clock_ref: true,
            },
        );
        self.order.push(page_id);
        Ok(self.frames.get(&page_id).map(|frame| &frame.page))
    }

    pub fn insert_page(&mut self, page: SlottedPage) -> DqlResult<()> {
        let header = page.header()?;
        if self.frames.len() >= self.capacity && !self.frames.contains_key(&header.page_id) {
            self.evict_one()?;
        }
        self.touch(header.page_id);
        let frame = Frame {
            page,
            pin_count: 1,
            dirty: true,
            accesses: VecDeque::from(vec![self.tick]),
            clock_ref: true,
        };
        if !self.frames.contains_key(&header.page_id) {
            self.order.push(header.page_id);
        }
        self.frames.insert(header.page_id, frame);
        Ok(())
    }

    pub fn with_page_mut<F, T>(&mut self, page_id: u32, op: F) -> DqlResult<T>
    where
        F: FnOnce(&mut SlottedPage) -> DqlResult<T>,
    {
        self.touch(page_id);
        let frame = self.frames.get_mut(&page_id).ok_or_else(|| {
            dql_err!(
                ErrorCode::NotFound,
                "buffer_pool::with_page_mut",
                "page {} not resident",
                page_id
            )
        })?;
        frame.pin_count += 1;
        frame.dirty = true;
        frame.clock_ref = true;
        frame.accesses.push_back(self.tick);
        while frame.accesses.len() > self.lru_k {
            frame.accesses.pop_front();
        }
        let result = op(&mut frame.page);
        frame.pin_count = frame.pin_count.saturating_sub(1);
        result
    }

    pub fn unpin(&mut self, page_id: u32) -> DqlResult<()> {
        let frame = self.frames.get_mut(&page_id).ok_or_else(|| {
            dql_err!(
                ErrorCode::NotFound,
                "buffer_pool::unpin",
                "page {} not resident",
                page_id
            )
        })?;
        frame.pin_count = frame.pin_count.saturating_sub(1);
        Ok(())
    }

    pub fn flush_all(&mut self) -> DqlResult<()> {
        let ids = self.order.clone();
        for page_id in ids {
            self.flush_page(page_id)?;
        }
        Ok(())
    }

    pub fn into_store(self) -> S {
        self.store
    }

    fn flush_page(&mut self, page_id: u32) -> DqlResult<()> {
        let frame = self.frames.get_mut(&page_id).ok_or_else(|| {
            dql_err!(
                ErrorCode::NotFound,
                "buffer_pool::flush_page",
                "page {} not resident",
                page_id
            )
        })?;
        if frame.dirty {
            self.store.save(page_id, frame.page.as_bytes())?;
            frame.dirty = false;
        }
        Ok(())
    }

    fn evict_one(&mut self) -> DqlResult<()> {
        if self.order.is_empty() {
            return Err(dql_err!(
                ErrorCode::StorageError,
                "buffer_pool::evict_one",
                "no pages to evict"
            ));
        }
        let mut candidate = None;
        let len = self.order.len();
        for _ in 0..len * 2 {
            let idx = self.clock_hand % self.order.len();
            let page_id = self.order[idx];
            let frame = self.frames.get_mut(&page_id).unwrap();
            if frame.pin_count > 0 {
                self.clock_hand = (self.clock_hand + 1) % self.order.len();
                continue;
            }
            if frame.clock_ref {
                frame.clock_ref = false;
                self.clock_hand = (self.clock_hand + 1) % self.order.len();
                continue;
            }
            candidate = Some((idx, page_id));
            break;
        }
        let (idx, page_id) = candidate.ok_or_else(|| {
            dql_err!(
                ErrorCode::StorageError,
                "buffer_pool::evict_one",
                "all pages are pinned"
            )
        })?;
        self.flush_page(page_id)?;
        self.frames.remove(&page_id);
        self.order.remove(idx);
        if !self.order.is_empty() {
            self.clock_hand %= self.order.len();
        } else {
            self.clock_hand = 0;
        }
        Ok(())
    }

    fn touch(&mut self, page_id: u32) {
        self.tick += 1;
        if let Some(frame) = self.frames.get_mut(&page_id) {
            frame.accesses.push_back(self.tick);
            while frame.accesses.len() > self.lru_k {
                frame.accesses.pop_front();
            }
            frame.clock_ref = true;
        }
    }
}

impl FreeSpaceMap {
    pub fn update(&mut self, page_id: u32, free_bytes: usize) {
        self.free_bytes.insert(page_id, free_bytes);
    }

    pub fn find_page_with_space(&self, required: usize) -> Option<u32> {
        self.free_bytes
            .iter()
            .filter(|(_, free)| **free >= required)
            .min_by_key(|(page_id, _)| *page_id)
            .map(|(page_id, _)| *page_id)
    }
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
    fn buffer_pool_flushes_dirty_pages() {
        let store = MemoryPageStore::default();
        let mut pool = BufferPool::new(2, 2, store);
        let mut page = SlottedPage::new(1, PageType::Data, 9, 256).unwrap();
        page.insert_record(b"row").unwrap();
        pool.insert_page(page).unwrap();
        pool.unpin(1).unwrap();
        pool.flush_all().unwrap();
        let store = pool.into_store();
        assert!(store.load(1).unwrap().is_some());
    }

    #[test]
    fn free_space_map_finds_suitable_page() {
        let mut fsm = FreeSpaceMap::default();
        fsm.update(5, 100);
        fsm.update(2, 80);
        assert_eq!(fsm.find_page_with_space(90), Some(5));
        assert_eq!(fsm.find_page_with_space(101), None);
    }
}
