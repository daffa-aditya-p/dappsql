use crate::{
    checksum::Crc32cHasher,
    dql_err,
    error::{DqlResult, ErrorCode},
};

pub const PAGE_MAGIC: u32 = 0xDABE_0002;
pub const PAGE_HEADER_SIZE: usize = 40;
pub const SLOT_SIZE: usize = 4;

pub const PAGE_FLAG_ALL_VISIBLE: u16 = 0x0001;
pub const PAGE_FLAG_HAS_DEAD_SLOTS: u16 = 0x0002;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
pub enum PageType {
    Data = 1,
    Index = 2,
    Overflow = 3,
    Free = 4,
    Meta = 5,
    Wal = 6,
}

impl PageType {
    fn from_u16(value: u16) -> DqlResult<Self> {
        match value {
            1 => Ok(Self::Data),
            2 => Ok(Self::Index),
            3 => Ok(Self::Overflow),
            4 => Ok(Self::Free),
            5 => Ok(Self::Meta),
            6 => Ok(Self::Wal),
            _ => Err(dql_err!(
                ErrorCode::StorageError,
                "page_type",
                "invalid page type {}",
                value
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageHeader {
    pub magic: u32,
    pub page_id: u32,
    pub page_type: PageType,
    pub free_space_offset: u16,
    pub slot_count: u16,
    pub live_count: u16,
    pub flags: u16,
    pub table_id: u32,
    pub next_page_id: u32,
    pub lsn: u64,
    pub checksum: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotEntry {
    pub offset: u16,
    pub length: u16,
}

/// High-performance slotted page supporting:
/// - Full 64-bit page LSN for ARIES recovery
/// - Zero-copy record slice access
/// - Automatic in-place fragmentation compaction preserving live slot IDs
/// - Dead-slot reuse
/// - Zero-allocation hardware-accelerated CRC32C checksum verification
#[derive(Debug, Clone)]
pub struct SlottedPage {
    page_size: usize,
    bytes: Vec<u8>,
    checksum_dirty: bool,
}

impl SlottedPage {
    pub fn new(
        page_id: u32,
        page_type: PageType,
        table_id: u32,
        page_size: usize,
    ) -> DqlResult<Self> {
        if page_size < PAGE_HEADER_SIZE + SLOT_SIZE || page_size > u16::MAX as usize {
            return Err(dql_err!(
                ErrorCode::StorageError,
                "slotted_page::new",
                "invalid page size {} (must be in {}..={})",
                page_size,
                PAGE_HEADER_SIZE + SLOT_SIZE,
                u16::MAX
            ));
        }
        let mut bytes = vec![0_u8; page_size];
        let header = PageHeader {
            magic: PAGE_MAGIC,
            page_id,
            page_type,
            free_space_offset: page_size as u16,
            slot_count: 0,
            live_count: 0,
            flags: 0,
            table_id,
            next_page_id: 0,
            lsn: 0,
            checksum: 0,
        };
        write_header(&mut bytes, &header);
        let mut page = Self {
            page_size,
            bytes,
            checksum_dirty: true,
        };
        page.refresh_checksum();
        Ok(page)
    }

    pub fn from_bytes(bytes: Vec<u8>) -> DqlResult<Self> {
        if bytes.len() < PAGE_HEADER_SIZE || bytes.len() > u16::MAX as usize {
            return Err(dql_err!(
                ErrorCode::StorageError,
                "slotted_page::from_bytes",
                "invalid page byte length {}",
                bytes.len()
            ));
        }
        let page = Self {
            page_size: bytes.len(),
            bytes,
            checksum_dirty: false,
        };
        let header = page.header()?;
        if header.magic != PAGE_MAGIC {
            return Err(dql_err!(
                ErrorCode::StorageError,
                "slotted_page::from_bytes",
                "bad page magic 0x{:08x}",
                header.magic
            ));
        }
        let slot_dir_end = PAGE_HEADER_SIZE + header.slot_count as usize * SLOT_SIZE;
        if (header.free_space_offset as usize) < slot_dir_end
            || (header.free_space_offset as usize) > page.page_size
        {
            return Err(dql_err!(
                ErrorCode::StorageError,
                "slotted_page::from_bytes",
                "corrupted page offsets (free_space_offset={}, slot_dir_end={}, page_size={})",
                header.free_space_offset,
                slot_dir_end,
                page.page_size
            ));
        }
        page.verify_checksum()?;
        Ok(page)
    }

    #[inline]
    pub fn header(&self) -> DqlResult<PageHeader> {
        read_header(&self.bytes)
    }

    #[inline]
    pub fn page_id(&self) -> u32 {
        u32::from_le_bytes([self.bytes[4], self.bytes[5], self.bytes[6], self.bytes[7]])
    }

    #[inline]
    pub fn table_id(&self) -> u32 {
        u32::from_le_bytes([
            self.bytes[20],
            self.bytes[21],
            self.bytes[22],
            self.bytes[23],
        ])
    }

    #[inline]
    pub fn lsn(&self) -> u64 {
        u64::from_le_bytes([
            self.bytes[28],
            self.bytes[29],
            self.bytes[30],
            self.bytes[31],
            self.bytes[32],
            self.bytes[33],
            self.bytes[34],
            self.bytes[35],
        ])
    }

    #[inline]
    pub fn next_page_id(&self) -> u32 {
        u32::from_le_bytes([
            self.bytes[24],
            self.bytes[25],
            self.bytes[26],
            self.bytes[27],
        ])
    }

    pub fn set_next_page_id(&mut self, next_page_id: u32) {
        self.bytes[24..28].copy_from_slice(&next_page_id.to_le_bytes());
        self.checksum_dirty = true;
    }

    #[inline]
    pub fn page_size(&self) -> usize {
        self.page_size
    }

    #[inline]
    pub fn page_type(&self) -> DqlResult<PageType> {
        PageType::from_u16(u16::from_le_bytes([self.bytes[8], self.bytes[9]]))
    }

    /// Maximum single-record byte length that fits inline inside an empty data page.
    #[inline]
    pub fn max_inline_record_size(&self) -> usize {
        self.page_size.saturating_sub(PAGE_HEADER_SIZE + SLOT_SIZE)
    }

    /// Maximum raw payload bytes stored per `PageType::Overflow` page.
    #[inline]
    pub const fn max_overflow_chunk_size(page_size: usize) -> usize {
        page_size.saturating_sub(PAGE_HEADER_SIZE)
    }

    /// Write a raw overflow chunk and forward link (`next_page_id`) into a `PageType::Overflow` page.
    pub fn write_overflow_chunk(&mut self, chunk: &[u8], next_page_id: u32) -> DqlResult<()> {
        let cap = Self::max_overflow_chunk_size(self.page_size);
        if chunk.len() > cap {
            return Err(dql_err!(
                ErrorCode::StorageError,
                "slotted_page::write_overflow_chunk",
                "overflow chunk {} exceeds page capacity {}",
                chunk.len(),
                cap
            ));
        }
        self.bytes[PAGE_HEADER_SIZE..PAGE_HEADER_SIZE + chunk.len()].copy_from_slice(chunk);
        self.bytes[PAGE_HEADER_SIZE + chunk.len()..self.page_size].fill(0);
        // Header fields: slot_count = 0, live_count = chunk byte length, free_space_offset = page_size.
        self.bytes[10..12].copy_from_slice(&(self.page_size as u16).to_le_bytes());
        self.bytes[12..14].copy_from_slice(&0u16.to_le_bytes());
        self.bytes[14..16].copy_from_slice(&(chunk.len() as u16).to_le_bytes());
        self.bytes[24..28].copy_from_slice(&next_page_id.to_le_bytes());
        self.checksum_dirty = true;
        Ok(())
    }

    /// Read `(chunk_bytes, next_page_id)` from a `PageType::Overflow` page.
    pub fn read_overflow_chunk(&self) -> DqlResult<(&[u8], u32)> {
        let chunk_len = self.live_count() as usize;
        let end = PAGE_HEADER_SIZE + chunk_len;
        if end > self.page_size {
            return Err(dql_err!(
                ErrorCode::StorageError,
                "slotted_page::read_overflow_chunk",
                "corrupted overflow chunk length {}",
                chunk_len
            ));
        }
        Ok((&self.bytes[PAGE_HEADER_SIZE..end], self.next_page_id()))
    }

    #[inline]
    pub fn slot_count(&self) -> u16 {
        u16::from_le_bytes([self.bytes[12], self.bytes[13]])
    }

    #[inline]
    pub fn live_count(&self) -> u16 {
        u16::from_le_bytes([self.bytes[14], self.bytes[15]])
    }

    #[inline]
    fn free_space_offset(&self) -> usize {
        u16::from_le_bytes([self.bytes[10], self.bytes[11]]) as usize
    }

    /// Contiguous free space currently available without compaction.
    #[inline]
    pub fn contiguous_free_space(&self) -> usize {
        let slot_end = PAGE_HEADER_SIZE + self.slot_count() as usize * SLOT_SIZE;
        self.free_space_offset().saturating_sub(slot_end)
    }

    /// Total free space including fragmented space recoverable by compaction.
    pub fn free_space(&self) -> DqlResult<usize> {
        let slot_count = self.slot_count() as usize;
        let slot_dir_end = PAGE_HEADER_SIZE + slot_count * SLOT_SIZE;
        let mut live_payload = 0usize;
        for slot_id in 0..slot_count {
            let pos = PAGE_HEADER_SIZE + slot_id * SLOT_SIZE;
            let len = u16::from_le_bytes([self.bytes[pos + 2], self.bytes[pos + 3]]) as usize;
            live_payload += len;
        }
        Ok(self.page_size.saturating_sub(slot_dir_end + live_payload))
    }

    /// Find a reusable tombstoned slot ID, if any.
    fn find_dead_slot(&self) -> Option<u16> {
        let slot_count = self.slot_count();
        if self.live_count() >= slot_count {
            return None;
        }
        for slot_id in 0..slot_count {
            let pos = PAGE_HEADER_SIZE + slot_id as usize * SLOT_SIZE;
            let len = u16::from_le_bytes([self.bytes[pos + 2], self.bytes[pos + 3]]);
            if len == 0 {
                return Some(slot_id);
            }
        }
        None
    }

    /// Insert a record payload, automatically reusing dead slots or compacting fragmented space.
    pub fn insert_record(&mut self, record: &[u8]) -> DqlResult<u16> {
        if record.is_empty() || record.len() > u16::MAX as usize {
            return Err(dql_err!(
                ErrorCode::StorageError,
                "slotted_page::insert",
                "invalid record size {}",
                record.len()
            ));
        }

        let reuse_slot = self.find_dead_slot();
        let slot_overhead = if reuse_slot.is_some() { 0 } else { SLOT_SIZE };
        let required = record.len() + slot_overhead;

        if self.contiguous_free_space() < required {
            // Check if compacting fragmented dead records frees enough room.
            if self.free_space()? < required {
                return Err(dql_err!(
                    ErrorCode::StorageError,
                    "slotted_page::insert",
                    "page full (need {}, available {})",
                    required,
                    self.free_space()?
                ));
            }
            self.compact()?;
            if self.contiguous_free_space() < required {
                return Err(dql_err!(
                    ErrorCode::StorageError,
                    "slotted_page::insert",
                    "page full after compaction"
                ));
            }
        }

        let mut header = self.header()?;
        let data_end = header.free_space_offset as usize;
        let new_start = data_end - record.len();
        self.bytes[new_start..data_end].copy_from_slice(record);

        let slot_id = if let Some(dead_slot) = reuse_slot {
            dead_slot
        } else {
            let id = header.slot_count;
            header.slot_count += 1;
            id
        };

        let slot_pos = PAGE_HEADER_SIZE + slot_id as usize * SLOT_SIZE;
        self.bytes[slot_pos..slot_pos + 2].copy_from_slice(&(new_start as u16).to_le_bytes());
        self.bytes[slot_pos + 2..slot_pos + 4]
            .copy_from_slice(&(record.len() as u16).to_le_bytes());

        header.live_count += 1;
        header.free_space_offset = new_start as u16;
        header.flags &= !PAGE_FLAG_ALL_VISIBLE;
        write_header(&mut self.bytes, &header);
        self.checksum_dirty = true;
        Ok(slot_id)
    }

    /// Deterministic slot insert/overwrite used by ARIES Redo/Undo replay to restore exact `(page_id, slot_id)`.
    ///
    /// Replaying a full tuple image onto a slot that is still live (MVCC `xmax` patches, CLRs)
    /// must not double-count the old payload: if the new image fits in the old extent it is
    /// overwritten in place, otherwise the old payload is released before space is computed.
    pub fn restore_slot(&mut self, slot_id: u16, record: &[u8]) -> DqlResult<()> {
        if record.is_empty() || record.len() > u16::MAX as usize {
            return Err(dql_err!(
                ErrorCode::StorageError,
                "slotted_page::restore_slot",
                "invalid record size {}",
                record.len()
            ));
        }
        let mut header = self.header()?;

        // Fast path: live slot whose extent can hold the new image -> overwrite in place.
        if slot_id < header.slot_count {
            let slot_pos = PAGE_HEADER_SIZE + slot_id as usize * SLOT_SIZE;
            let offset =
                u16::from_le_bytes([self.bytes[slot_pos], self.bytes[slot_pos + 1]]) as usize;
            let old_len =
                u16::from_le_bytes([self.bytes[slot_pos + 2], self.bytes[slot_pos + 3]]) as usize;
            if old_len > 0 && record.len() <= old_len && offset + old_len <= self.page_size {
                self.bytes[offset..offset + record.len()].copy_from_slice(record);
                self.bytes[slot_pos + 2..slot_pos + 4]
                    .copy_from_slice(&(record.len() as u16).to_le_bytes());
                if record.len() < old_len {
                    header.flags |= PAGE_FLAG_HAS_DEAD_SLOTS;
                }
                header.flags &= !PAGE_FLAG_ALL_VISIBLE;
                write_header(&mut self.bytes, &header);
                self.checksum_dirty = true;
                return Ok(());
            }
            if old_len > 0 {
                let avail_after_release = self.free_space()? + old_len;
                if avail_after_release < record.len() {
                    return Err(dql_err!(
                        ErrorCode::StorageError,
                        "slotted_page::restore_slot",
                        "insufficient page space during WAL replay (page {}, slot {}, need {}, free {})",
                        header.page_id,
                        slot_id,
                        record.len(),
                        avail_after_release
                    ));
                }
                // Release the old payload so compaction can reclaim it for the new image.
                self.bytes[slot_pos..slot_pos + 4].fill(0);
                header.live_count = header.live_count.saturating_sub(1);
                write_header(&mut self.bytes, &header);
            }
        }

        let grow_slots = if slot_id >= header.slot_count {
            (slot_id - header.slot_count + 1) as usize
        } else {
            0
        };
        let required = record.len() + grow_slots * SLOT_SIZE;
        if self.contiguous_free_space() < required {
            self.compact()?;
            header = self.header()?;
            // Compaction may trim trailing dead slots, which changes how many must be regrown.
            let grow_after = if slot_id >= header.slot_count {
                (slot_id - header.slot_count + 1) as usize
            } else {
                0
            };
            if self.contiguous_free_space() < record.len() + grow_after * SLOT_SIZE {
                return Err(dql_err!(
                    ErrorCode::StorageError,
                    "slotted_page::restore_slot",
                    "insufficient page space during WAL replay (page {}, slot {}, need {}, free {})",
                    header.page_id,
                    slot_id,
                    record.len() + grow_after * SLOT_SIZE,
                    self.contiguous_free_space()
                ));
            }
        }
        if slot_id >= header.slot_count {
            for s in header.slot_count..=slot_id {
                let pos = PAGE_HEADER_SIZE + s as usize * SLOT_SIZE;
                self.bytes[pos..pos + 4].fill(0);
            }
            header.slot_count = slot_id + 1;
        }
        let slot_pos = PAGE_HEADER_SIZE + slot_id as usize * SLOT_SIZE;
        let data_end = header.free_space_offset as usize;
        let new_start = data_end - record.len();
        self.bytes[new_start..data_end].copy_from_slice(record);
        self.bytes[slot_pos..slot_pos + 2].copy_from_slice(&(new_start as u16).to_le_bytes());
        self.bytes[slot_pos + 2..slot_pos + 4]
            .copy_from_slice(&(record.len() as u16).to_le_bytes());
        header.live_count += 1;
        header.free_space_offset = new_start as u16;
        header.flags &= !PAGE_FLAG_ALL_VISIBLE;
        if header.live_count < header.slot_count {
            header.flags |= PAGE_FLAG_HAS_DEAD_SLOTS;
        }
        write_header(&mut self.bytes, &header);
        self.checksum_dirty = true;
        Ok(())
    }

    /// Defragment the page by packing all live records tightly at the end of the page,
    /// preserving every live slot's `slot_id` so secondary index pointers remain valid.
    pub fn compact(&mut self) -> DqlResult<()> {
        let mut header = self.header()?;
        let slot_count = header.slot_count as usize;
        let mut live_records: Vec<(usize, Vec<u8>)> =
            Vec::with_capacity(header.live_count as usize);

        for slot_id in 0..slot_count {
            let pos = PAGE_HEADER_SIZE + slot_id * SLOT_SIZE;
            let offset = u16::from_le_bytes([self.bytes[pos], self.bytes[pos + 1]]) as usize;
            let length = u16::from_le_bytes([self.bytes[pos + 2], self.bytes[pos + 3]]) as usize;
            if length > 0 {
                if offset + length > self.page_size {
                    return Err(dql_err!(
                        ErrorCode::StorageError,
                        "slotted_page::compact",
                        "corrupt slot {} bounds ({}+{} > {})",
                        slot_id,
                        offset,
                        length,
                        self.page_size
                    ));
                }
                live_records.push((slot_id, self.bytes[offset..offset + length].to_vec()));
            }
        }

        // Trim trailing dead slots if any so slot directory can shrink cleanly when tail is dead.
        let mut new_slot_count = slot_count;
        while new_slot_count > 0 {
            let pos = PAGE_HEADER_SIZE + (new_slot_count - 1) * SLOT_SIZE;
            let length = u16::from_le_bytes([self.bytes[pos + 2], self.bytes[pos + 3]]);
            if length == 0 {
                new_slot_count -= 1;
            } else {
                break;
            }
        }

        let slot_dir_end = PAGE_HEADER_SIZE + new_slot_count * SLOT_SIZE;
        self.bytes[slot_dir_end..].fill(0);

        let mut cursor = self.page_size;
        for (slot_id, payload) in live_records {
            cursor -= payload.len();
            self.bytes[cursor..cursor + payload.len()].copy_from_slice(&payload);
            let pos = PAGE_HEADER_SIZE + slot_id * SLOT_SIZE;
            self.bytes[pos..pos + 2].copy_from_slice(&(cursor as u16).to_le_bytes());
            self.bytes[pos + 2..pos + 4].copy_from_slice(&(payload.len() as u16).to_le_bytes());
        }

        header.slot_count = new_slot_count as u16;
        header.free_space_offset = cursor as u16;
        if header.live_count == header.slot_count {
            header.flags &= !PAGE_FLAG_HAS_DEAD_SLOTS;
        }
        write_header(&mut self.bytes, &header);
        self.checksum_dirty = true;
        Ok(())
    }

    #[inline]
    pub fn get_slot(&self, slot_id: u16) -> DqlResult<Option<SlotEntry>> {
        let slot_count = self.slot_count();
        if slot_id >= slot_count {
            return Ok(None);
        }
        let pos = PAGE_HEADER_SIZE + slot_id as usize * SLOT_SIZE;
        let offset = u16::from_le_bytes([self.bytes[pos], self.bytes[pos + 1]]);
        let length = u16::from_le_bytes([self.bytes[pos + 2], self.bytes[pos + 3]]);
        if length == 0 {
            return Ok(None);
        }
        let end = offset as usize + length as usize;
        if end > self.page_size {
            return Err(dql_err!(
                ErrorCode::StorageError,
                "slotted_page::get_slot",
                "slot {} out of bounds",
                slot_id
            ));
        }
        Ok(Some(SlotEntry { offset, length }))
    }

    /// Zero-copy read of a live record's bytes.
    #[inline]
    pub fn read_record_slice(&self, slot_id: u16) -> DqlResult<Option<&[u8]>> {
        let Some(slot) = self.get_slot(slot_id)? else {
            return Ok(None);
        };
        let start = slot.offset as usize;
        let end = start + slot.length as usize;
        Ok(Some(&self.bytes[start..end]))
    }

    /// Zero-copy mutable access for fast in-place MVCC header updates (e.g., setting xmax/cmax).
    #[inline]
    pub fn read_record_slice_mut(&mut self, slot_id: u16) -> DqlResult<Option<&mut [u8]>> {
        let Some(slot) = self.get_slot(slot_id)? else {
            return Ok(None);
        };
        self.checksum_dirty = true;
        let start = slot.offset as usize;
        let end = start + slot.length as usize;
        Ok(Some(&mut self.bytes[start..end]))
    }

    /// Owned copy convenience method (backwards-compatible).
    pub fn read_record(&self, slot_id: u16) -> DqlResult<Option<Vec<u8>>> {
        Ok(self.read_record_slice(slot_id)?.map(|s| s.to_vec()))
    }

    pub fn overwrite_record(&mut self, slot_id: u16, bytes: &[u8]) -> DqlResult<()> {
        let slot = self.get_slot(slot_id)?.ok_or_else(|| {
            dql_err!(
                ErrorCode::NotFound,
                "slotted_page::overwrite",
                "slot {} not found",
                slot_id
            )
        })?;
        if bytes.len() != slot.length as usize {
            return Err(dql_err!(
                ErrorCode::StorageError,
                "slotted_page::overwrite",
                "overwrite requires fixed-size update (expected {}, got {})",
                slot.length,
                bytes.len()
            ));
        }
        let start = slot.offset as usize;
        let end = start + slot.length as usize;
        self.bytes[start..end].copy_from_slice(bytes);
        self.checksum_dirty = true;
        Ok(())
    }

    pub fn delete_record(&mut self, slot_id: u16) -> DqlResult<()> {
        let mut header = self.header()?;
        if slot_id >= header.slot_count {
            return Err(dql_err!(
                ErrorCode::NotFound,
                "slotted_page::delete",
                "slot {} not found",
                slot_id
            ));
        }
        let pos = PAGE_HEADER_SIZE + slot_id as usize * SLOT_SIZE;
        let old_len = u16::from_le_bytes([self.bytes[pos + 2], self.bytes[pos + 3]]);
        if old_len > 0 {
            self.bytes[pos..pos + 4].fill(0);
            header.live_count = header.live_count.saturating_sub(1);
            header.flags |= PAGE_FLAG_HAS_DEAD_SLOTS;
            header.flags &= !PAGE_FLAG_ALL_VISIBLE;
            write_header(&mut self.bytes, &header);
            self.checksum_dirty = true;
        }
        Ok(())
    }

    pub fn set_lsn(&mut self, lsn: u64) -> DqlResult<()> {
        self.bytes[28..36].copy_from_slice(&lsn.to_le_bytes());
        self.checksum_dirty = true;
        Ok(())
    }

    /// Ensure checksum is up-to-date and return the raw page slice ready for persistence.
    pub fn as_persisted_bytes(&mut self) -> &[u8] {
        if self.checksum_dirty {
            self.refresh_checksum();
        }
        &self.bytes
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Zero-allocation streaming CRC32C calculation (hashes header[0..36] + zeroed checksum[4] + body[40..]).
    pub fn refresh_checksum(&mut self) {
        let checksum = compute_page_crc32c(&self.bytes);
        self.bytes[36..40].copy_from_slice(&checksum.to_le_bytes());
        self.checksum_dirty = false;
    }

    pub fn verify_checksum(&self) -> DqlResult<()> {
        let stored = u32::from_le_bytes([
            self.bytes[36],
            self.bytes[37],
            self.bytes[38],
            self.bytes[39],
        ]);
        let actual = compute_page_crc32c(&self.bytes);
        if stored != actual {
            return Err(dql_err!(
                ErrorCode::StorageError,
                "slotted_page::verify",
                "page {} checksum mismatch (stored=0x{:08x}, actual=0x{:08x})",
                self.page_id(),
                stored,
                actual
            ));
        }
        Ok(())
    }
}

#[inline]
fn compute_page_crc32c(bytes: &[u8]) -> u32 {
    let mut hasher = Crc32cHasher::new();
    hasher.update(&bytes[0..36]);
    hasher.update(&[0u8; 4]);
    hasher.update(&bytes[40..]);
    hasher.finalize()
}

fn write_header(target: &mut [u8], header: &PageHeader) {
    target[0..4].copy_from_slice(&header.magic.to_le_bytes());
    target[4..8].copy_from_slice(&header.page_id.to_le_bytes());
    target[8..10].copy_from_slice(&(header.page_type as u16).to_le_bytes());
    target[10..12].copy_from_slice(&header.free_space_offset.to_le_bytes());
    target[12..14].copy_from_slice(&header.slot_count.to_le_bytes());
    target[14..16].copy_from_slice(&header.live_count.to_le_bytes());
    target[16..18].copy_from_slice(&header.flags.to_le_bytes());
    target[18..20].copy_from_slice(&0_u16.to_le_bytes());
    target[20..24].copy_from_slice(&header.table_id.to_le_bytes());
    target[24..28].copy_from_slice(&header.next_page_id.to_le_bytes());
    target[28..36].copy_from_slice(&header.lsn.to_le_bytes());
    target[36..40].copy_from_slice(&header.checksum.to_le_bytes());
}

fn read_header(bytes: &[u8]) -> DqlResult<PageHeader> {
    if bytes.len() < PAGE_HEADER_SIZE {
        return Err(dql_err!(
            ErrorCode::StorageError,
            "slotted_page::read_header",
            "page smaller than header"
        ));
    }
    Ok(PageHeader {
        magic: u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        page_id: u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
        page_type: PageType::from_u16(u16::from_le_bytes([bytes[8], bytes[9]]))?,
        free_space_offset: u16::from_le_bytes([bytes[10], bytes[11]]),
        slot_count: u16::from_le_bytes([bytes[12], bytes[13]]),
        live_count: u16::from_le_bytes([bytes[14], bytes[15]]),
        flags: u16::from_le_bytes([bytes[16], bytes[17]]),
        table_id: u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]),
        next_page_id: u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]),
        lsn: u64::from_le_bytes([
            bytes[28], bytes[29], bytes[30], bytes[31], bytes[32], bytes[33], bytes[34], bytes[35],
        ]),
        checksum: u32::from_le_bytes([bytes[36], bytes[37], bytes[38], bytes[39]]),
    })
}

pub use crate::checksum::crc32;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slotted_page_round_trip_and_compaction() {
        let mut page = SlottedPage::new(7, PageType::Data, 11, 256).unwrap();
        let s0 = page.insert_record(&[1u8; 60]).unwrap();
        let s1 = page.insert_record(&[2u8; 60]).unwrap();
        let s2 = page.insert_record(&[3u8; 60]).unwrap();
        assert_eq!((s0, s1, s2), (0, 1, 2));

        // Page is now nearly full; deleting s0 and s2 should trigger compaction on next insert.
        page.delete_record(s0).unwrap();
        page.delete_record(s2).unwrap();
        let s3 = page.insert_record(&[4u8; 100]).unwrap();
        // s0 was dead so slot 0 gets reused, while s1 keeps its exact slot ID!
        assert_eq!(s3, 0);
        assert_eq!(page.read_record_slice(s1).unwrap().unwrap(), &[2u8; 60]);
        assert_eq!(page.read_record_slice(s3).unwrap().unwrap(), &[4u8; 100]);

        page.set_lsn(123_456_789_012).unwrap();
        let persisted = page.as_persisted_bytes().to_vec();
        let loaded = SlottedPage::from_bytes(persisted).unwrap();
        assert_eq!(loaded.lsn(), 123_456_789_012);
        assert_eq!(loaded.read_record_slice(s1).unwrap().unwrap(), &[2u8; 60]);
    }

    #[test]
    fn restore_slot_on_full_page_overwrites_shrinks_and_grows() {
        // 256-byte page: 40-byte header -> 216 bytes usable.
        // 3 slots * 4 bytes = 12 bytes directory -> 204 bytes payload capacity (exact 100% full!).
        let mut page = SlottedPage::new(9, PageType::Data, 1, 256).unwrap();
        let s0 = page.insert_record(&[0x11; 68]).unwrap();
        let s1 = page.insert_record(&[0x22; 68]).unwrap();
        let s2 = page.insert_record(&[0x33; 68]).unwrap();
        assert_eq!((s0, s1, s2), (0, 1, 2));
        assert_eq!(page.contiguous_free_space(), 0);
        assert_eq!(page.free_space().unwrap(), 0);

        // Same-size overwrite (MVCC xmax patch replay) must succeed in-place with 0 bytes free.
        page.restore_slot(s1, &[0x44; 68]).unwrap();
        assert_eq!(page.read_record_slice(s0).unwrap().unwrap(), &[0x11; 68]);
        assert_eq!(page.read_record_slice(s1).unwrap().unwrap(), &[0x44; 68]);
        assert_eq!(page.read_record_slice(s2).unwrap().unwrap(), &[0x33; 68]);
        assert_eq!(page.live_count(), 3);

        // Shrink s1 to 40 bytes, then grow s2 from 68 to 96 bytes (uses the 28 freed bytes after compaction).
        page.restore_slot(s1, &[0x55; 40]).unwrap();
        page.restore_slot(s2, &[0x66; 96]).unwrap();
        assert_eq!(page.read_record_slice(s0).unwrap().unwrap(), &[0x11; 68]);
        assert_eq!(page.read_record_slice(s1).unwrap().unwrap(), &[0x55; 40]);
        assert_eq!(page.read_record_slice(s2).unwrap().unwrap(), &[0x66; 96]);
        assert_eq!(page.live_count(), 3);
        assert_eq!(page.free_space().unwrap(), 0);

        // Genuinely exceeding total page capacity must return an informative StorageError.
        let err = page.restore_slot(s2, &[0x77; 97]).unwrap_err();
        assert_eq!(err.error_code, ErrorCode::StorageError);
        assert!(err.message.contains("page 9"));
    }
}
