use crate::{
    dql_err,
    error::{DqlResult, ErrorCode},
};

pub const PAGE_MAGIC: u32 = 0xDABE_0001;
pub const PAGE_HEADER_SIZE: usize = 32;
const SLOT_SIZE: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PageHeader {
    pub magic: u32,
    pub page_id: u32,
    pub page_type: PageType,
    pub free_space_offset: u16,
    pub slot_count: u16,
    pub flags: u16,
    pub table_id: u32,
    pub next_page_id: u32,
    pub lsn: u32,
    pub checksum: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotEntry {
    pub offset: u16,
    pub length: u16,
}

#[derive(Debug, Clone)]
pub struct SlottedPage {
    page_size: usize,
    bytes: Vec<u8>,
}

impl SlottedPage {
    /// Purpose: allocate a zeroed page with a valid header so callers can start
    /// writing tuples without needing to understand the page byte layout.
    /// Parameters:
    /// - `page_id`: stable page identifier.
    /// - `page_type`: logical page role.
    /// - `table_id`: owning table.
    /// - `page_size`: total page bytes.
    /// Returns: initialized page.
    /// Errors: returns `StorageError` when page size is too small.
    /// Complexity: O(page_size) initialization time.
    /// Thread safety: requires external locking for mutation.
    pub fn new(
        page_id: u32,
        page_type: PageType,
        table_id: u32,
        page_size: usize,
    ) -> DqlResult<Self> {
        if page_size < PAGE_HEADER_SIZE + SLOT_SIZE {
            return Err(dql_err!(
                ErrorCode::StorageError,
                "slotted_page::new",
                "page size {} too small",
                page_size
            ));
        }
        let mut bytes = vec![0_u8; page_size];
        let header = PageHeader {
            magic: PAGE_MAGIC,
            page_id,
            page_type,
            free_space_offset: page_size as u16,
            slot_count: 0,
            flags: 0,
            table_id,
            next_page_id: 0,
            lsn: 0,
            checksum: 0,
        };
        write_header(&mut bytes, &header);
        let mut page = Self { page_size, bytes };
        page.refresh_checksum();
        Ok(page)
    }

    pub fn from_bytes(bytes: Vec<u8>) -> DqlResult<Self> {
        if bytes.len() < PAGE_HEADER_SIZE {
            return Err(dql_err!(
                ErrorCode::StorageError,
                "slotted_page::from_bytes",
                "page too small"
            ));
        }
        let page = Self {
            page_size: bytes.len(),
            bytes,
        };
        let header = page.header()?;
        if header.magic != PAGE_MAGIC {
            return Err(dql_err!(
                ErrorCode::StorageError,
                "slotted_page::from_bytes",
                "bad page magic"
            ));
        }
        page.verify_checksum()?;
        Ok(page)
    }

    pub fn header(&self) -> DqlResult<PageHeader> {
        read_header(&self.bytes)
    }

    pub fn page_size(&self) -> usize {
        self.page_size
    }

    pub fn slot_count(&self) -> usize {
        self.header().map(|h| h.slot_count as usize).unwrap_or(0)
    }

    pub fn free_space(&self) -> DqlResult<usize> {
        let header = self.header()?;
        let slot_end = PAGE_HEADER_SIZE + header.slot_count as usize * SLOT_SIZE;
        let data_start = header.free_space_offset as usize;
        Ok(data_start.saturating_sub(slot_end))
    }

    pub fn insert_record(&mut self, record: &[u8]) -> DqlResult<u16> {
        let required = record.len() + SLOT_SIZE;
        if self.free_space()? < required {
            return Err(dql_err!(
                ErrorCode::StorageError,
                "slotted_page::insert",
                "page full"
            ));
        }
        let mut header = self.header()?;
        let slot_id = header.slot_count;
        let data_end = header.free_space_offset as usize;
        let new_start = data_end - record.len();
        self.bytes[new_start..data_end].copy_from_slice(record);
        let slot_pos = PAGE_HEADER_SIZE + slot_id as usize * SLOT_SIZE;
        self.bytes[slot_pos..slot_pos + 2].copy_from_slice(&(new_start as u16).to_be_bytes());
        self.bytes[slot_pos + 2..slot_pos + 4]
            .copy_from_slice(&(record.len() as u16).to_be_bytes());
        header.slot_count += 1;
        header.free_space_offset = new_start as u16;
        write_header(&mut self.bytes, &header);
        self.refresh_checksum();
        Ok(slot_id)
    }

    pub fn get_slot(&self, slot_id: u16) -> DqlResult<Option<SlotEntry>> {
        let header = self.header()?;
        if slot_id >= header.slot_count {
            return Ok(None);
        }
        let pos = PAGE_HEADER_SIZE + slot_id as usize * SLOT_SIZE;
        let offset = u16::from_be_bytes([self.bytes[pos], self.bytes[pos + 1]]);
        let length = u16::from_be_bytes([self.bytes[pos + 2], self.bytes[pos + 3]]);
        if length == 0 {
            Ok(None)
        } else {
            Ok(Some(SlotEntry { offset, length }))
        }
    }

    pub fn read_record(&self, slot_id: u16) -> DqlResult<Option<Vec<u8>>> {
        let Some(slot) = self.get_slot(slot_id)? else {
            return Ok(None);
        };
        let start = slot.offset as usize;
        let end = start + slot.length as usize;
        Ok(Some(self.bytes[start..end].to_vec()))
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
                "overwrite requires fixed-size update"
            ));
        }
        let start = slot.offset as usize;
        let end = start + slot.length as usize;
        self.bytes[start..end].copy_from_slice(bytes);
        self.refresh_checksum();
        Ok(())
    }

    pub fn delete_record(&mut self, slot_id: u16) -> DqlResult<()> {
        let header = self.header()?;
        if slot_id >= header.slot_count {
            return Err(dql_err!(
                ErrorCode::NotFound,
                "slotted_page::delete",
                "slot {} not found",
                slot_id
            ));
        }
        let pos = PAGE_HEADER_SIZE + slot_id as usize * SLOT_SIZE;
        self.bytes[pos + 2..pos + 4].copy_from_slice(&0_u16.to_be_bytes());
        self.refresh_checksum();
        Ok(())
    }

    pub fn set_lsn(&mut self, lsn: u32) -> DqlResult<()> {
        let mut header = self.header()?;
        header.lsn = lsn;
        write_header(&mut self.bytes, &header);
        self.refresh_checksum();
        Ok(())
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    fn refresh_checksum(&mut self) {
        self.bytes[28..32].copy_from_slice(&0_u32.to_be_bytes());
        let checksum = crc32(&self.bytes);
        self.bytes[28..32].copy_from_slice(&checksum.to_be_bytes());
    }

    fn verify_checksum(&self) -> DqlResult<()> {
        let stored = u32::from_be_bytes(self.bytes[28..32].try_into().unwrap());
        let mut copy = self.bytes.clone();
        copy[28..32].copy_from_slice(&0_u32.to_be_bytes());
        let actual = crc32(&copy);
        if stored != actual {
            return Err(dql_err!(
                ErrorCode::StorageError,
                "slotted_page::verify",
                "page checksum mismatch"
            ));
        }
        Ok(())
    }
}

fn write_header(target: &mut [u8], header: &PageHeader) {
    target[0..4].copy_from_slice(&header.magic.to_be_bytes());
    target[4..8].copy_from_slice(&header.page_id.to_be_bytes());
    target[8..10].copy_from_slice(&(header.page_type as u16).to_be_bytes());
    target[10..12].copy_from_slice(&header.free_space_offset.to_be_bytes());
    target[12..14].copy_from_slice(&header.slot_count.to_be_bytes());
    target[14..16].copy_from_slice(&header.flags.to_be_bytes());
    target[16..20].copy_from_slice(&header.table_id.to_be_bytes());
    target[20..24].copy_from_slice(&header.next_page_id.to_be_bytes());
    target[24..28].copy_from_slice(&header.lsn.to_be_bytes());
    target[28..32].copy_from_slice(&header.checksum.to_be_bytes());
}

fn read_header(bytes: &[u8]) -> DqlResult<PageHeader> {
    Ok(PageHeader {
        magic: u32::from_be_bytes(bytes[0..4].try_into().unwrap()),
        page_id: u32::from_be_bytes(bytes[4..8].try_into().unwrap()),
        page_type: PageType::from_u16(u16::from_be_bytes(bytes[8..10].try_into().unwrap()))?,
        free_space_offset: u16::from_be_bytes(bytes[10..12].try_into().unwrap()),
        slot_count: u16::from_be_bytes(bytes[12..14].try_into().unwrap()),
        flags: u16::from_be_bytes(bytes[14..16].try_into().unwrap()),
        table_id: u32::from_be_bytes(bytes[16..20].try_into().unwrap()),
        next_page_id: u32::from_be_bytes(bytes[20..24].try_into().unwrap()),
        lsn: u32::from_be_bytes(bytes[24..28].try_into().unwrap()),
        checksum: u32::from_be_bytes(bytes[28..32].try_into().unwrap()),
    })
}

pub fn crc32(bytes: &[u8]) -> u32 {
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

    #[test]
    fn slotted_page_round_trip() {
        let mut page = SlottedPage::new(7, PageType::Data, 11, 256).unwrap();
        let slot = page.insert_record(b"hello").unwrap();
        assert_eq!(slot, 0);
        assert!(page.free_space().unwrap() < 256 - PAGE_HEADER_SIZE);
        assert_eq!(page.read_record(slot).unwrap().unwrap(), b"hello".to_vec());
        let loaded = SlottedPage::from_bytes(page.as_bytes().to_vec()).unwrap();
        assert_eq!(
            loaded.read_record(slot).unwrap().unwrap(),
            b"hello".to_vec()
        );
    }
}
