use std::{
    fs::{File, OpenOptions},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU32, Ordering},
};

#[cfg(unix)]
use std::os::unix::fs::FileExt;

use crate::{
    dql_err,
    error::{DqlResult, ErrorCode},
};

use super::buffer::PageStore;

/// Persistent paged heap file using lock-free positional I/O (`pread`/`pwrite` on Unix).
/// Because positional I/O does not mutate the kernel file cursor, multiple buffer pool shards
/// can safely read and write distinct pages concurrently through a shared `&DiskPageStore`.
#[derive(Debug)]
pub struct DiskPageStore {
    file: File,
    path: PathBuf,
    page_size: usize,
    next_page_id: AtomicU32,
}

impl DiskPageStore {
    pub fn open(path: impl AsRef<Path>, page_size: usize) -> DqlResult<Self> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|err| {
                dql_err!(
                    ErrorCode::IoError,
                    "disk_page_store::open",
                    "failed to create directory {}: {}",
                    parent.display(),
                    err
                )
            })?;
        }
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&path)
            .map_err(|err| {
                dql_err!(
                    ErrorCode::IoError,
                    "disk_page_store::open",
                    "failed to open page file {}: {}",
                    path.display(),
                    err
                )
            })?;
        let file_len = file
            .metadata()
            .map_err(|err| {
                dql_err!(
                    ErrorCode::IoError,
                    "disk_page_store::open",
                    "stat failed: {}",
                    err
                )
            })?
            .len();
        let existing_pages = (file_len / page_size as u64) as u32;
        Ok(Self {
            file,
            path,
            page_size,
            next_page_id: AtomicU32::new(existing_pages + 1),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn page_size(&self) -> usize {
        self.page_size
    }

    pub fn page_count(&self) -> u32 {
        self.next_page_id.load(Ordering::Acquire).saturating_sub(1)
    }
}

impl PageStore for DiskPageStore {
    fn allocate_page_id(&self) -> u32 {
        self.next_page_id.fetch_add(1, Ordering::AcqRel)
    }

    fn load(&self, page_id: u32) -> DqlResult<Option<Vec<u8>>> {
        if page_id == 0 {
            return Ok(None);
        }
        let offset = (page_id as u64 - 1) * self.page_size as u64;
        let file_len = self
            .file
            .metadata()
            .map_err(|err| {
                dql_err!(
                    ErrorCode::IoError,
                    "disk_page_store::load",
                    "stat failed: {}",
                    err
                )
            })?
            .len();
        if offset + self.page_size as u64 > file_len {
            return Ok(None);
        }
        let mut buf = vec![0u8; self.page_size];
        #[cfg(unix)]
        {
            self.file.read_exact_at(&mut buf, offset).map_err(|err| {
                dql_err!(
                    ErrorCode::IoError,
                    "disk_page_store::load",
                    "pread page {} failed: {}",
                    page_id,
                    err
                )
            })?;
        }
        #[cfg(not(unix))]
        {
            use std::io::{Read, Seek, SeekFrom};
            let mut f = self.file.try_clone().map_err(|err| {
                dql_err!(
                    ErrorCode::IoError,
                    "disk_page_store::load",
                    "clone failed: {}",
                    err
                )
            })?;
            f.seek(SeekFrom::Start(offset)).map_err(|err| {
                dql_err!(
                    ErrorCode::IoError,
                    "disk_page_store::load",
                    "seek failed: {}",
                    err
                )
            })?;
            f.read_exact(&mut buf).map_err(|err| {
                dql_err!(
                    ErrorCode::IoError,
                    "disk_page_store::load",
                    "read failed: {}",
                    err
                )
            })?;
        }
        Ok(Some(buf))
    }

    fn save(&self, page_id: u32, bytes: &[u8]) -> DqlResult<()> {
        if page_id == 0 {
            return Err(dql_err!(
                ErrorCode::StorageError,
                "disk_page_store::save",
                "page_id 0 is reserved"
            ));
        }
        if bytes.len() != self.page_size {
            return Err(dql_err!(
                ErrorCode::StorageError,
                "disk_page_store::save",
                "expected {} bytes, got {}",
                self.page_size,
                bytes.len()
            ));
        }
        let offset = (page_id as u64 - 1) * self.page_size as u64;
        #[cfg(unix)]
        {
            self.file.write_all_at(bytes, offset).map_err(|err| {
                dql_err!(
                    ErrorCode::IoError,
                    "disk_page_store::save",
                    "pwrite page {} failed: {}",
                    page_id,
                    err
                )
            })?;
        }
        #[cfg(not(unix))]
        {
            use std::io::{Seek, SeekFrom, Write};
            let mut f = self.file.try_clone().map_err(|err| {
                dql_err!(
                    ErrorCode::IoError,
                    "disk_page_store::save",
                    "clone failed: {}",
                    err
                )
            })?;
            f.seek(SeekFrom::Start(offset)).map_err(|err| {
                dql_err!(
                    ErrorCode::IoError,
                    "disk_page_store::save",
                    "seek failed: {}",
                    err
                )
            })?;
            f.write_all(bytes).map_err(|err| {
                dql_err!(
                    ErrorCode::IoError,
                    "disk_page_store::save",
                    "write failed: {}",
                    err
                )
            })?;
        }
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

    fn sync(&self) -> DqlResult<()> {
        self.file.sync_data().map_err(|err| {
            dql_err!(
                ErrorCode::IoError,
                "disk_page_store::sync",
                "fdatasync failed: {}",
                err
            )
        })
    }

    fn all_page_ids(&self) -> Vec<u32> {
        let count = self.page_count();
        (1..=count).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::page::{PageType, SlottedPage};
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn disk_page_store_persists_and_reloads() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("dappsql_disk_{}.db", stamp));
        {
            let store = DiskPageStore::open(&path, 4096).unwrap();
            let pid = store.allocate_page_id();
            assert_eq!(pid, 1);
            let mut page = SlottedPage::new(pid, PageType::Data, 1, 4096).unwrap();
            page.insert_record(b"persistent-tuple").unwrap();
            store.save(pid, page.as_persisted_bytes()).unwrap();
            store.sync().unwrap();
        }
        {
            let store = DiskPageStore::open(&path, 4096).unwrap();
            assert_eq!(store.page_count(), 1);
            let raw = store.load(1).unwrap().unwrap();
            let loaded = SlottedPage::from_bytes(raw).unwrap();
            assert_eq!(
                loaded.read_record_slice(0).unwrap().unwrap(),
                b"persistent-tuple"
            );
        }
        let _ = std::fs::remove_file(path);
    }
}
