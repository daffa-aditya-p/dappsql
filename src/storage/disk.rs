use std::{
    fs::{File, OpenOptions},
    io,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU32, Ordering},
};

#[cfg(unix)]
use std::os::unix::fs::FileExt;
#[cfg(windows)]
use std::os::windows::fs::FileExt;

use crate::{
    dql_err,
    error::{DqlResult, ErrorCode},
};

use super::buffer::PageStore;

/// Replace `dst` with `tmp` atomically.
/// On Windows, retries briefly if antivirus/indexer holds a transient sharing lock on the freshly written temp file.
pub(crate) fn replace_file_atomic(tmp: &Path, dst: &Path) -> io::Result<()> {
    #[cfg(not(windows))]
    {
        std::fs::rename(tmp, dst)
    }
    #[cfg(windows)]
    {
        let mut last_err = None;
        for attempt in 0..6 {
            match std::fs::rename(tmp, dst) {
                Ok(()) => return Ok(()),
                Err(e) => {
                    let transient = e.kind() == io::ErrorKind::PermissionDenied
                        || matches!(e.raw_os_error(), Some(5 | 32 | 33));
                    if transient && attempt < 5 {
                        last_err = Some(e);
                        std::thread::sleep(std::time::Duration::from_millis(15 * (attempt + 1)));
                        continue;
                    }
                    return Err(e);
                }
            }
        }
        Err(last_err.unwrap_or_else(|| io::Error::other("rename failed")))
    }
}

/// Persistent paged heap file using positional I/O (`pread`/`pwrite` on Unix,
/// `seek_read`/`seek_write` with explicit Win32 OVERLAPPED offsets on Windows).
/// Because each read/write supplies its own absolute byte offset, multiple buffer pool shards
/// can safely access distinct pages concurrently through a shared `&DiskPageStore`.
#[derive(Debug)]
pub struct DiskPageStore {
    file: File,
    #[cfg(not(any(unix, windows)))]
    io_lock: std::sync::Mutex<()>,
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
            #[cfg(not(any(unix, windows)))]
            io_lock: std::sync::Mutex::new(()),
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

    #[cfg(windows)]
    fn read_exact_at_win(&self, buf: &mut [u8], offset: u64) -> io::Result<()> {
        let mut read = 0usize;
        while read < buf.len() {
            match self.file.seek_read(&mut buf[read..], offset + read as u64) {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "unexpected EOF during positional page read",
                    ));
                }
                Ok(n) => read += n,
                Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    #[cfg(windows)]
    fn write_all_at_win(&self, bytes: &[u8], offset: u64) -> io::Result<()> {
        let mut written = 0usize;
        while written < bytes.len() {
            match self
                .file
                .seek_write(&bytes[written..], offset + written as u64)
            {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::WriteZero,
                        "zero-byte write during positional page save",
                    ));
                }
                Ok(n) => written += n,
                Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
        Ok(())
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
        #[cfg(windows)]
        {
            self.read_exact_at_win(&mut buf, offset).map_err(|err| {
                dql_err!(
                    ErrorCode::IoError,
                    "disk_page_store::load",
                    "seek_read page {} failed: {}",
                    page_id,
                    err
                )
            })?;
        }
        #[cfg(not(any(unix, windows)))]
        {
            use std::io::{Read, Seek, SeekFrom};
            let _guard = self.io_lock.lock().map_err(|_| {
                dql_err!(
                    ErrorCode::Internal,
                    "disk_page_store::load",
                    "io lock poisoned"
                )
            })?;
            let mut f = &self.file;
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
        #[cfg(windows)]
        {
            self.write_all_at_win(bytes, offset).map_err(|err| {
                dql_err!(
                    ErrorCode::IoError,
                    "disk_page_store::save",
                    "seek_write page {} failed: {}",
                    page_id,
                    err
                )
            })?;
        }
        #[cfg(not(any(unix, windows)))]
        {
            use std::io::{Seek, SeekFrom, Write};
            let _guard = self.io_lock.lock().map_err(|_| {
                dql_err!(
                    ErrorCode::Internal,
                    "disk_page_store::save",
                    "io lock poisoned"
                )
            })?;
            let mut f = &self.file;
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

    fn truncate_pages(&self, new_page_count: u32) -> DqlResult<()> {
        let new_len = new_page_count as u64 * self.page_size as u64;
        self.file.set_len(new_len).map_err(|err| {
            dql_err!(
                ErrorCode::IoError,
                "disk_page_store::truncate_pages",
                "ftruncate to {} bytes failed: {}",
                new_len,
                err
            )
        })?;
        self.file.sync_data().map_err(|err| {
            dql_err!(
                ErrorCode::IoError,
                "disk_page_store::truncate_pages",
                "fdatasync after truncate failed: {}",
                err
            )
        })?;
        self.next_page_id
            .store(new_page_count + 1, Ordering::Release);
        Ok(())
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
        let path = std::env::temp_dir().join(format!(
            "dappsql_disk_test_{}_{}.db",
            std::process::id(),
            stamp
        ));

        let store = DiskPageStore::open(&path, 8192).unwrap();
        let pid = store.allocate_page_id();
        assert_eq!(pid, 1);
        let mut page = SlottedPage::new(pid, PageType::Data, 7, 8192).unwrap();
        page.insert_record(b"persistent hello").unwrap();
        page.refresh_checksum();
        store.save(pid, page.as_bytes()).unwrap();
        store.sync().unwrap();
        drop(store);

        let reopened = DiskPageStore::open(&path, 8192).unwrap();
        assert_eq!(reopened.page_count(), 1);
        let raw = reopened.load(1).unwrap().unwrap();
        let loaded = SlottedPage::from_bytes(raw).unwrap();
        assert_eq!(
            loaded.read_record_slice(0).unwrap(),
            Some(b"persistent hello".as_slice())
        );

        // Concurrent positional write & read across 32 distinct pages (stresses pread/pwrite on Unix & seek_read/seek_write on Windows)
        let store_arc = std::sync::Arc::new(reopened);
        let mut handles = Vec::new();
        for t in 0..4u32 {
            let s = std::sync::Arc::clone(&store_arc);
            handles.push(std::thread::spawn(move || {
                for i in 0..8u32 {
                    let pid = 2 + t * 8 + i;
                    let mut p = SlottedPage::new(pid, PageType::Data, 7, 8192).unwrap();
                    let payload = format!("thread-{}-page-{}", t, pid);
                    p.insert_record(payload.as_bytes()).unwrap();
                    p.refresh_checksum();
                    s.save(pid, p.as_bytes()).unwrap();
                    let got = SlottedPage::from_bytes(s.load(pid).unwrap().unwrap()).unwrap();
                    assert_eq!(got.read_record_slice(0).unwrap(), Some(payload.as_bytes()));
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }

        drop(store_arc);
        let _ = std::fs::remove_file(&path);
    }
}
