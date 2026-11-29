use std::{fs::OpenOptions, io::Write, ops::Bound, path::Path};

use crate::{
    checksum::crc32c,
    dql_err,
    error::{DqlResult, ErrorCode},
    mvcc::TupleId,
    types::{CompositeKey, SqlKey},
};

use super::bptree::BPlusTree;

const INDEX_FILE_MAGIC: u32 = 0xDA1D_0003;

/// Persist a B+Tree index atomically to disk with WAL LSN watermark and hardware CRC32C checksum.
/// On clean restart (no uncheckpointed WAL replay), `load_btree_index` restores the entire index
/// via O(N) bottom-up `bulk_load` directly from sequential bytes without scanning heap pages!
pub fn save_btree_index(
    path: impl AsRef<Path>,
    wal_lsn: u64,
    order: usize,
    tree: &BPlusTree<CompositeKey, TupleId>,
) -> DqlResult<()> {
    let path = path.as_ref();
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| {
            dql_err!(
                ErrorCode::IoError,
                "index_persist::save",
                "mkdir failed: {}",
                e
            )
        })?;
    }

    let mut buf = Vec::with_capacity(64 + tree.len() * 24);
    buf.extend_from_slice(&INDEX_FILE_MAGIC.to_le_bytes());
    buf.extend_from_slice(&wal_lsn.to_le_bytes());
    buf.extend_from_slice(&(order as u32).to_le_bytes());
    buf.extend_from_slice(&(tree.len() as u64).to_le_bytes());

    for (key, tid) in tree.range_iter(Bound::Unbounded, Bound::Unbounded) {
        encode_composite_key(key, &mut buf);
        buf.extend_from_slice(&tid.page_id.to_le_bytes());
        buf.extend_from_slice(&tid.slot_id.to_le_bytes());
    }

    let checksum = crc32c(&buf);
    buf.extend_from_slice(&checksum.to_le_bytes());

    let tmp = path.with_extension("idx.tmp");
    {
        let mut f = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&tmp)
            .map_err(|e| {
                dql_err!(
                    ErrorCode::IoError,
                    "index_persist::save",
                    "open tmp failed: {}",
                    e
                )
            })?;
        f.write_all(&buf).map_err(|e| {
            dql_err!(
                ErrorCode::IoError,
                "index_persist::save",
                "write failed: {}",
                e
            )
        })?;
        f.sync_data().map_err(|e| {
            dql_err!(
                ErrorCode::IoError,
                "index_persist::save",
                "fdatasync failed: {}",
                e
            )
        })?;
    }
    crate::storage::disk::replace_file_atomic(&tmp, path).map_err(|e| {
        dql_err!(
            ErrorCode::IoError,
            "index_persist::save",
            "rename failed: {}",
            e
        )
    })?;
    Ok(())
}

/// Load a persisted B+Tree index if the file exists, passes CRC32C verification, and matches
/// `min_valid_lsn` (i.e. `saved_lsn >= min_valid_lsn`). Returns `Ok(None)` if stale/missing so
/// the caller can seamlessly rebuild from heap pages.
pub fn load_btree_index(
    path: impl AsRef<Path>,
    min_valid_lsn: u64,
    fallback_order: usize,
) -> DqlResult<Option<(u64, BPlusTree<CompositeKey, TupleId>)>> {
    let path = path.as_ref();
    if !path.exists() {
        return Ok(None);
    }
    let bytes = std::fs::read(path).map_err(|e| {
        dql_err!(
            ErrorCode::IoError,
            "index_persist::load",
            "read failed: {}",
            e
        )
    })?;
    if bytes.len() < 28 {
        return Ok(None);
    }
    let body = &bytes[..bytes.len() - 4];
    let stored_crc = u32::from_le_bytes(bytes[bytes.len() - 4..].try_into().unwrap());
    if stored_crc != crc32c(body) {
        return Ok(None);
    }
    let magic = u32::from_le_bytes(body[0..4].try_into().unwrap());
    if magic != INDEX_FILE_MAGIC {
        return Ok(None);
    }
    let saved_lsn = u64::from_le_bytes(body[4..12].try_into().unwrap());
    if saved_lsn < min_valid_lsn {
        return Ok(None);
    }
    let order = (u32::from_le_bytes(body[12..16].try_into().unwrap()) as usize)
        .max(fallback_order)
        .max(4);
    let count = u64::from_le_bytes(body[16..24].try_into().unwrap()) as usize;

    let mut cursor = 24usize;
    let mut pairs = Vec::with_capacity(count);
    for _ in 0..count {
        let Some(key) = decode_composite_key(body, &mut cursor) else {
            return Ok(None);
        };
        if cursor + 6 > body.len() {
            return Ok(None);
        }
        let page_id = u32::from_le_bytes(body[cursor..cursor + 4].try_into().unwrap());
        let slot_id = u16::from_le_bytes(body[cursor + 4..cursor + 6].try_into().unwrap());
        cursor += 6;
        pairs.push((key, TupleId { page_id, slot_id }));
    }

    let mut tree = BPlusTree::new(order)?;
    tree.bulk_load(&pairs);
    Ok(Some((saved_lsn, tree)))
}

fn encode_composite_key(key: &CompositeKey, out: &mut Vec<u8>) {
    out.extend_from_slice(&(key.0.len() as u16).to_le_bytes());
    for part in &key.0 {
        match part {
            SqlKey::Null => out.push(0),
            SqlKey::Bool(b) => {
                out.push(1);
                out.push(u8::from(*b));
            }
            SqlKey::Int(v) => {
                out.push(2);
                out.extend_from_slice(&v.to_le_bytes());
            }
            SqlKey::Float(bits) => {
                out.push(3);
                out.extend_from_slice(&bits.to_le_bytes());
            }
            SqlKey::Text(s) => {
                out.push(4);
                out.extend_from_slice(&(s.len() as u32).to_le_bytes());
                out.extend_from_slice(s.as_bytes());
            }
            SqlKey::Bytes(b) => {
                out.push(5);
                out.extend_from_slice(&(b.len() as u32).to_le_bytes());
                out.extend_from_slice(b);
            }
            SqlKey::Date(d) => {
                out.push(6);
                out.extend_from_slice(&d.to_le_bytes());
            }
            SqlKey::Timestamp(t) => {
                out.push(7);
                out.extend_from_slice(&t.to_le_bytes());
            }
            SqlKey::Uuid(u) => {
                out.push(8);
                out.extend_from_slice(u);
            }
            SqlKey::Vector(v) => {
                out.push(9);
                out.extend_from_slice(&(v.len() as u32).to_le_bytes());
                for bits in v {
                    out.extend_from_slice(&bits.to_le_bytes());
                }
            }
            SqlKey::Decimal(m, s) => {
                out.push(10);
                out.extend_from_slice(&m.to_le_bytes());
                out.push(*s);
            }
        }
    }
}

fn decode_composite_key(bytes: &[u8], cursor: &mut usize) -> Option<CompositeKey> {
    if *cursor + 2 > bytes.len() {
        return None;
    }
    let len = u16::from_le_bytes([bytes[*cursor], bytes[*cursor + 1]]) as usize;
    *cursor += 2;
    let mut parts = Vec::with_capacity(len);
    for _ in 0..len {
        if *cursor >= bytes.len() {
            return None;
        }
        let tag = bytes[*cursor];
        *cursor += 1;
        let part = match tag {
            0 => SqlKey::Null,
            1 => {
                if *cursor >= bytes.len() {
                    return None;
                }
                let b = bytes[*cursor] != 0;
                *cursor += 1;
                SqlKey::Bool(b)
            }
            2 => {
                if *cursor + 8 > bytes.len() {
                    return None;
                }
                let v = i64::from_le_bytes(bytes[*cursor..*cursor + 8].try_into().ok()?);
                *cursor += 8;
                SqlKey::Int(v)
            }
            3 => {
                if *cursor + 8 > bytes.len() {
                    return None;
                }
                let v = u64::from_le_bytes(bytes[*cursor..*cursor + 8].try_into().ok()?);
                *cursor += 8;
                SqlKey::Float(v)
            }
            4 => {
                if *cursor + 4 > bytes.len() {
                    return None;
                }
                let n = u32::from_le_bytes(bytes[*cursor..*cursor + 4].try_into().ok()?) as usize;
                *cursor += 4;
                if *cursor + n > bytes.len() {
                    return None;
                }
                let s = std::str::from_utf8(&bytes[*cursor..*cursor + n])
                    .ok()?
                    .to_string();
                *cursor += n;
                SqlKey::Text(s)
            }
            5 => {
                if *cursor + 4 > bytes.len() {
                    return None;
                }
                let n = u32::from_le_bytes(bytes[*cursor..*cursor + 4].try_into().ok()?) as usize;
                *cursor += 4;
                if *cursor + n > bytes.len() {
                    return None;
                }
                let b = bytes[*cursor..*cursor + n].to_vec();
                *cursor += n;
                SqlKey::Bytes(b)
            }
            6 => {
                if *cursor + 4 > bytes.len() {
                    return None;
                }
                let d = i32::from_le_bytes(bytes[*cursor..*cursor + 4].try_into().ok()?);
                *cursor += 4;
                SqlKey::Date(d)
            }
            7 => {
                if *cursor + 8 > bytes.len() {
                    return None;
                }
                let t = i64::from_le_bytes(bytes[*cursor..*cursor + 8].try_into().ok()?);
                *cursor += 8;
                SqlKey::Timestamp(t)
            }
            8 => {
                if *cursor + 16 > bytes.len() {
                    return None;
                }
                let u: [u8; 16] = bytes[*cursor..*cursor + 16].try_into().ok()?;
                *cursor += 16;
                SqlKey::Uuid(u)
            }
            9 => {
                if *cursor + 4 > bytes.len() {
                    return None;
                }
                let n = u32::from_le_bytes(bytes[*cursor..*cursor + 4].try_into().ok()?) as usize;
                *cursor += 4;
                if *cursor + n * 4 > bytes.len() {
                    return None;
                }
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(u32::from_le_bytes(
                        bytes[*cursor..*cursor + 4].try_into().ok()?,
                    ));
                    *cursor += 4;
                }
                SqlKey::Vector(v)
            }
            10 => {
                if *cursor + 17 > bytes.len() {
                    return None;
                }
                let m = i128::from_le_bytes(bytes[*cursor..*cursor + 16].try_into().ok()?);
                let s = bytes[*cursor + 16];
                *cursor += 17;
                SqlKey::Decimal(m, s)
            }
            _ => return None,
        };
        parts.push(part);
    }
    Some(CompositeKey(parts))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn persists_and_reloads_btree_index_with_crc32c() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("dappsql_idx_{}.idx", stamp));
        let mut tree = BPlusTree::new(32).unwrap();
        let pairs: Vec<(CompositeKey, TupleId)> = (0..500i64)
            .map(|i| {
                (
                    CompositeKey::single(SqlKey::Int(i)),
                    TupleId {
                        page_id: (i / 100) as u32 + 1,
                        slot_id: (i % 100) as u16,
                    },
                )
            })
            .collect();
        tree.bulk_load(&pairs);
        save_btree_index(&path, 42, 32, &tree).unwrap();

        // Reload succeeds when min_valid_lsn <= 42
        let (lsn, loaded) = load_btree_index(&path, 42, 32).unwrap().unwrap();
        assert_eq!(lsn, 42);
        assert_eq!(loaded.len(), 500);
        assert_eq!(
            loaded.lookup(&CompositeKey::single(SqlKey::Int(250))),
            Some(vec![TupleId {
                page_id: 3,
                slot_id: 50
            }])
        );

        // Stale watermark safely returns None so caller rebuilds from recovered heap!
        assert!(load_btree_index(&path, 43, 32).unwrap().is_none());
        let _ = std::fs::remove_file(path);
    }
}
