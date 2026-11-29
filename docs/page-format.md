# DappsQL v0.3.0 Binary Page, Tuple & Index Format

This document describes the binary page, MVCC tuple, and persistent B+Tree index contracts implemented in `src/storage/page.rs`, `src/storage/record.rs`, and `src/index/persist.rs`.

## Page Header (40 Bytes, Little-Endian)

| Offset | Size | Field | Type | Meaning |
|---|---:|---|---|---|
| 0 | 4 | `magic` | `u32` LE | Always `0xDABE0002` |
| 4 | 4 | `page_id` | `u32` LE | Stable 1-indexed page identifier (`0` = null link) |
| 8 | 2 | `page_type` | `u16` LE | `DATA=1`, `INDEX=2`, `OVERFLOW=3`, `FREE=4`, `META=5`, `WAL=6` |
| 10 | 2 | `free_space_offset` | `u16` LE | Start offset of the packed record payload region |
| 12 | 2 | `slot_count` | `u16` LE | Total entries in slot directory |
| 14 | 2 | `live_count` | `u16` LE | Number of non-tombstoned live slots |
| 16 | 2 | `flags` | `u16` LE | Bitflags (`0x0001` = ALL_VISIBLE, `0x0002` = HAS_DEAD_SLOTS) |
| 18 | 2 | `reserved` | `u16` LE | Alignment padding (0) |
| 20 | 4 | `table_id` | `u32` LE | Owning table identifier |
| 24 | 4 | `next_page_id` | `u32` LE | Overflow/chain link (`0` = none) |
| 28 | 8 | `lsn` | `u64` LE | Full 64-bit WAL LSN last applied to the page (ARIES Redo watermark) |
| 36 | 4 | `checksum` | `u32` LE | Hardware-accelerated CRC32C (Castagnoli) over full page with checksum field zeroed |

## Slotted Layout, Sharded Buffer Pool & Compaction

- Header occupies bytes `0..40`.
- Slot directory grows upward from byte `40` (`4` bytes per slot: `offset: u16 LE`, `length: u16 LE`).
- Record payloads grow downward from `page_size`.
- Deleted slots are tombstoned with `length = 0` and reused on subsequent inserts.
- When contiguous space is exhausted but fragmented dead space is sufficient, `SlottedPage::compact()` defragments live payloads in-place while **preserving every live slot's `slot_id`** (matching PostgreSQL's `PageRepairFragmentation`), keeping all secondary B+Tree `(page_id, slot_id)` pointers valid.
- Checksums are computed via streaming SSE4.2 hardware `_mm_crc32_u64` (with slicing-by-8 fallback) with zero heap allocation on verification.
- `ShardedBufferPool` (`src/storage/sharded_buffer.rs`) partitions frames across 32 independent `RwLock` shards with lock-free `AtomicU64` LRU-2 timestamps on cache hits, backed by lock-free positional `pread`/`pwrite` in `DiskPageStore`.

## MVCC Record Format (`src/storage/record.rs`)

### 24-Byte MVCC Tuple Header

| Offset | Size | Field | Type | Meaning |
|---|---:|---|---|---|
| 0 | 8 | `xmin` | `u64` LE | Creating transaction ID (`0` = frozen/bootstrap) |
| 8 | 8 | `xmax` | `u64` LE | Deleting/updating transaction ID (`0` = live) |
| 16 | 4 | `cmin` | `u32` LE | Creating command ID within `xmin` |
| 20 | 4 | `cmax` | `u32` LE | Deleting command ID within `xmax` |

`RecordSchema::decode_header()` reads these 24 bytes in O(1) so invisible tuples are skipped without decoding any column payload.

### NULL Bitmap & Direct Projected Columnar Decoding

Immediately after the 24-byte MVCC header follows `ceil(column_count / 8)` NULL bitmap bytes (`1` = `NULL`, consuming 0 payload bytes), followed by little-endian typed column payloads (`INT8`, `INT16`, `INT32`, `INT64`, `FLOAT32`, `FLOAT64`, `BOOL`, `TEXT`, `BYTES`, `DATE`, `TIMESTAMP`, `UUID`, `VECTOR(n)`).

`RecordSchema::decode_projected_cols()` decodes only pruned projection ordinals directly into `ColumnVector` buffers with zero intermediate `Vec<ScalarValue>` allocations, skipping unused columns in O(1) and terminating early once the highest requested column ordinal is decoded.

## Persistent B+Tree Index File Format (`src/index/persist.rs`)

Checkpointed indexes are saved atomically (`tmp` -> `fdatasync` -> `rename`) to `<data_dir>/indexes/<index_name>.idx`:

- `magic`: `u32` LE (`0xDA1D0003`)
- `wal_lsn`: `u64` LE (checkpoint LSN watermark — rejected if `< recovery.max_lsn`)
- `order`: `u32` LE (B+Tree branching factor)
- `entry_count`: `u64` LE
- `entries`: sorted `(CompositeKey, page_id: u32, slot_id: u16)` sequence reloaded in O(N) via bottom-up `bulk_load`
- `checksum`: trailing `u32` LE hardware CRC32C over the entire preceding payload
