# DappsQL Binary Page Format

This document describes the binary page contract implemented by the current kernel baseline in `src/storage/page.rs` and `src/storage/record.rs`.

## Page Header

Each page starts with a fixed 32-byte header.

| Offset | Size | Field | Type | Meaning |
|---|---:|---|---|---|
| 0 | 4 | `magic` | `u32` big-endian | Always `0xDABE0001` |
| 4 | 4 | `page_id` | `u32` big-endian | Stable page identifier |
| 8 | 2 | `page_type` | `u16` big-endian | `DATA=1`, `INDEX=2`, `OVERFLOW=3`, `FREE=4`, `META=5`, `WAL=6` |
| 10 | 2 | `free_space_offset` | `u16` big-endian | Start offset of the packed record region |
| 12 | 2 | `slot_count` | `u16` big-endian | Number of slot directory entries |
| 14 | 2 | `flags` | `u16` big-endian | Reserved for dirty/pinned/checksum state |
| 16 | 4 | `table_id` | `u32` big-endian | Owning table |
| 20 | 4 | `next_page_id` | `u32` big-endian | Overflow/chain link |
| 24 | 4 | `lsn` | `u32` big-endian | Last WAL LSN applied to the page |
| 28 | 4 | `checksum` | `u32` big-endian | CRC32 over the full page with checksum field zeroed |

## Slotted Layout

The current implementation uses a standard slotted-page layout:

- Header occupies bytes `0..32`.
- Slot directory grows upward from byte `32`.
- Each slot is 4 bytes:
  - `offset: u16` big-endian
  - `length: u16` big-endian
- Record payloads grow downward from the end of the page.
- Free space is the gap between the slot directory tail and `free_space_offset`.

This differs slightly from the prose spec that said the slot array grows “downward”; the code uses the conventional upward-growing directory because it makes compaction and slot addressing simpler while preserving the same logical invariants.

## Slot Semantics

- A live slot stores the byte offset and byte length of one record payload.
- A deleted slot is tombstoned by setting `length = 0`.
- `overwrite_record` only permits fixed-length updates; it is intended for in-place MVCC header updates such as setting `xmax`.

## Record Format

Record payload format is implemented in `src/storage/record.rs`.

### MVCC Header

Every record begins with 16 bytes:

| Offset | Size | Field | Type |
|---|---:|---|---|
| 0 | 8 | `xmin` | `u64` big-endian |
| 8 | 8 | `xmax` | `u64` big-endian |

`xmax = 0` means the version is still live.

### NULL Bitmap

Immediately after the MVCC header comes `ceil(column_count / 8)` bytes.

- Bit set to `1` means the column value is `NULL`.
- `NULL` columns consume no payload bytes.

### Column Payload Encoding

| Type | Encoding |
|---|---|
| `INT8` | 1 byte signed |
| `INT16` | 2 bytes big-endian |
| `INT32` | 4 bytes big-endian |
| `INT64` | 8 bytes big-endian |
| `FLOAT32` | 4 bytes IEEE754 bits, big-endian |
| `FLOAT64` | 8 bytes IEEE754 bits, big-endian |
| `BOOL` | 1 byte (`0x00` or `0x01`) |
| `TEXT` | `u32` byte length + UTF-8 bytes |
| `BYTES` | `u32` byte length + raw bytes |
| `DATE` | 4 bytes signed big-endian |
| `TIMESTAMP` | 8 bytes signed big-endian |
| `UUID` | 16 raw bytes |
| `VECTOR(n)` | `u32` dimension count + `n * f32` bytes |

## Checksum Rules

- Page checksum is recalculated after insert, delete, overwrite, or header mutation.
- Validation happens on `SlottedPage::from_bytes` before the page is accepted into memory.

## Current Scope

The current baseline implements:

- page construction
- slot insertion/read/delete
- fixed-length in-place overwrite
- page checksum validation
- schema-aware record encode/decode with MVCC header

It does not yet implement page compaction or on-disk heap file management.
