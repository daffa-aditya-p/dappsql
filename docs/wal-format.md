# DappsQL v2 WAL Format & ARIES Crash Recovery

This document describes the Write-Ahead Log codec and 3-phase ARIES recovery implemented in `src/wal.rs`.

## Binary WAL Record Layout (Little-Endian)

| Offset | Size | Field | Type |
|---|---:|---|---|
| 0 | 8 | `lsn` | `u64` LE |
| 8 | 8 | `prev_lsn` | `u64` LE |
| 16 | 8 | `txn_id` | `u64` LE |
| 24 | 1 | `record_type` | `u8` |
| 25 | 4 | `table_id` | `u32` LE |
| 29 | 4 | `page_id` | `u32` LE |
| 33 | 2 | `slot_id` | `u16` LE |
| 35 | 4 | `redo_data_len` | `u32` LE |
| 39 | 4 | `undo_data_len` | `u32` LE |
| 43 | variable | `redo_data` | raw bytes |
| 43 + redo | variable | `undo_data` | raw bytes |
| tail | 4 | `checksum` | Hardware CRC32C over all prior bytes |

## Record Types

| Value | Name | Purpose |
|---:|---|---|
| 1 | `Begin` | Marks transaction start |
| 2 | `Insert` | Logs full tuple redo image (`undo_data` empty = delete slot on undo) |
| 3 | `Update` | Logs redo/undo tuple images |
| 4 | `Delete` | Logs MVCC `xmax`/`cmax` patched image (`redo_data`) and before-image (`undo_data`) |
| 5 | `Commit` | Durability barrier (triggers group-commit `fdatasync`) |
| 6 | `Rollback` | Marks transaction aborted |
| 7 | `Checkpoint` | Persists serialized Active Transaction Table (ATT) & Dirty Page Table (DPT) |
| 8 | `Clr` | Compensation Log Record emitted during rollback / ARIES Undo |
| 9 | `PageInit` | Logs newly allocated heap page creation |
| 10 | `PageVacuum` | Logs physical slot removal & compaction by `VACUUM` (`redo_data` = little-endian `u16` slot IDs) |

## Group-Commit Durability Model

- Non-commit DML records use `WalManager::append()` (asynchronous buffered queueing without per-row fsync stalls).
- `COMMIT` and `CHECKPOINT` call `WalManager::append_and_flush()`, coalescing all queued records into a single write buffer followed by one `fdatasync()` (`sync_data()`) per batch.
- `flushed_lsn` is updated atomically after each durable batch, and `ShardedBufferPool` enforces a WAL-before-data barrier before evicting or flushing any dirty page whose `page.lsn() > flushed_lsn`.

## Torn-Write Safe 3-Phase ARIES Recovery & Persistent B+Trees

On `Database::open()`, `WalManager::recover_into_sharded_pool()` executes full ARIES recovery directly into `ShardedBufferPool`:

1. **Torn-Tail Repair**: Scans records sequentially verifying CRC32C checksums; if a crash left partial/corrupt tail bytes, safely truncates to the last valid LSN boundary.
2. **Phase 1 — Analysis**: Seeds ATT and DPT from the last valid `Checkpoint` record (if any) and scans forward to reconstruct uncommitted loser transactions (tracking each transaction's latest `last_lsn`), committed/aborted sets, and dirty page `rec_lsn`s.
3. **Phase 2 — Redo ("Repeating History")**: Scans forward from `min(rec_lsn)` in DPT; for every record affecting a page whose `page.lsn() < record.lsn`, replays `redo_data` onto the page and advances `page.lsn`.
4. **Phase 3 — Undo**: Walks each loser transaction backward along its `prev_lsn` chain, restores `undo_data`, writes a `Clr` record, and finishes with a durable `Rollback` record.
5. **LSN-Watermarked B+Tree Fast Reload (`src/index/persist.rs`)**: `CHECKPOINT` persists all B+Tree indexes atomically to `<data_dir>/indexes/<name>.idx` tagged with the checkpoint `wal_lsn` and a hardware CRC32C checksum. On clean restart (`redo == 0 && undo == 0` and `saved_lsn >= recovery.max_lsn`), indexes reload sequentially from disk via O(N) `bulk_load`; after any uncheckpointed crash, stale `.idx` files are ignored and indexes are rebuilt cleanly from recovered heap pages.
