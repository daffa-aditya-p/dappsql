# DappsQL WAL Record Format

This document describes the WAL codec implemented in `src/wal.rs`.

## Record Layout

Each WAL record is length-delimited implicitly by its internal payload sizes.

| Offset | Size | Field | Type |
|---|---:|---|---|
| 0 | 8 | `lsn` | `u64` big-endian |
| 8 | 8 | `prev_lsn` | `u64` big-endian |
| 16 | 8 | `txn_id` | `u64` big-endian |
| 24 | 1 | `record_type` | `u8` |
| 25 | 4 | `table_id` | `u32` big-endian |
| 29 | 4 | `page_id` | `u32` big-endian |
| 33 | 2 | `slot_id` | `u16` big-endian |
| 35 | 4 | `redo_data_len` | `u32` big-endian |
| 39 | 4 | `undo_data_len` | `u32` big-endian |
| 43 | variable | `redo_data` | raw bytes |
| 43 + redo | variable | `undo_data` | raw bytes |
| tail | 4 | `checksum` | CRC32 over all prior record bytes |

## Record Types

| Value | Name |
|---:|---|
| 1 | `BEGIN` |
| 2 | `INSERT` |
| 3 | `UPDATE` |
| 4 | `DELETE` |
| 5 | `COMMIT` |
| 6 | `ROLLBACK` |
| 7 | `CHECKPOINT` |
| 8 | `CLR` |

## Durability Model Implemented

The current baseline provides a group-commit oriented writer thread:

- callers enqueue records via `WalManager::append_and_flush`
- writer thread drains queued records as a batch
- writer performs append writes for the batch
- writer calls `sync_all()` once for the batch
- each waiting caller is acknowledged only after that fsync succeeds

That gives a real durability barrier without forcing every caller to own file I/O.

## Recovery State Reconstruction

`WalManager::recover()` performs a simplified analysis pass that reconstructs:

- active transaction table
- committed transaction set
- dirty page table (`page_id -> first_lsn_seen`)

This is the first phase required for ARIES-style recovery. Full redo/undo application is not yet implemented in this baseline.

## Integrity Rules

- decode rejects truncated records
- decode rejects checksum mismatches
- opening an empty WAL creates the file lazily and then reads from offset 0

## Current Scope

Implemented today:

- binary WAL codec
- checksum validation
- append + flush through dedicated writer thread
- batch fsync group commit
- analysis-phase recovery summary

Not yet implemented:

- redo page replay
- CLR generation during rollback
- checkpoint serialization of dirty-page and transaction tables
