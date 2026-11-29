# DappsQL Production-Scale Benchmarks (vs PostgreSQL 16.15 & MySQL 8.0.46)

This directory contains a fully reproducible, apples-to-apples benchmark suite comparing **DappsQL v0.3.0** (both Embedded Rust and TCP PostgreSQL Wire Protocol v3 via `psycopg2`) against **PostgreSQL 16.15** and **MySQL 8.0.46** on the exact same machine, schema, dataset, and SQL queries.

## Dataset & Fair Parity Configuration

- **Hardware**: 2× vCPU Intel Xeon @ 2.30 GHz (`sse4_2`, `avx2`, `bmi2`, `popcnt`), 7.8 GiB RAM, Ubuntu 24.04 Linux.
- **Scale**: **400,000 rows** total across 2 relational tables + 3 B+Tree indexes:
  - `users` (**100,000 rows**, Primary Key B+Tree on `id`)
  - `orders` (**300,000 rows**, Primary Key B+Tree on `id` + Secondary B+Tree `idx_orders_user` on `user_id`)
- **Identical Durability & Memory Limits**:
  - **DappsQL 0.3.0**: Persistent disk pages (`pages.db`), ARIES WAL (`wal_sync_on_commit = true`, `fdatasync` per `COMMIT`), `128 MiB` `ShardedBufferPool` (32 shards), `work_mem = 64 MiB`, `parallel_workers = 2`.
  - **PostgreSQL 16.15**: `shared_buffers = 128MB`, `work_mem = 64MB`, `max_parallel_workers = 2`, `synchronous_commit = on`, `fsync = on`.
  - **MySQL 8.0.46 (InnoDB)**: `innodb_buffer_pool_size = 128M`, `sort_buffer_size = 16M`, `innodb_flush_log_at_trx_commit = 1`.
- **Correctness Verification**: The harness asserts identical query outputs across all 4 engines (`scan_count = 180,000`, `join_top_cnt = 12,000`, window rows = `20`).

## Measured Results (`latest_results.json`)

| Workload Metric (400,000 Rows, Disk + ACID WAL) | DappsQL 0.3 (Embed) | **DappsQL 0.3 (TCP)** | PostgreSQL 16.15 (TCP) | MySQL 8.0.46 (TCP) | TCP vs PG16 | TCP vs MySQL8 |
|---|---:|---:|---:|---:|---:|---:|
| **Bulk Load (400k rows, 3 B+Trees)** ↑ | **91,568 rows/s** | **77,586 rows/s** | 72,917 rows/s | 47,667 rows/s | **1.06× faster** | **1.63× faster** |
| **OLTP PK Point Lookup 1T (QPS)** ↑ | **58,593 QPS** | **7,966 QPS** | 6,386 QPS | 3,637 QPS | **1.25× faster** | **2.19× faster** |
| **OLTP PK Lookup 1T p50 Latency** ↓ | **13.7 µs** | **104.1 µs** | 141.9 µs | 254.0 µs | **1.36× lower** | **2.44× lower** |
| **OLTP PK Lookup 4T Concurrent (QPS)** ↑ | **106,511 QPS** | **15,494 QPS** | 12,307 QPS | 6,483 QPS | **1.26× faster** | **2.39× faster** |
| **OLTP Secondary Index Lookup (QPS)** ↑ | **58,258 QPS** | **7,841 QPS** | 5,778 QPS | 2,991 QPS | **1.36× faster** | **2.62× faster** |
| **OLTP Durable ACID Update fsync (TPS)** ↑ | 166 TPS | 152 TPS | **352 TPS** | 58 TPS | 0.43× (PG wins) | **2.62× faster** |
| **OLAP Scan+Filter+Agg 300k** ↓ | **14.87 ms** | **18.68 ms** | 30.54 ms | 86.97 ms | **1.63× faster** | **4.66× faster** |
| **OLAP Join 100k×300k + GroupBy + TopN** ↓ | **40.20 ms** | **44.64 ms** | 96.05 ms | 483.11 ms | **2.15× faster** | **10.82× faster** |
| **OLAP Window `ROW_NUMBER() OVER`** ↓ | **20.71 ms** | **21.22 ms** | 21.18 ms | 46.28 ms | **parity (1.00×)** | **2.18× faster** |
| **Clean Checkpoint & Cold Restart (400k)** ↓ | **613.80 ms** | — | — | — | — | — |

### Transparent Engineering Analysis

- **Why DappsQL wins on OLTP Reads & OLAP Analytics**:
  - **Sharded Buffer Pool (`ShardedBufferPool`)**: 32 independent `RwLock` shards + atomic `AtomicU64` LRU-2 timestamps let concurrent threads read hot pages with zero write-lock contention.
  - **Top-Down Projection Pruning + Direct Columnar Decode**: Unneeded columns (especially wide `VARCHAR`/`TEXT` payloads) are skipped before decoding, and `COUNT`/`SUM`/`AVG`/`MIN`/`MAX` run in tight contiguous-slice vectorized loops.
  - **Morsel-Driven Parallel Scans**: Large sequential scans steal 16-page morsels concurrently across CPU cores reusing worker-local `ColumnVector` buffers.
  - **FxHashJoin + TopN Heap Fusion**: Zero-boxing integer hash joins + O(N log K) bounded TopN heaps outperform row-at-a-time volcano pipelines on multi-table analytical queries.
- **Why PostgreSQL 16 wins on single-txn `UPDATE` fsync TPS (352 vs 152 TPS)**:
  - PostgreSQL pre-allocates 16 MiB WAL segment files so each commit's `fdatasync()` only flushes data blocks without modifying filesystem inode size metadata. DappsQL's append-growing `dappsql.wal` currently triggers an inode-size metadata flush on growing writes (still 2.62× faster than MySQL 8.0 InnoDB's doublewrite + redo flush at 58 TPS).

## How to Reproduce

```bash
# 1. Build optimized release binary
cargo build --release --bin dappsql

# 2. Ensure PostgreSQL 16, MySQL 8.0, python3-psycopg2, python3-pymysql are installed
# 3. Run the isolated benchmark harness (spins up temporary instances in /tmp and cleans up automatically)
/usr/bin/python3 benchmarks/run_production_bench.py --users 100000 --orders 300000 --out-json benchmarks/latest_results.json
```
