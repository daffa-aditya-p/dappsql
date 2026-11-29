# Benchmarks

This directory contains a reproducible benchmark harness comparing DappsQL 0.3.0 (both embedded Rust and TCP via `psycopg2`) against PostgreSQL 16.15 and MySQL 8.0.46 on the same machine, schema, dataset, and SQL queries.

## Setup

- Hardware: 2 vCPU Intel Xeon @ 2.30 GHz (`sse4_2`, `avx2`, `bmi2`, `popcnt`), 7.8 GiB RAM, Ubuntu 24.04 Linux.
- Dataset: 400,000 rows across two tables and three B+Tree indexes:
  - `users`: 100,000 rows, primary key B+Tree on `id`
  - `orders`: 300,000 rows, primary key B+Tree on `id` + secondary B+Tree `idx_orders_user` on `user_id`
- Parity configuration:
  - DappsQL 0.3.0: persistent disk pages (`pages.db`), ARIES WAL (`wal_sync_on_commit = true`, `fdatasync` on commit), 128 MiB `ShardedBufferPool` (32 shards), `work_mem = 64 MiB`, `parallel_workers = 2`.
  - PostgreSQL 16.15: `shared_buffers = 128MB`, `work_mem = 64MB`, `max_parallel_workers = 2`, `synchronous_commit = on`, `fsync = on`.
  - MySQL 8.0.46 (InnoDB): `innodb_buffer_pool_size = 128M`, `sort_buffer_size = 16M`, `innodb_flush_log_at_trx_commit = 1`.
- Verification: the harness checks that all four engines return identical query results (`scan_count = 180,000`, `join_top_cnt = 12,000`, window rows = `20`).

## Results

Raw numbers are stored in [latest_results.json](latest_results.json).

| Workload (400k rows, disk + ACID WAL) | DappsQL 0.3 (Embed) | DappsQL 0.3 (TCP) | PostgreSQL 16.15 | MySQL 8.0.46 | TCP vs PG16 | TCP vs MySQL8 |
|---|---:|---:|---:|---:|---:|---:|
| Bulk load (400k rows, 3 B+Trees) | 91,568 rows/s | 77,586 rows/s | 72,917 rows/s | 47,667 rows/s | 1.06x | 1.63x |
| OLTP PK lookup, 1 thread | 58,593 QPS | 7,966 QPS | 6,386 QPS | 3,637 QPS | 1.25x | 2.19x |
| OLTP PK lookup, 1 thread p50 latency | 13.7 us | 104.1 us | 141.9 us | 254.0 us | 1.36x lower | 2.44x lower |
| OLTP PK lookup, 4 threads | 106,511 QPS | 15,494 QPS | 12,307 QPS | 6,483 QPS | 1.26x | 2.39x |
| OLTP secondary index lookup | 58,258 QPS | 7,841 QPS | 5,778 QPS | 2,991 QPS | 1.36x | 2.62x |
| OLTP durable ACID update (`fsync`) | 166 TPS | 152 TPS | 352 TPS | 58 TPS | 0.43x | 2.62x |
| OLAP scan + filter + agg (300k rows) | 14.87 ms | 18.68 ms | 30.54 ms | 86.97 ms | 1.63x | 4.66x |
| OLAP join (100k x 300k) + group by + top-N | 40.20 ms | 44.64 ms | 96.05 ms | 483.11 ms | 2.15x | 10.82x |
| OLAP window (`ROW_NUMBER() OVER`) | 20.71 ms | 21.22 ms | 21.18 ms | 46.28 ms | 1.00x | 2.18x |
| Clean checkpoint & cold restart (400k rows) | 613.80 ms | - | - | - | - | - |

### Notes

- On OLTP reads, `ShardedBufferPool` avoids a single global buffer latch by splitting frames across 32 `RwLock` shards and updating LRU-2 timestamps atomically on cache hits.
- On OLAP queries, top-down projection pruning skips decoding unused columns (including wide text fields), morsel-driven scans split 16-page chunks across CPU cores while reusing worker-local column buffers, and `FxHashJoin` + `TopN` avoid row-by-row allocations.
- On durable single-transaction `UPDATE` throughput, PostgreSQL 16 is ahead (352 vs 152 TPS). Postgres pre-allocates 16 MiB WAL segment files, so `fdatasync` only flushes data blocks without modifying filesystem inode size metadata. DappsQL currently appends to a growing `dappsql.wal` file, triggering a metadata flush on every commit (still 2.62x ahead of MySQL 8.0 InnoDB at 58 TPS).

## Reproducing

Requires PostgreSQL 16, MySQL 8.0, `psycopg2`, and `pymysql` installed locally. The script starts isolated temporary server instances under `/tmp` and removes them on exit.

```bash
cargo build --release --bin dappsql
python3 benchmarks/run_production_bench.py --users 100000 --orders 300000 --out-json benchmarks/latest_results.json
```
