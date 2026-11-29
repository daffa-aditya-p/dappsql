# DappsQL

A high-performance, zero-dependency ACID Relational Database Management System (RDBMS) written in pure Rust (Edition 2024).

## Architecture Overview (v0.3.0)

DappsQL v0.3.0 integrates a full production-grade relational storage, concurrency, optimizer, and vectorized execution engine with **zero external crates**:

- **Hardware-Accelerated Checksums & Fast Hashing (`src/checksum.rs`)**
  - Runtime-detected x86_64 SSE4.2 hardware CRC32C (`_mm_crc32_u64`) with slicing-by-8 software fallback (~6.5 GB/s) and zero-allocation streaming verification.
  - Fast `FxHashMap` / `FxHashSet` for joins, aggregates, distinct, query plan caching, and sharded buffer page tables.
- **Sharded Buffer Pool & Persistent Slotted-Page Storage (`src/storage/`)**
  - **32-Shard `ShardedBufferPool`** (`src/storage/sharded_buffer.rs`): independent shard `RwLock`s + lock-free `AtomicU64` LRU-2 timestamps on resident cache hits so concurrent multi-core reads never take write locks.
  - Lock-free positional disk I/O (`pread`/`pwrite` + `fdatasync`) via `DiskPageStore` alongside `MemoryPageStore`.
  - 40-byte slotted page headers with full 64-bit WAL LSNs, zero-copy record slices, dead-slot reuse, and slot-preserving in-place `compact()`.
  - 24-byte MVCC tuple headers (`xmin`, `xmax`, `cmin`, `cmax`) with O(1) header checks and zero-allocation projected columnar decoding (`RecordSchema::decode_projected_cols()`).
- **Full 3-Phase ARIES WAL & Persistent Disk-Backed B+Tree Indexes (`src/wal.rs`, `src/index/`)**
  - Async buffered WAL appends with coalesced group-commit `fdatasync` on `COMMIT` / `CHECKPOINT`, torn-tail repair, and Analysis → Redo → Undo with CLRs directly into `ShardedBufferPool`.
  - Balanced O(log N) `BPlusTree` / `ConcurrentBPlusTree` with true borrow/merge deletion, O(N) bottom-up bulk loading, streaming `RangeIter`, composite multi-column keys, and **atomic LSN-watermarked disk persistence** (`<data_dir>/indexes/*.idx` + CRC32C) for fast clean restarts.
- **PostgreSQL-Style MVCC (`src/mvcc.rs`)**
  - `READ COMMITTED` and `REPEATABLE READ` snapshot isolation, Commit Log (CLOG), `SAVEPOINT` / `ROLLBACK TO SAVEPOINT` / `RELEASE SAVEPOINT`, first-writer-wins write-conflict detection, O(log N) indexed `UPDATE`/`DELETE`/Foreign-Key checks, and `VACUUM` dead tuple reclamation.
- **Complete SQL Frontend, Query Plan Cache & Cost-Based Optimizer (`src/sql/`, `src/planner.rs`, `src/catalog.rs`)**
  - Full UTF-8 lexer, stratified parser with accurate operator precedence, **SQL Window Functions (`OVER (PARTITION BY ... ORDER BY ...)`)**, CTEs (`WITH`), set operations (`UNION`/`INTERSECT`/`EXCEPT`), subqueries (`IN`, `EXISTS`, scalar, derived tables), `CASE`, `CAST`, `RETURNING`, `ON CONFLICT DO NOTHING`, `EXPLAIN [ANALYZE]`, `ANALYZE`, `VACUUM`, `CHECKPOINT`, session `SET`/`SHOW`/`DISCARD`, and vector distance operators (`<->`, `<=>`).
  - Positional `BoundExpr::Column(usize)` binding, `QueryPlanCache` (auto-invalidated on DDL/ANALYZE), constant folding, join-aware predicate pushdown, **Top-Down Projection Pruning**, cost-based B+Tree index selection, and `TopN` heap fusion.
- **Parallel Morsel-Driven Vectorized Execution & External Spill-to-Disk Sort (`src/execution/`)**
  - **Morsel-driven work-stealing parallel scans** across CPU cores reusing worker-local columnar `DataBatch` vectors (2048 rows/batch) with zero-copy selection vectors.
  - Tight AVX2-friendly columnar kernels for filters and `COUNT`/`SUM`/`AVG`/`MIN`/`MAX`, single-pass zero-boxing integer `FxHashAggregate` & `FxHashJoin` (`INNER`/`LEFT`/`RIGHT`/`FULL`), O(N log K) `TopN`, full SQL Window Functions (`ROW_NUMBER`, `RANK`, `DENSE_RANK`, `NTILE`, `LAG`, `LEAD`, `FIRST_VALUE`, `LAST_VALUE`, running/partition aggregates), and **External Spill-to-Disk K-Way Merge Sort** (`work_mem`) with automatic RAII temp-file cleanup.
- **PostgreSQL Wire Protocol v3 Server & CLI (`src/protocol/pgwire.rs`, `src/bin/dappsql.rs`)**
  - Multi-client TCP server speaking PostgreSQL Wire Protocol v3 (Simple + Extended Query with `Describe`), tested live against `psycopg2` (libpq).

## Production-Scale Benchmarks vs PostgreSQL 16.15 & MySQL 8.0.46

Measured on the same 2-core Intel Xeon VM (Ubuntu 24.04) with **400,000 rows** (`100,000 users` + `300,000 orders`, 3 B+Tree indexes), **persistent disk storage + ACID WAL fsync**, and identical **128 MiB buffer pool** limits (`shared_buffers=128MB`, `innodb_buffer_pool_size=128M`). Reproducible via [`benchmarks/run_production_bench.py`](benchmarks/run_production_bench.py):

| Workload (400,000 Rows, Disk + ACID WAL) | DappsQL 0.3 (Embed) | **DappsQL 0.3 (TCP)** | PostgreSQL 16.15 (TCP) | MySQL 8.0.46 (TCP) |
|---|---:|---:|---:|---:|
| **Bulk Load (400k rows, 3 B+Trees)** ↑ | **91,568 rows/s** | **77,586 rows/s** | 72,917 rows/s | 47,667 rows/s |
| **OLTP PK Point Lookup 1T (QPS)** ↑ | **58,593 QPS** | **7,966 QPS** | 6,386 QPS | 3,637 QPS |
| **OLTP PK Lookup 1T p50 Latency** ↓ | **13.7 µs** | **104.1 µs** | 141.9 µs | 254.0 µs |
| **OLTP PK Lookup 4T Concurrent (QPS)** ↑ | **106,511 QPS** | **15,494 QPS** | 12,307 QPS | 6,483 QPS |
| **OLTP Secondary Index Lookup (QPS)** ↑ | **58,258 QPS** | **7,841 QPS** | 5,778 QPS | 2,991 QPS |
| **OLTP Durable ACID Update fsync (TPS)** ↑ | 166 TPS | 152 TPS | **352 TPS** | 58 TPS |
| **OLAP Scan+Filter+Agg 300k** ↓ | **14.87 ms** | **18.68 ms** | 30.54 ms | 86.97 ms |
| **OLAP Join 100k×300k + GroupBy + TopN** ↓ | **40.20 ms** | **44.64 ms** | 96.05 ms | 483.11 ms |
| **OLAP Window `ROW_NUMBER() OVER`** ↓ | **20.71 ms** | **21.22 ms** | 21.18 ms | 46.28 ms |
| **Clean Checkpoint & Cold Restart (400k)** ↓ | **613.80 ms** | — | — | — |

See [`benchmarks/README.md`](benchmarks/README.md) for full methodology, transparent engineering trade-offs, and JSON output.

## Quick Start

```bash
# Run full unit & integration test suite
cargo test --release

# Launch interactive SQL REPL (in-memory or persistent)
cargo run --release -- repl
cargo run --release -- repl --data ./my_db

# Start PostgreSQL-wire compatible TCP server (compatible with psql & psycopg2)
cargo run --release -- serve --host 127.0.0.1 --port 5432 --data ./my_db

# Execute one-shot SQL
cargo run --release -- exec "SELECT 2 * 3 + 4, UPPER('dappsql');"

# Run built-in microbenchmarks or 400k-row production benchmark
cargo run --release -- bench
cargo run --release -- bench-prod --users 100000 --orders 300000
```

## Documentation

- [Binary Page, MVCC Record & Persistent B+Tree Format](docs/page-format.md)
- [WAL Format & ARIES Crash Recovery](docs/wal-format.md)
- [Query Compilation & Parallel Vectorized Execution Trace](docs/query-trace.md)
- [Production Benchmark Harness & Results vs PostgreSQL 16 / MySQL 8.0](benchmarks/README.md)
