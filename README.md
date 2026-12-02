# DappsQL

DappsQL is a relational database engine written in pure Rust (`std` only, zero external crates). It implements slotted-page storage, a sharded buffer pool, MVCC snapshot isolation, 3-phase ARIES crash recovery, persistent B+Tree indexes, a cost-based query planner, vectorized parallel execution, and a PostgreSQL wire protocol v3 server.

You can embed it directly as a Rust crate or run it as a standalone TCP server compatible with `psql`, `psycopg2`, `psycopg3`, `pgx`, `tokio-postgres`, and other standard Postgres clients (both text and binary Extended Query Protocol v3).

## Architecture

```text
  psql / psycopg / pgx / libpq      Rust application
            |                              |
     PgWireServer (TCP)            Database / Session
            \                              /
             +-------------+--------------+
                           |
                    SQL Lexer & Parser
                           |
             QueryPlanner + QueryPlanCache
                           |
            Vectorized Execution (2048-row batches)
         morsel scans | hash join/agg | window | spill sort
                           |
        +------------------+------------------+
        |                  |                  |
  ShardedBufferPool   ConcurrentBPlusTree   WalManager
  (32 RwLock shards)  (CRC32C snapshots)    (ARIES + fdatasync)
        |                  |                  |
    pages.db         indexes/*.idx       dappsql.wal   catalog.bin
```

## Install

Prebuilt binaries and source builds are supported on Linux, macOS, and Windows (`x86_64` and `aarch64`). Each installer downloads a SHA256-verified release archive when available and falls back to building from source with Cargo otherwise.

**Linux and macOS:**

```bash
curl -fsSL https://raw.githubusercontent.com/daffa-aditya-p/dappsql/main/install.sh | sh

# System-wide (/usr/local/bin) or uninstall
curl -fsSL https://raw.githubusercontent.com/daffa-aditya-p/dappsql/main/install.sh | sh -s -- --system
curl -fsSL https://raw.githubusercontent.com/daffa-aditya-p/dappsql/main/install.sh | sh -s -- --uninstall
```

**Windows (PowerShell):**

```powershell
irm https://raw.githubusercontent.com/daffa-aditya-p/dappsql/main/install.ps1 | iex

# Uninstall
$env:DAPPSQL_UNINSTALL = "1"; irm https://raw.githubusercontent.com/daffa-aditya-p/dappsql/main/install.ps1 | iex
```

**From source** (requires Rust Edition 2024, `rustc 1.88+`):

```bash
cargo build --release
```

## Quick Start

DappsQL runs in two modes:

- **Embedded**: linked directly into a Rust process via `dappsql::Database` (similar to SQLite or DuckDB). No socket hop or wire serialization; OLTP point lookups run around 14 us p50.
- **TCP server**: started via `dappsql serve` using PostgreSQL wire protocol v3 (similar to PostgreSQL or MySQL). Clients in Python, Go, Node.js, or `psql` connect over TCP; OLTP point lookups run around 104 us p50 including network round-trip.

### CLI

```bash
# Initialize a persistent database directory (optional --root-password sets initial root password)
dappsql init --data ./mydb

# Start the PostgreSQL-wire TCP server (SIGINT/SIGTERM triggers graceful drain + checkpoint)
dappsql serve --host 127.0.0.1 --port 5432 --data ./mydb --buffer-pool-mb 256 --workers 4

# Interactive SQL shell (omit --data for in-memory mode)
dappsql repl --data ./mydb -U root

# One-shot SQL from argument, file (-f), or stdin with table/csv/json output
dappsql exec --data ./mydb "SELECT 1 + 1 AS two;"
dappsql exec --data ./mydb -f schema.sql --quiet
echo "SELECT * FROM users;" | dappsql exec --data ./mydb --format json --quiet

# Operational commands
dappsql status --data ./mydb
dappsql checkpoint --data ./mydb
dappsql backup --data ./mydb --out ./mydb_backup
dappsql info

# Built-in benchmarks
dappsql bench
dappsql bench-prod --users 100000 --orders 300000
```

Inside `dappsql repl`, meta-commands include `\dt` (tables), `\di` (indexes), `\du` (users and roles), `\d <table>` (describe), `\i <file.sql>` (run file), `\format table|csv|json`, `\timing`, `\checkpoint`, `\status`, `\?`, and `\q`.

CLI flags also fall back to environment variables: `DAPPSQL_DATA`, `DAPPSQL_HOST`, `DAPPSQL_PORT`, `DAPPSQL_USER`, `DAPPSQL_PASSWORD`, `DAPPSQL_ROOT_PASSWORD`, `DAPPSQL_BUFFER_POOL_MB`, `DAPPSQL_WORK_MEM_MB`, `DAPPSQL_WORKERS`, and `DAPPSQL_MAX_CONNECTIONS`.

### Docker and systemd

```bash
docker build -t dappsql .
docker run -d --name dappsql -p 5432:5432 \
  -e DAPPSQL_ROOT_PASSWORD="change_me_in_production" \
  -v dappsql_data:/var/lib/dappsql dappsql
```

A hardened systemd unit file is provided at [deploy/dappsql.service](deploy/dappsql.service):

```bash
sudo cp deploy/dappsql.service /etc/systemd/system/dappsql.service
sudo useradd --system --home-dir /var/lib/dappsql --shell /usr/sbin/nologin dappsql
sudo systemctl daemon-reload
sudo systemctl enable --now dappsql
```

### Connecting over PostgreSQL Wire Protocol

A fresh database starts with a default `root` (`SUPERADMIN`) account with an empty password, restricted to localhost (`127.0.0.1` / `::1`) until you set a password.

```bash
# Default localhost login (before setting a password)
psql -h 127.0.0.1 -p 5432 -U root

# After setting a password (authenticates via SCRAM-SHA-256)
PGPASSWORD='strong-password' psql -h 127.0.0.1 -p 5432 -U root
```

```python
import psycopg2

conn = psycopg2.connect(
    host="127.0.0.1",
    port=5432,
    user="root",
    password="",  # or your SCRAM-SHA-256 password once configured
    dbname="dappsql",
)
cur = conn.cursor()
cur.execute("SELECT id, name FROM users WHERE id = %s", (1,))
print(cur.fetchall())
```

### Authentication and Access Control

`PgWireServer` implements RFC 7677 **SCRAM-SHA-256** authentication in pure Rust (`std` only) with role-based access control:

- **Default account**: `root` (`SUPERADMIN`) with an empty password on initial setup. Empty-password TCP logins are accepted strictly from loopback (`127.0.0.1` / `::1`); remote peers receive SQLSTATE `28000` until a password is set via `ALTER USER root WITH PASSWORD '...'` or `DAPPSQL_ROOT_PASSWORD`.
- **Credential storage**: Passwords are stretched with 4,096-iteration PBKDF2-HMAC-SHA-256 and 16-byte CSPRNG salts (`/dev/urandom` on Unix, Win32 `BCryptGenRandom` on Windows). Only `(iterations, salt, StoredKey, ServerKey)` are persisted in `catalog.bin` (`0600` on Unix); plaintext passwords are never stored or transmitted during SCRAM logins.
- **Fast, hardened login path**: Server-side SCRAM verification performs 3 SHA-256/HMAC evaluations in constant time (< 3 us), unknown usernames execute a constant-time dummy SCRAM round to prevent username enumeration, and failed attempts trigger a per-(IP, user) exponential backoff throttle.
- **Role hierarchy** (enforced per statement with instant live-session revocation on `ALTER`/`DROP`/`GRANT`/`REVOKE`):
  - `SUPERADMIN`: unrestricted access, including creating/modifying/dropping `ADMIN` and `SUPERADMIN` accounts.
  - `ADMIN`: full schema DDL (`CREATE`/`ALTER`/`DROP TABLE`, indexes), maintenance (`VACUUM`, `ANALYZE`, `CHECKPOINT`), `SHOW USERS`, and managing `READWRITE`/`READONLY` accounts.
  - `READWRITE`: `SELECT`, `INSERT`, `UPDATE`, `DELETE`, sequences, transactions, and changing own password.
  - `READONLY`: `SELECT`, `EXPLAIN`, `SHOW TABLES`, `DESCRIBE`, and changing own password.

```sql
-- Secure the default root account
ALTER USER root WITH PASSWORD 'strong-root-secret';

-- Create additional accounts (both MySQL and PostgreSQL syntax supported)
CREATE USER ops_super IDENTIFIED BY 'super-secret' ROLE SUPERADMIN;
CREATE USER db_admin  WITH PASSWORD 'admin-secret' ADMIN;
CREATE USER app_svc   IDENTIFIED BY 'app-secret'   ROLE READWRITE;
CREATE USER bi_reader WITH PASSWORD 'ro-secret'    READONLY;

-- Manage roles, lock/unlock accounts, and inspect users
GRANT ADMIN TO app_svc;
REVOKE ADMIN FROM app_svc;
ALTER USER bi_reader LOCK;
ALTER USER bi_reader UNLOCK;
DROP USER IF EXISTS bi_reader;

SHOW USERS;
SELECT CURRENT_USER;
```

### Embedding in Rust

```rust
use dappsql::{Database, DatabaseConfig, DqlResult};

fn main() -> DqlResult<()> {
    let db = Database::open("./mydb", DatabaseConfig::default())?;
    let mut session = db.new_session();

    session.execute(
        "CREATE TABLE accounts (id INT PRIMARY KEY, owner TEXT, balance DOUBLE);
         INSERT INTO accounts VALUES (1, 'alice', 500.0), (2, 'bob', 250.0);",
    )?;

    session.execute("BEGIN;")?;
    session.execute("UPDATE accounts SET balance = balance - 100 WHERE id = 1;")?;
    session.execute("UPDATE accounts SET balance = balance + 100 WHERE id = 2;")?;
    session.execute("COMMIT;")?;

    let result = session.execute_one("SELECT id, owner, balance FROM accounts ORDER BY id;")?;
    print!("{}", result.format_table());
    Ok(())
}
```

## Internals

### Storage and Buffer Pool

Heap tables are stored as fixed-size slotted pages (default 8 KiB) with a 40-byte little-endian header containing the 64-bit page LSN and a CRC32C checksum. Checksums dispatch at runtime to x86_64 SSE4.2 (`_mm_crc32_u64`) or AArch64 ARMv8 CRC (`__crc32cd`), falling back to slicing-by-8 elsewhere. Rows larger than a single page's inline capacity automatically spill across WAL-logged `PageType::Overflow` chains (TOAST-style out-of-line storage) with a 32-byte inline MVCC stub, supporting arbitrary multi-hundred-KB `TEXT` and `BYTEA` values.

Deleted slots are tombstoned and reused on later inserts. When a page runs out of contiguous free space despite having fragmented dead space, `SlottedPage::compact` packs live tuples in place without changing existing `slot_id` indices, keeping B+Tree `(page_id, slot_id)` pointers intact. Empty heap pages reclaimed by `VACUUM`, `TRUNCATE`, `DROP TABLE`, or `VACUUM FULL` are returned to a free-page pool (lowest page ID reused first) and trailing unused pages are truncated directly off `pages.db`.

Each tuple begins with a 24-byte MVCC header (`xmin`, `xmax`, `cmin`, `cmax`) followed by a self-describing v2 column count so `ALTER TABLE ADD COLUMN` (including `DEFAULT` values and crossing 8-column NULL bitmap boundaries) works without corrupting existing rows. Scans check visibility from those 24 bytes before touching the payload, and `RecordSchema::decode_projected_cols` skips columns that the query does not need.

`ShardedBufferPool` partitions frames across 32 independent `RwLock` shards backed by positional I/O (`pread`/`pwrite` on Unix, Win32 `seek_read`/`seek_write` on Windows) in `DiskPageStore`. Resident cache hits update `AtomicU64` LRU-2 timestamps under shared read locks so concurrent readers do not serialize on a single pool latch.

### WAL and Crash Recovery

Modifications append records to `dappsql.wal` in memory buffers and flush via `fdatasync` on `COMMIT` or `CHECKPOINT`. On startup, `Database::open` installs the WAL-before-data eviction barrier first and runs 3-phase ARIES recovery directly into the sharded buffer pool:

1. **Analysis** scans from the last Checkpoint v2 (which carries the MVCC CLOG watermark and aborted-transaction list) to reconstruct active transactions and dirty pages, truncating any torn tail record whose checksum fails.
2. **Redo** replays missing page updates (`PageInit`, `OverflowWrite`, `Insert`, `Update`, `Delete`, `Clr`, `PageVacuum`) where `page.lsn < record.lsn`, cleanly recovering uninitialized all-zero sparse holes left by out-of-order dirty-page evictions when the working set exceeds the buffer pool while preserving CRC32C bit-flip detection on non-zero pages.
3. **Undo** rolls back uncommitted transactions in reverse LSN order and emits Compensation Log Records (CLRs).

Running `CHECKPOINT` flushes dirty pages, writes LSN-stamped B+Tree index snapshots, persists `catalog.bin`, and atomically truncates `dappsql.wal` down to a single Checkpoint v2 record when no transactions are active.

### MVCC and Transactions

Transactions support `READ COMMITTED` and `REPEATABLE READ` isolation, PostgreSQL-compatible abort-on-error (`25P02`) with `SAVEPOINT` / `ROLLBACK TO SAVEPOINT` / `RELEASE SAVEPOINT` recovery, atomic multi-statement batches, transactional DDL (`CREATE`/`ALTER`/`DROP TABLE`, `TRUNCATE`, `CREATE`/`DROP INDEX` inside `BEGIN ... COMMIT/ROLLBACK`), first-writer-wins write-conflict detection, `VACUUM`, and `VACUUM FULL`. Readers acquire shared locks and run concurrently with other readers; writers coordinate through a writer gate.

### B+Tree Indexes

Indexes are balanced B+Trees supporting single and composite keys, point and range lookups, borrow/merge deletions, and bottom-up bulk loading. Equality predicates in `UPDATE`, `DELETE`, and `FOREIGN KEY` validation use matching indexes directly rather than scanning the heap.

Running `CHECKPOINT` flushes dirty pages and writes CRC32C-verified index snapshots to `<data_dir>/indexes/<name>.idx` stamped with the checkpoint LSN. On a clean restart where no WAL redo/undo was needed, `Database::open` loads these files directly instead of rebuilding indexes from heap pages.

### Planner and Execution

The parser enforces bounded expression nesting and flat chain limits (`54001`) to guard against stack-overflow inputs. The planner resolves column references to static positional indices (`BoundExpr::Column(usize)`) and caches compiled plans per SQL string in `QueryPlanCache` (automatically invalidated whenever DDL or `ANALYZE` bumps `catalog_version`). Optimization passes include:

- constant folding, boolean simplification, and cross-type literal coercion
- predicate pushdown through joins (including single-side `JOIN ... ON` predicates pushed to `IndexScan`)
- top-down projection pruning across scans, joins, aggregates, window operators, and sorts (`COUNT(*)` prunes down to an empty projection list)
- cost-based B+Tree index selection (point, range, `BETWEEN`, `IN`, composite prefixes)
- `Sort` + `Limit` fusion into a bounded `TopN` heap and `LIMIT` early-termination propagation into joins
- fused streaming aggregates directly over non-equi `NestedLoopJoin` (O(1) join memory) plus a configurable `max_query_memory` guard (`53200`)

Execution operates on 2048-row columnar `DataBatch` blocks with zero-copy selection vectors, honoring `SET statement_timeout` and live PostgreSQL wire `CancelRequest` (`57014`). Table scans above 32 pages run across worker threads using 16-page morsel stealing and worker-local vector reuse. Vectorized kernels handle filters and global `COUNT`/`SUM`/`AVG`/`MIN`/`MAX`, hash joins and group-by aggregations use `FxHashMap`, and `Sort` spills sorted runs to temporary files for K-way merge sort whenever buffered rows exceed `work_mem`, following PostgreSQL `NULLS FIRST`/`NULLS LAST` ordering across all sort, Top-N, spill, and window paths.

## SQL Support

| Area | Supported |
|---|---|
| Data types | `INT8`/`TINYINT`, `INT16`/`SMALLINT`/`SMALLSERIAL`, `INT32`/`INT`/`SERIAL`, `INT64`/`BIGINT`/`BIGSERIAL` (checked width overflow `22003`), `NUMERIC(p, s)`/`DECIMAL(p, s)` (exact 128-bit fixed-point), `FLOAT32`/`REAL`, `FLOAT64`/`DOUBLE`, `BOOL`, `TEXT`/`VARCHAR(n)`/`CHAR(n)` (length-enforced `22001` & cast truncation)/`JSON`/`JSONB`, `BYTES`/`BYTEA` (TOAST overflow >8 KiB), `DATE`/`TIMESTAMP` (strict calendar validation `22008`), `UUID`, `VECTOR(n)` (`<->`, `<=>`) |
| Queries | `SELECT`, `INNER`/`LEFT`/`RIGHT`/`FULL`/`CROSS` joins, `WITH` (CTEs), `UNION`/`INTERSECT`/`EXCEPT`, correlated and uncorrelated `IN`/`EXISTS`/scalar/derived subqueries, `GROUP BY`/`HAVING`, `ORDER BY` (expressions, ordinal positions, `ASC`/`DESC` `NULLS FIRST`/`LAST`), `LIMIT`/`OFFSET` (and MySQL `LIMIT offset, count`), `DISTINCT`, `CASE`, `CAST`, `COALESCE`/`IFNULL`/`IF`/`NULLIF`, `LIKE`/`ILIKE ... ESCAPE`, `TRIM`/`LTRIM`/`RTRIM`/`SUBSTRING`/`LEFT`/`RIGHT`/`LPAD`/`RPAD`/`SPLIT_PART`/`CONCAT_WS`/`REVERSE`/`REPEAT`, `GREATEST`/`LEAST`/`MOD`/`SIGN`/`PI`/`TRUNC`, `nextval`/`currval`/`setval`, `LAST_INSERT_ID()`, Unicode unquoted identifiers |
| Window functions | `ROW_NUMBER`, `RANK`, `DENSE_RANK`, `NTILE`, `LAG`, `LEAD`, `FIRST_VALUE`, `LAST_VALUE`, partition and running `SUM`/`COUNT`/`AVG`/`MIN`/`MAX` with `OVER (PARTITION BY ... ORDER BY ...)` |
| DML & DDL | Transactional `CREATE`/`ALTER`/`DROP TABLE`, `TRUNCATE TABLE`, `CREATE`/`DROP INDEX`, `AUTO_INCREMENT`, MySQL table options (`ENGINE=...`, `DEFAULT CHARSET=...`), `PRIMARY KEY`, `UNIQUE`, `FOREIGN KEY` (`ON DELETE`/`ON UPDATE` `RESTRICT`/`NO ACTION`/`CASCADE`/`SET NULL`), `NOT NULL`, `DEFAULT`, `CHECK` (column and table-level), `INSERT IGNORE`, `ON CONFLICT ... DO NOTHING\|DO UPDATE SET`, `ON DUPLICATE KEY UPDATE` (`VALUES(col)`), `REPLACE INTO`, `UPDATE`, `DELETE`, `RETURNING`, exact SQLSTATEs (`22001`/`22003`/`22008`/`22012`/`2201E`/`23502`/`23503`/`23505`/`23514`/`25P02`/`3D000`/`42601`/`42P01`/`53200`/`54001`/`57014`) |
| Users & Auth | `CREATE`/`ALTER`/`DROP USER\|ROLE`, `IDENTIFIED BY`/`PASSWORD`, `ROLE SUPERADMIN\|ADMIN\|READWRITE\|READONLY`, `LOCK`/`UNLOCK`, `GRANT`/`REVOKE`, `SHOW USERS`, `CURRENT_USER`, `dql_catalog.dql_users`, RFC 7677 `SCRAM-SHA-256` |
| Transactions & ops | `BEGIN`, `COMMIT`, `ROLLBACK`, `SAVEPOINT`, `RELEASE`, `ROLLBACK TO`, `EXPLAIN [ANALYZE]`, `ANALYZE`, `VACUUM [FULL]`, `CHECKPOINT`, `SET statement_timeout`/`SHOW`/`DISCARD`, wire `CancelRequest`, `dql_catalog.*` system tables |

## Benchmarks

Measured on a 2-vCPU Intel Xeon (2.30 GHz, SSE4.2/AVX2, 7.8 GiB RAM, Ubuntu 24.04) over 400,000 rows (`100,000 users` + `300,000 orders`, 3 B+Tree indexes), persistent disk storage, synchronous commit (`fdatasync`), 128 MiB buffer pool (`shared_buffers=128MB`, `innodb_buffer_pool_size=128M`), and 64 MiB `work_mem`. TCP benchmarks run through `psycopg2` (DappsQL & PostgreSQL) and `pymysql` (MySQL).

| Workload (400k rows, disk + ACID WAL) | DappsQL 0.3 (Embed) | DappsQL 0.3 (TCP) | PostgreSQL 16.15 | MySQL 8.0.46 |
|---|---:|---:|---:|---:|
| Bulk load (400k rows, 3 B+Trees) | 91,568 rows/s | 77,586 rows/s | 72,917 rows/s | 47,667 rows/s |
| OLTP PK lookup, 1 thread | 58,593 QPS | 7,966 QPS | 6,386 QPS | 3,637 QPS |
| OLTP PK lookup, 1 thread p50 latency | 13.7 us | 104.1 us | 141.9 us | 254.0 us |
| OLTP PK lookup, 4 threads | 106,511 QPS | 15,494 QPS | 12,307 QPS | 6,483 QPS |
| OLTP secondary index lookup | 58,258 QPS | 7,841 QPS | 5,778 QPS | 2,991 QPS |
| OLTP durable ACID update (`fsync`) | 166 TPS | 152 TPS | 352 TPS | 58 TPS |
| OLAP scan + filter + agg (300k rows) | 14.87 ms | 18.68 ms | 30.54 ms | 86.97 ms |
| OLAP join (100k x 300k) + group by + top-N | 40.20 ms | 44.64 ms | 96.05 ms | 483.11 ms |
| OLAP window (`ROW_NUMBER() OVER`) | 20.71 ms | 21.22 ms | 21.18 ms | 46.28 ms |
| Clean checkpoint & cold restart (400k rows) | 613.80 ms | - | - | - |

DappsQL is faster than PostgreSQL 16 and MySQL 8 on OLTP point reads, bulk loading, and analytical scans/joins because cache hits do not take exclusive buffer pool locks, unused columns are pruned before decode, and large scans run in parallel over columnar batches.

PostgreSQL 16 leads on durable single-statement `UPDATE` TPS (352 vs 152 TPS) because Postgres writes into pre-allocated 16 MiB WAL segment files so `fdatasync` skips filesystem inode-size metadata updates. DappsQL currently appends to a growing `dappsql.wal` file, which incurs that metadata flush on each commit.

Full methodology, queries, and raw output live in [benchmarks/README.md](benchmarks/README.md) and [benchmarks/latest_results.json](benchmarks/latest_results.json). To reproduce:

```bash
cargo build --release --bin dappsql
python3 benchmarks/run_production_bench.py --users 100000 --orders 300000 --out-json benchmarks/latest_results.json
```

## Configuration

Key fields on `DatabaseConfig` (`src/config.rs`):

| Field | Default | Notes |
|---|---|---|
| `page_size` | `8192` | Supported values: 4096, 8192, 16384, 32768 |
| `buffer_pool_size` | `128 MiB` | Divided across `buffer_pool_shards` |
| `buffer_pool_shards` | `32` | Must be a power of two |
| `work_mem` | `64 MiB` | Memory budget before `Sort` spills runs to disk |
| `max_query_memory` | `256 MiB` | Per-query materialization memory guard (`53200`; `0` disables) |
| `parallel_workers` | `0` | `0` auto-detects CPU cores via `available_parallelism` |
| `wal_sync_on_commit` | `true` | Calls `fdatasync` on every `COMMIT` when enabled |
| `vector_batch_size` | `2048` | Rows per columnar `DataBatch` |
| `plan_cache_capacity` | `512` | Max cached compiled plans (`0` disables cache) |
| `btree_order` | `64` | B+Tree branching factor |

## On-Disk Layout

When opened with `--data <dir>`, DappsQL writes:

```text
<dir>/
  catalog.bin          atomic catalog v4 snapshot (tables, constraints, defaults, sequences, SCRAM users; mode 0600 on Unix)
  pages.db             fixed-size slotted heap and TOAST overflow pages (truncated on VACUUM FULL / TRUNCATE)
  dappsql.wal          write-ahead log with per-record CRC32C (truncated to Checkpoint v2 on CHECKPOINT)
  indexes/<name>.idx   LSN-stamped B+Tree snapshots written on CHECKPOINT
```

## Repository Structure

```text
src/
  bin/dappsql.rs         CLI (init, serve, repl, exec, status, checkpoint, backup, info, bench)
  auth.rs                pure-Rust SHA-256, HMAC, PBKDF2, SCRAM-SHA-256, RBAC roles, AuthThrottle
  checksum.rs            SSE4.2 / ARMv8 / slicing-by-8 CRC32C and FxHashMap
  config.rs              DatabaseConfig and validation
  catalog.rs             schema metadata, constraints, sequences, users, catalog v4 persistence
  engine.rs              Database, Session, RBAC enforcement, parallel scans, DML/DDL, TOAST, FK actions
  mvcc.rs                snapshots, CLOG watermark, savepoints, VACUUM horizon
  wal.rs                 WAL writer, group commit, Checkpoint v2 truncation, 3-phase ARIES recovery
  planner.rs             binding, CBO, join pushdown, projection pruning, correlated subqueries, param inference
  types.rs               DataType, ScalarValue, exact Decimal, CompositeKey, strict date/time/UUID/vector
  sql/                   UTF-8 lexer, AST, depth-bounded recursive-descent parser
  storage/               SlottedPage, TOAST overflow pages, MVCC record v2 codec, DiskPageStore, ShardedBufferPool
  index/                 BPlusTree, ConcurrentBPlusTree, .idx persistence
  execution/             vectorized operators, streaming NLJ agg, window functions, external spill sort
  protocol/              PostgreSQL wire protocol v3 server (SCRAM-SHA-256, text/binary extended query, CancelRequest)
tests/
  integration.rs         end-to-end SQL, MVCC, ARIES recovery, PG wire, CLI, spill sort tests
  crash_recovery.rs      heavy UPDATE, VACUUM, crash-cycle, and real SIGKILL torture tests
  correctness.rs         index differential oracle, catalog persistence, FK actions, SERIAL, correlated subqueries
  auth.rs                SCRAM-SHA-256 TCP wire, RBAC hierarchy, live revocation, Catalog v3 & CLI auth tests
  v032_fixes.rs          exact NUMERIC, checked int overflow, exact SQLSTATEs, binary PG wire, MySQL syntax tests
  v033_fixes.rs          small-pool SIGKILL eviction, ALTER TABLE, parser/join guards, txn DDL, TOAST, VACUUM FULL, WAL truncation, cancel/timeout
docs/
  page-format.md         binary page, MVCC tuple, and .idx layout
  wal-format.md          binary WAL record format and ARIES phases
  query-trace.md         end-to-end SQL compilation and execution walkthrough
benchmarks/
  run_production_bench.py  isolated harness against PostgreSQL and MySQL
deploy/
  dappsql.service        systemd unit file
.github/workflows/
  ci.yml                 multi-OS CI (Linux, macOS, Windows on x86_64 and ARM64)
  release.yml            6-target release builds + SHA256SUMS on v* tags
install.sh               Linux/macOS quick installer (prebuilt or Cargo fallback)
install.ps1              Windows PowerShell quick installer (prebuilt or Cargo fallback)
Dockerfile               multi-stage container image
```

Detailed format notes live in [docs/page-format.md](docs/page-format.md), [docs/wal-format.md](docs/wal-format.md), and [docs/query-trace.md](docs/query-trace.md).

## Known Limitations

- Concurrent readers scale across cores, but write transactions serialize behind an engine-level write gate.
- `dappsql.wal` truncates cleanly on `CHECKPOINT`, but between checkpoints it appends to a single growing file rather than recycling pre-allocated WAL segments, which limits single-statement durable `fsync` write throughput relative to PostgreSQL.
- B+Tree indexes reside in memory and persist via checkpoint snapshots rather than paging through the buffer pool, so index data must fit in RAM.
- `PgWireServer` authenticates via SCRAM-SHA-256, enforces RBAC, supports full text and binary Extended Query Protocol v3, and handles `CancelRequest`, but does not yet terminate TLS natively. For public networks, place DappsQL behind a TLS proxy (e.g. stunnel, Envoy, WireGuard, or Tailscale) until native opt-in TLS lands in v0.4.0.
- Morsel-driven parallelism currently covers sequential scans; hash joins and hash aggregations execute single-threaded over batches.

## Testing

```bash
cargo test --release --all-targets
cargo clippy --all-targets -- -D warnings
cargo fmt --all -- --check
```

## License

Dual-licensed under either [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
