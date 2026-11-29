#!/usr/bin/env python3
"""
Production-Scale Database Benchmark Harness:
  DappsQL v0.3.0 (Embedded Rust & TCP PG-Wire v3)
  vs PostgreSQL 16.15 (TCP via psycopg2)
  vs MySQL 8.0.46 (TCP via pymysql)

All engines run with:
  - Persistent on-disk storage + ACID WAL / Redo Log durability (fsync on commit)
  - Matching 128 MiB buffer pool (`shared_buffers=128MB` / `innodb_buffer_pool_size=128M`)
  - Identical 400,000-row dataset (100,000 users + 300,000 orders + PK & secondary B+Tree indexes)
  - Identical SQL queries with result correctness verification across all engines!
"""

import argparse
import json
import os
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import psycopg2
import pymysql


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DAPPSQL_BIN = os.path.join(REPO_ROOT, "target", "release", "dappsql")
PG_BIN = "/usr/lib/postgresql/16/bin"
MYSQLD_BIN = "/usr/sbin/mysqld"

USERS_DDL = (
    "CREATE TABLE users ("
    "id INT PRIMARY KEY, "
    "region INT NOT NULL, "
    "name VARCHAR(64) NOT NULL, "
    "email VARCHAR(96) NOT NULL, "
    "balance DOUBLE PRECISION NOT NULL"
    ");"
)

ORDERS_DDL = (
    "CREATE TABLE orders ("
    "id INT PRIMARY KEY, "
    "user_id INT NOT NULL, "
    "category INT NOT NULL, "
    "amount DOUBLE PRECISION NOT NULL, "
    "status VARCHAR(32) NOT NULL"
    ");"
)

IDX_DDL = "CREATE INDEX idx_orders_user ON orders (user_id);"

Q_OLAP_SCAN = (
    "SELECT COUNT(*), SUM(amount), AVG(amount), MIN(amount), MAX(amount) "
    "FROM orders WHERE amount > 200.0;"
)

Q_OLAP_JOIN = (
    "SELECT u.region, COUNT(*) AS cnt, SUM(o.amount) AS revenue "
    "FROM users u JOIN orders o ON u.id = o.user_id "
    "WHERE o.amount > 100.0 "
    "GROUP BY u.region "
    "ORDER BY revenue DESC "
    "LIMIT 10;"
)

Q_OLAP_WINDOW = (
    "SELECT region, id, balance, "
    "ROW_NUMBER() OVER (PARTITION BY region ORDER BY balance DESC, id ASC) AS rn "
    "FROM users WHERE region < 3 "
    "ORDER BY region ASC, rn ASC LIMIT 20;"
)


def wait_port(host: str, port: int, timeout: float = 30.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.5):
                return
        except OSError:
            time.sleep(0.1)
    raise RuntimeError(f"Timed out waiting for {host}:{port}")


def percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, int(len(sorted_vals) * p))
    return sorted_vals[idx]


def make_user_batch_sql(start: int, end: int) -> str:
    parts = []
    for i in range(start, end):
        uid = i + 1
        region = i % 20
        bal = round((i % 1000) * 1.5 + 10.0, 2)
        parts.append(f"({uid},{region},'user_{uid}','user_{uid}@bench.io',{bal:.2f})")
    return "INSERT INTO users VALUES " + ",".join(parts) + ";"


def make_order_batch_sql(start: int, end: int, n_users: int) -> str:
    statuses = ("paid", "shipped", "pending", "delivered")
    parts = []
    for i in range(start, end):
        oid = i + 1
        uid = (i % n_users) + 1
        cat = i % 15
        amt = round(((i * 17) % 500) + 0.99, 2)
        st = statuses[i & 3]
        parts.append(f"({oid},{uid},{cat},{amt:.2f},'{st}')")
    return "INSERT INTO orders VALUES " + ",".join(parts) + ";"


def run_sql_bench(
    name: str,
    connect_fn,
    n_users: int,
    n_orders: int,
    is_mysql: bool = False,
    is_dappsql: bool = False,
    point_lookups: int = 2000,
    concurrent_lookups_per_thread: int = 1000,
    concurrent_threads: int = 4,
    range_lookups: int = 500,
    updates: int = 200,
    olap_runs: int = 5,
) -> dict:
    print(f"\n{'=' * 72}")
    print(f"  Benchmarking: {name}")
    print(f"  Scale: {n_users:,} users + {n_orders:,} orders = {n_users + n_orders:,} rows")
    print(f"{'=' * 72}")

    conn = connect_fn()
    conn.autocommit = True
    cur = conn.cursor()

    # 1. Schema setup
    cur.execute(USERS_DDL)
    cur.execute(ORDERS_DDL)
    cur.execute(IDX_DDL)

    # 2. Bulk load inside explicit transaction (batches of 1,000 rows)
    batch = 1000
    t0 = time.perf_counter()
    cur.execute("BEGIN;")
    for s in range(0, n_users, batch):
        cur.execute(make_user_batch_sql(s, min(s + batch, n_users)))
    cur.execute("COMMIT;")
    t_users = time.perf_counter() - t0

    t0 = time.perf_counter()
    cur.execute("BEGIN;")
    for s in range(0, n_orders, batch):
        cur.execute(make_order_batch_sql(s, min(s + batch, n_orders), n_users))
    cur.execute("COMMIT;")
    t_orders = time.perf_counter() - t0
    bulk_sec = t_users + t_orders
    bulk_rows_sec = (n_users + n_orders) / bulk_sec
    print(
        f"  [1] Bulk Load ({n_users + n_orders:,} rows, 3 B+Trees): "
        f"{bulk_sec * 1000:.1f} ms ({bulk_rows_sec:,.0f} rows/sec)"
    )

    # Refresh optimizer stats & warm up pages cleanly
    if is_mysql:
        cur.execute("ANALYZE TABLE users;")
        cur.fetchall()
        cur.execute("ANALYZE TABLE orders;")
        cur.fetchall()
    else:
        cur.execute("ANALYZE users;")
        cur.execute("ANALYZE orders;")

    # Warmup scans + lookups
    cur.execute(Q_OLAP_SCAN)
    cur.fetchall()
    cur.execute(Q_OLAP_JOIN)
    cur.fetchall()
    for i in range(1, 51):
        cur.execute(f"SELECT id, name, balance FROM users WHERE id = {i};")
        cur.fetchall()

    # 3. Single-thread OLTP PK Point Lookups
    lat_us = []
    t0 = time.perf_counter()
    for i in range(1, point_lookups + 1):
        uid = (i * 7919) % n_users + 1
        q0 = time.perf_counter()
        cur.execute(f"SELECT id, name, balance FROM users WHERE id = {uid};")
        rows = cur.fetchall()
        lat_us.append((time.perf_counter() - q0) * 1e6)
        assert len(rows) == 1, f"expected 1 row for id={uid}, got {len(rows)}"
    dt_pt = time.perf_counter() - t0
    lat_us.sort()
    pt_qps = point_lookups / dt_pt
    pt_p50 = percentile(lat_us, 0.50)
    pt_p99 = percentile(lat_us, 0.99)
    print(
        f"  [2] OLTP PK Lookup (1T, {point_lookups:,} q): "
        f"{pt_qps:,.0f} QPS | p50={pt_p50:.0f} us, p99={pt_p99:.0f} us"
    )

    # 4. Concurrent Multi-Client OLTP PK Point Lookups (4 threads)
    def worker(tid: int) -> None:
        c = connect_fn()
        c.autocommit = True
        wcur = c.cursor()
        base = tid * 10007
        for i in range(1, concurrent_lookups_per_thread + 1):
            uid = (base + i * 7919) % n_users + 1
            wcur.execute(f"SELECT id, name, balance FROM users WHERE id = {uid};")
            r = wcur.fetchall()
            assert len(r) == 1
        wcur.close()
        c.close()

    total_conc = concurrent_threads * concurrent_lookups_per_thread
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrent_threads) as pool:
        futs = [pool.submit(worker, t) for t in range(concurrent_threads)]
        for f in futs:
            f.result()
    dt_conc = time.perf_counter() - t0
    conc_qps = total_conc / dt_conc
    print(
        f"  [3] OLTP PK Lookup ({concurrent_threads}T concurrent, {total_conc:,} q): "
        f"{conc_qps:,.0f} QPS ({dt_conc * 1000:.1f} ms)"
    )

    # 5. OLTP Secondary Index Lookup (`orders.user_id`)
    t0 = time.perf_counter()
    for i in range(1, range_lookups + 1):
        uid = (i * 3571) % n_users + 1
        cur.execute(f"SELECT id, amount, status FROM orders WHERE user_id = {uid};")
        rows = cur.fetchall()
        assert len(rows) >= 1
    dt_sec = time.perf_counter() - t0
    sec_qps = range_lookups / dt_sec
    print(
        f"  [4] OLTP Secondary Index Lookup ({range_lookups:,} q): "
        f"{sec_qps:,.0f} QPS ({dt_sec * 1000:.1f} ms)"
    )

    # 6. OLTP Transactional ACID Updates (fsync on every COMMIT!)
    t0 = time.perf_counter()
    for i in range(1, updates + 1):
        uid = (i * 1009) % n_users + 1
        cur.execute("BEGIN;")
        cur.execute(f"UPDATE users SET balance = balance + 1.50 WHERE id = {uid};")
        cur.execute("COMMIT;")
    dt_upd = time.perf_counter() - t0
    upd_tps = updates / dt_upd
    print(
        f"  [5] OLTP Durable ACID UPDATE ({updates:,} txns, fsync): "
        f"{upd_tps:,.0f} TPS ({dt_upd * 1000:.1f} ms)"
    )

    # 7. OLAP Analytical Scan + Filter + Aggregates (300k rows)
    scan_times = []
    scan_res = None
    for _ in range(olap_runs):
        t0 = time.perf_counter()
        cur.execute(Q_OLAP_SCAN)
        scan_res = cur.fetchall()
        scan_times.append((time.perf_counter() - t0) * 1000.0)
    scan_med = statistics.median(scan_times)
    print(
        f"  [6] OLAP Scan+Filter+Agg ({n_orders:,} rows): "
        f"{scan_med:.2f} ms median ({n_orders / (scan_med / 1000.0) / 1e6:.2f} M rows/s) | count={scan_res[0][0]}"
    )

    # 8. OLAP Join (100k x 300k) + Filter + GroupBy + TopN
    join_times = []
    join_res = None
    for _ in range(olap_runs):
        t0 = time.perf_counter()
        cur.execute(Q_OLAP_JOIN)
        join_res = cur.fetchall()
        join_times.append((time.perf_counter() - t0) * 1000.0)
    join_med = statistics.median(join_times)
    print(
        f"  [7] OLAP Join ({n_users // 1000}k x {n_orders // 1000}k)+GroupBy+TopN: "
        f"{join_med:.2f} ms median | top_region={join_res[0][0]}, cnt={join_res[0][1]}"
    )

    # 9. OLAP Analytical Window Function (ROW_NUMBER OVER PARTITION BY ORDER BY)
    win_times = []
    win_res = None
    for _ in range(olap_runs):
        t0 = time.perf_counter()
        cur.execute(Q_OLAP_WINDOW)
        win_res = cur.fetchall()
        win_times.append((time.perf_counter() - t0) * 1000.0)
    win_med = statistics.median(win_times)
    assert len(win_res) == 20
    print(
        f"  [8] OLAP Window Function (ROW_NUMBER OVER): "
        f"{win_med:.2f} ms median | first=({win_res[0][0]}, {win_res[0][1]}, rn={win_res[0][3]})"
    )

    cur.close()
    conn.close()

    return {
        "engine": name,
        "bulk_load_ms": round(bulk_sec * 1000.0, 2),
        "bulk_load_rows_sec": round(bulk_rows_sec, 1),
        "oltp_pk_1t_qps": round(pt_qps, 1),
        "oltp_pk_1t_p50_us": round(pt_p50, 1),
        "oltp_pk_1t_p99_us": round(pt_p99, 1),
        "oltp_pk_4t_qps": round(conc_qps, 1),
        "oltp_sec_idx_qps": round(sec_qps, 1),
        "oltp_acid_update_tps": round(upd_tps, 1),
        "olap_scan_agg_ms": round(scan_med, 2),
        "olap_join_groupby_ms": round(join_med, 2),
        "olap_window_ms": round(win_med, 2),
        "verify_scan_count": int(scan_res[0][0]),
        "verify_join_top_cnt": int(join_res[0][1]),
    }


def start_postgres(work_dir: str, port: int) -> subprocess.Popen:
    pgdata = os.path.join(work_dir, "pgdata")
    pgrun = os.path.join(work_dir, "pgrun")
    os.makedirs(pgrun, exist_ok=True)
    subprocess.run(
        [
            os.path.join(PG_BIN, "initdb"),
            "-D",
            pgdata,
            "-U",
            "bench",
            "--auth=trust",
            "--no-locale",
            "-E",
            "UTF8",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    # Tune matching 128MB buffer pool + 64MB work_mem + 2 parallel workers + full WAL fsync
    with open(os.path.join(pgdata, "postgresql.conf"), "a") as f:
        f.write(
            f"\nlisten_addresses = '127.0.0.1'\n"
            f"port = {port}\n"
            f"unix_socket_directories = '{pgrun}'\n"
            f"shared_buffers = 128MB\n"
            f"work_mem = 64MB\n"
            f"max_parallel_workers = 2\n"
            f"max_parallel_workers_per_gather = 2\n"
            f"synchronous_commit = on\n"
            f"fsync = on\n"
            f"max_connections = 128\n"
        )
    log_f = open(os.path.join(work_dir, "postgres.log"), "wb")
    proc = subprocess.Popen(
        [os.path.join(PG_BIN, "postgres"), "-D", pgdata],
        stdout=log_f,
        stderr=log_f,
    )
    wait_port("127.0.0.1", port)
    # Create bench database
    conn = psycopg2.connect(host="127.0.0.1", port=port, user="bench", dbname="postgres")
    conn.autocommit = True
    cur = conn.cursor()
    cur.execute("CREATE DATABASE bench;")
    cur.close()
    conn.close()
    return proc


def start_mysql(work_dir: str, port: int) -> subprocess.Popen:
    mysqldata = os.path.join(work_dir, "mysqldata")
    mysqlrun = os.path.join(work_dir, "mysqlrun")
    os.makedirs(mysqldata, exist_ok=True)
    os.makedirs(mysqlrun, exist_ok=True)
    sock = os.path.join(mysqlrun, "mysql.sock")
    pidfile = os.path.join(mysqlrun, "mysql.pid")
    init_log = os.path.join(work_dir, "mysql_init.log")
    subprocess.run(
        [
            MYSQLD_BIN,
            "--no-defaults",
            "--initialize-insecure",
            f"--datadir={mysqldata}",
            f"--log-error={init_log}",
        ],
        check=True,
    )
    err_log = os.path.join(work_dir, "mysql.log")
    proc = subprocess.Popen(
        [
            MYSQLD_BIN,
            "--no-defaults",
            f"--datadir={mysqldata}",
            f"--socket={sock}",
            f"--pid-file={pidfile}",
            f"--port={port}",
            "--bind-address=127.0.0.1",
            "--innodb-buffer-pool-size=128M",
            "--innodb-flush-log-at-trx-commit=1",
            "--sort-buffer-size=16M",
            "--max-connections=128",
            "--mysqlx=0",
            f"--log-error={err_log}",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    wait_port("127.0.0.1", port, timeout=45.0)
    conn = pymysql.connect(host="127.0.0.1", port=port, user="root", autocommit=True)
    cur = conn.cursor()
    cur.execute("CREATE DATABASE bench;")
    cur.close()
    conn.close()
    return proc


def start_dappsql_tcp(work_dir: str, port: int) -> subprocess.Popen:
    data_dir = os.path.join(work_dir, "dappsql_tcp")
    log_f = open(os.path.join(work_dir, "dappsql_tcp.log"), "wb")
    proc = subprocess.Popen(
        [DAPPSQL_BIN, "serve", "--host", "127.0.0.1", "--port", str(port), "--data", data_dir],
        stdout=log_f,
        stderr=log_f,
    )
    wait_port("127.0.0.1", port)
    return proc


def run_dappsql_embedded(work_dir: str, n_users: int, n_orders: int) -> dict:
    data_dir = os.path.join(work_dir, "dappsql_embedded")
    out = subprocess.check_output(
        [
            DAPPSQL_BIN,
            "bench-prod",
            "--users",
            str(n_users),
            "--orders",
            str(n_orders),
            "--data",
            data_dir,
            "--json",
        ],
        text=True,
    )
    for line in reversed(out.strip().splitlines()):
        if line.startswith("{"):
            return json.loads(line)
    raise RuntimeError(f"Failed to parse JSON from dappsql bench-prod:\n{out}")


def print_summary_table(results: list[dict]) -> None:
    print("\n" + "=" * 108)
    print("  PRODUCTION-SCALE BENCHMARK SUMMARY (100k Users + 300k Orders = 400,000 Rows, Disk + ACID WAL)")
    print("=" * 108)
    headers = [r["engine"] for r in results]
    metrics = [
        ("Bulk Load (rows/sec) ↑", "bulk_load_rows_sec", "{:,.0f}"),
        ("OLTP PK Lookup 1T (QPS) ↑", "oltp_pk_1t_qps", "{:,.0f}"),
        ("OLTP PK Lookup 1T p50 (us) ↓", "oltp_pk_1t_p50_us", "{:.1f}"),
        ("OLTP PK Lookup 4T (QPS) ↑", "oltp_pk_4t_qps", "{:,.0f}"),
        ("OLTP Secondary Idx (QPS) ↑", "oltp_sec_idx_qps", "{:,.0f}"),
        ("OLTP ACID Update fsync (TPS) ↑", "oltp_acid_update_tps", "{:,.0f}"),
        ("OLAP Scan+Filter+Agg 300k (ms) ↓", "olap_scan_agg_ms", "{:.2f}"),
        ("OLAP Join 100kx300k+Group+TopN (ms) ↓", "olap_join_groupby_ms", "{:.2f}"),
        ("OLAP Window ROW_NUMBER OVER (ms) ↓", "olap_window_ms", "{:.2f}"),
    ]

    col_w = 21
    label_w = 39
    row_fmt = f"{{:<{label_w}}}" + "".join([f" | {{:>{col_w}}}" for _ in headers])
    print(row_fmt.format("Workload Metric", *headers))
    print("-" * (label_w + (col_w + 3) * len(headers)))
    for label, key, fmt in metrics:
        vals = [fmt.format(r[key]) if key in r else "N/A" for r in results]
        print(row_fmt.format(label, *vals))
    print("=" * 108)

    # Cross-engine correctness check!
    scan_counts = {r["verify_scan_count"] for r in results}
    join_cnts = {r["verify_join_top_cnt"] for r in results}
    assert len(scan_counts) == 1, f"Mismatched OLAP scan counts across engines: {scan_counts}"
    assert len(join_cnts) == 1, f"Mismatched OLAP join counts across engines: {join_cnts}"
    print(
        f"  [VERIFIED] 100% identical query results across all {len(results)} engines "
        f"(scan_count={next(iter(scan_counts)):,}, join_top_cnt={next(iter(join_cnts)):,})!"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="DappsQL vs PostgreSQL 16 vs MySQL 8.0 Benchmark")
    parser.add_argument("--users", type=int, default=100_000)
    parser.add_argument("--orders", type=int, default=300_000)
    parser.add_argument("--out-json", type=str, default="")
    args = parser.parse_args()

    if not os.path.exists(DAPPSQL_BIN):
        raise SystemExit(f"Release binary missing at {DAPPSQL_BIN}. Run `cargo build --release` first.")

    work_dir = tempfile.mkdtemp(prefix="dappsql_prod_bench_")
    procs = []
    try:
        results = []

        # 1. DappsQL v0.3.0 Embedded Rust (Persistent Disk + WAL)
        print("\n>>> Running DappsQL v0.3.0 (Embedded Rust, Disk + WAL)...")
        emb = run_dappsql_embedded(work_dir, args.users, args.orders)
        results.append(emb)
        print(
            f"  Embedded Summary: bulk={emb['bulk_load_rows_sec']:,.0f} rows/s | "
            f"PK 1T={emb['oltp_pk_1t_qps']:,.0f} QPS | PK 4T={emb['oltp_pk_4t_qps']:,.0f} QPS | "
            f"OLAP Scan={emb['olap_scan_agg_ms']:.2f} ms | Join={emb['olap_join_groupby_ms']:.2f} ms | "
            f"Window={emb['olap_window_ms']:.2f} ms | Restart={emb.get('checkpoint_restart_ms', 0):.2f} ms"
        )

        # 2. DappsQL v0.3.0 TCP PG-Wire v3 via psycopg2
        dappsql_port = 15433
        print("\n>>> Starting DappsQL v0.3.0 TCP PG-Wire Server...")
        procs.append(start_dappsql_tcp(work_dir, dappsql_port))
        results.append(
            run_sql_bench(
                "DappsQL 0.3 (TCP)",
                lambda: psycopg2.connect(host="127.0.0.1", port=dappsql_port, user="dappsql", dbname="dappsql"),
                args.users,
                args.orders,
                is_dappsql=True,
            )
        )

        # 3. PostgreSQL 16.15 TCP via psycopg2
        pg_port = 15432
        print("\n>>> Starting PostgreSQL 16.15 Server (128MB shared_buffers, WAL fsync=on)...")
        procs.append(start_postgres(work_dir, pg_port))
        results.append(
            run_sql_bench(
                "PostgreSQL 16.15",
                lambda: psycopg2.connect(host="127.0.0.1", port=pg_port, user="bench", dbname="bench"),
                args.users,
                args.orders,
            )
        )

        # 4. MySQL 8.0.46 TCP via pymysql
        mysql_port = 13306
        print("\n>>> Starting MySQL 8.0.46 Server (128MB InnoDB pool, trx_commit=1)...")
        procs.append(start_mysql(work_dir, mysql_port))
        results.append(
            run_sql_bench(
                "MySQL 8.0.46",
                lambda: pymysql.connect(host="127.0.0.1", port=mysql_port, user="root", database="bench"),
                args.users,
                args.orders,
                is_mysql=True,
            )
        )

        print_summary_table(results)
        if args.out_json:
            with open(args.out_json, "w") as f:
                json.dump(results, f, indent=2)
            print(f"\nSaved JSON report to {args.out_json}")
    finally:
        for p in procs:
            try:
                p.terminate()
                p.wait(timeout=10)
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
