use std::{
    env,
    io::{self, BufRead, Write},
    time::Instant,
};

use dappsql::{Database, DatabaseConfig, PgWireServer, checksum::crc32c};

fn main() {
    let args: Vec<String> = env::args().collect();
    let cmd = args.get(1).map(String::as_str).unwrap_or("repl");

    match cmd {
        "repl" => run_repl(&args[2..]),
        "serve" => run_serve(&args[2..]),
        "exec" => run_exec(&args[2..]),
        "bench" => run_benchmarks(),
        "bench-prod" => run_prod_benchmark(&args[2..]),
        "-h" | "--help" | "help" => print_usage(),
        other => {
            eprintln!("Unknown command '{}'", other);
            print_usage();
            std::process::exit(1);
        }
    }
}

fn print_usage() {
    println!("DappsQL 0.3.0 — High-Performance Rust Relational Database Engine");
    println!();
    println!("USAGE:");
    println!("  dappsql repl [--data <dir>]");
    println!("  dappsql serve [--host 127.0.0.1] [--port 5432] [--data <dir>]");
    println!("  dappsql exec \"<sql>\" [--data <dir>]");
    println!("  dappsql bench");
    println!("  dappsql bench-prod [--users 100000] [--orders 300000] [--data <dir>] [--json]");
}

fn parse_flag<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.windows(2)
        .find(|w| w[0] == name)
        .map(|w| w[1].as_str())
}

fn open_db(args: &[String]) -> Database {
    let config = DatabaseConfig::default();
    if let Some(dir) = parse_flag(args, "--data") {
        Database::open(dir, config).unwrap_or_else(|e| {
            eprintln!("Failed to open database at '{}': {}", dir, e);
            std::process::exit(1);
        })
    } else {
        Database::open_in_memory_with_config(config).unwrap()
    }
}

fn run_repl(args: &[String]) {
    let db = open_db(args);
    let mut session = db.new_session();
    let mut show_timing = true;

    println!("DappsQL 0.3.0 (Rust Vectorized MVCC + ARIES Engine)");
    println!("Type SQL statements ending with ';', or \\dt, \\timing, \\q to quit.");

    let stdin = io::stdin();
    let mut stdout = io::stdout();
    let mut buffer = String::new();

    loop {
        let prompt = if buffer.is_empty() {
            if session.in_transaction() {
                "dappsql*=# "
            } else {
                "dappsql=# "
            }
        } else {
            "dappsql-# "
        };
        print!("{}", prompt);
        let _ = stdout.flush();

        let mut line = String::new();
        match stdin.lock().read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {}
            Err(e) => {
                eprintln!("Read error: {}", e);
                break;
            }
        }
        let trimmed = line.trim();
        if buffer.is_empty() && trimmed.starts_with('\\') {
            match trimmed {
                "\\q" | "\\quit" => break,
                "\\dt" => match session.execute_one("SHOW TABLES;") {
                    Ok(res) => print!("{}", res.format_table()),
                    Err(e) => eprintln!("ERROR: {}", e),
                },
                "\\timing" => {
                    show_timing = !show_timing;
                    println!("Timing is {}.", if show_timing { "on" } else { "off" });
                }
                cmd if cmd.starts_with("\\d ") => {
                    let tbl = cmd[3..].trim();
                    match session.execute_one(&format!("DESCRIBE {};", tbl)) {
                        Ok(res) => print!("{}", res.format_table()),
                        Err(e) => eprintln!("ERROR: {}", e),
                    }
                }
                _ => println!(
                    "Commands: \\dt (tables), \\d <table> (describe), \\timing, \\q (quit)"
                ),
            }
            continue;
        }

        buffer.push_str(&line);
        if buffer.trim().ends_with(';') {
            let sql = std::mem::take(&mut buffer);
            let start = Instant::now();
            match session.execute(&sql) {
                Ok(results) => {
                    for res in results {
                        print!("{}", res.format_table());
                        if !matches!(res, dappsql::QueryResult::Rows { .. }) {
                            println!();
                        }
                    }
                    if show_timing {
                        println!("Time: {:.3} ms", start.elapsed().as_secs_f64() * 1000.0);
                    }
                }
                Err(e) => eprintln!("ERROR: {}", e),
            }
        }
    }
}

fn run_serve(args: &[String]) {
    let host = parse_flag(args, "--host").unwrap_or("127.0.0.1");
    let port = parse_flag(args, "--port").unwrap_or("5432");
    let addr = format!("{}:{}", host, port);
    let db = open_db(args);
    let server = PgWireServer::bind(&addr, db, 128).unwrap_or_else(|e| {
        eprintln!("Failed to bind {}: {}", addr, e);
        std::process::exit(1);
    });
    println!(
        "DappsQL 0.3.0 PostgreSQL-wire server listening on {}",
        server.local_addr()
    );
    if let Err(e) = server.serve() {
        eprintln!("Server error: {}", e);
        std::process::exit(1);
    }
}

fn run_exec(args: &[String]) {
    let Some(sql) = args.first() else {
        eprintln!("Usage: dappsql exec \"<sql>\" [--data <dir>]");
        std::process::exit(1);
    };
    let db = open_db(&args[1..]);
    let start = Instant::now();
    match db.execute(sql) {
        Ok(results) => {
            for res in results {
                print!("{}", res.format_table());
                if !matches!(res, dappsql::QueryResult::Rows { .. }) {
                    println!();
                }
            }
            eprintln!("Time: {:.3} ms", start.elapsed().as_secs_f64() * 1000.0);
        }
        Err(e) => {
            eprintln!("ERROR: {}", e);
            std::process::exit(1);
        }
    }
}

fn run_benchmarks() {
    println!("==================================================================");
    println!("  DappsQL 0.3.0 Performance Benchmark Suite (Rust Vectorized)");
    println!("==================================================================");

    // 1. Hardware CRC32C Throughput
    let page_buf = vec![0xA5u8; 8192];
    let iters = 100_000u64;
    let t0 = Instant::now();
    let mut acc = 0u32;
    for _ in 0..iters {
        acc ^= crc32c(&page_buf);
    }
    let dt = t0.elapsed().as_secs_f64();
    let gb_s = (iters as f64 * 8192.0) / (1024.0 * 1024.0 * 1024.0) / dt;
    println!(
        "[1] CRC32C (8KiB pages x {}): {:.2} ms  => {:.2} GB/s (check=0x{:08x})",
        iters,
        dt * 1000.0,
        gb_s,
        acc
    );

    // 2. Bulk Insert 50,000 rows into indexed table (in-memory MVCC + SlottedPage + B+Tree)
    let db = Database::open_in_memory().unwrap();
    db.execute(
        "CREATE TABLE users (id INT PRIMARY KEY, region INT NOT NULL, name TEXT NOT NULL, balance DOUBLE NOT NULL);
         CREATE TABLE orders (id INT PRIMARY KEY, user_id INT NOT NULL, amount DOUBLE NOT NULL);
         CREATE INDEX idx_orders_user ON orders (user_id);",
    )
    .unwrap();

    let n_users = 20_000;
    let t0 = Instant::now();
    let mut sess = db.new_session();
    sess.execute("BEGIN;").unwrap();
    for chunk_start in (0..n_users).step_by(500) {
        let mut sql = String::from("INSERT INTO users VALUES ");
        for i in chunk_start..(chunk_start + 500).min(n_users) {
            if i > chunk_start {
                sql.push(',');
            }
            sql.push_str(&format!(
                "({}, {}, 'user_{}', {:.2})",
                i + 1,
                i % 10,
                i + 1,
                (i % 1000) as f64 * 1.5
            ));
        }
        sql.push(';');
        sess.execute(&sql).unwrap();
    }
    sess.execute("COMMIT;").unwrap();
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "[2] Bulk INSERT {} indexed rows (MVCC + SlottedPage + PK B+Tree): {:.2} ms  => {:.0} rows/sec",
        n_users,
        dt * 1000.0,
        n_users as f64 / dt
    );

    let n_orders = 50_000;
    let t0 = Instant::now();
    sess.execute("BEGIN;").unwrap();
    for chunk_start in (0..n_orders).step_by(500) {
        let mut sql = String::from("INSERT INTO orders VALUES ");
        for i in chunk_start..(chunk_start + 500).min(n_orders) {
            if i > chunk_start {
                sql.push(',');
            }
            sql.push_str(&format!(
                "({}, {}, {:.2})",
                i + 1,
                (i % n_users) + 1,
                ((i * 17) % 500) as f64 + 0.99
            ));
        }
        sql.push(';');
        sess.execute(&sql).unwrap();
    }
    sess.execute("COMMIT;").unwrap();
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "[3] Bulk INSERT {} orders (PK + Secondary B+Tree): {:.2} ms  => {:.0} rows/sec",
        n_orders,
        dt * 1000.0,
        n_orders as f64 / dt
    );

    // 3. OLTP Point Lookup via B+Tree IndexScan (10,000 queries)
    let lookups = 5_000;
    let t0 = Instant::now();
    for i in 1..=lookups {
        let id = (i * 7) % n_users + 1;
        let res = sess
            .execute_one(&format!(
                "SELECT id, name, balance FROM users WHERE id = {};",
                id
            ))
            .unwrap();
        assert_eq!(res.into_rows().unwrap().len(), 1);
    }
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "[4] OLTP B+Tree Index Point Lookups ({} queries): {:.2} ms  => {:.0} QPS ({:.1} us/query)",
        lookups,
        dt * 1000.0,
        lookups as f64 / dt,
        (dt * 1_000_000.0) / lookups as f64
    );

    // 4. OLAP Vectorized Scan + Filter + Global Aggregate over 50,000 orders
    let t0 = Instant::now();
    let res = sess
        .execute_one("SELECT COUNT(*), SUM(amount), AVG(amount) FROM orders WHERE amount > 200.0;")
        .unwrap();
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "[5] OLAP Vectorized Scan + Filter + Aggregate (50k rows): {:.2} ms  => {:.2} M rows/sec",
        dt * 1000.0,
        (n_orders as f64 / dt) / 1_000_000.0
    );
    print!("    Result: {}", res.format_table().replace('\n', " | "));
    println!();

    // 5. FxHash Join + Group By + Top-N (20k users JOIN 50k orders)
    let t0 = Instant::now();
    let res = sess
        .execute_one(
            "SELECT u.region, COUNT(*) AS cnt, SUM(o.amount) AS revenue \
             FROM users u JOIN orders o ON u.id = o.user_id \
             WHERE o.amount > 100.0 \
             GROUP BY u.region \
             ORDER BY revenue DESC \
             LIMIT 5;",
        )
        .unwrap();
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "[6] FxHashJoin (20k x 50k) + Filter + GroupBy + TopN(5): {:.2} ms",
        dt * 1000.0
    );
    println!("{}", res.format_table());

    // 6. B+Tree 20,000 random deletions benchmark
    let t0 = Instant::now();
    let mut tree = dappsql::index::BPlusTree::<i64, u64>::new(64).unwrap();
    let pairs: Vec<(i64, u64)> = (0..50_000).map(|i| (i, i as u64)).collect();
    tree.bulk_load(&pairs);
    for i in 0..20_000 {
        let k = (i * 7919) % 50_000;
        tree.delete(&k, None);
    }
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "[7] B+Tree bulk_load(50k) + 20k O(log N) deletes: {:.2} ms (remaining={})",
        dt * 1000.0,
        tree.len()
    );
    println!("==================================================================");
}

fn run_prod_benchmark(args: &[String]) {
    let n_users: usize = parse_flag(args, "--users")
        .and_then(|s| s.parse().ok())
        .unwrap_or(100_000);
    let n_orders: usize = parse_flag(args, "--orders")
        .and_then(|s| s.parse().ok())
        .unwrap_or(300_000);
    let json_mode = args.iter().any(|a| a == "--json");
    let data_dir = parse_flag(args, "--data").map(str::to_string);

    let cfg = DatabaseConfig::default();
    let db = match &data_dir {
        Some(dir) => Database::open(dir, cfg.clone()).expect("open persistent db"),
        None => Database::open_in_memory_with_config(cfg.clone()).expect("open in-memory db"),
    };

    let mut sess = db.new_session();
    sess.execute(
        "CREATE TABLE users (id INT PRIMARY KEY, region INT NOT NULL, name VARCHAR(64) NOT NULL, email VARCHAR(96) NOT NULL, balance DOUBLE PRECISION NOT NULL);
         CREATE TABLE orders (id INT PRIMARY KEY, user_id INT NOT NULL, category INT NOT NULL, amount DOUBLE PRECISION NOT NULL, status VARCHAR(32) NOT NULL);
         CREATE INDEX idx_orders_user ON orders (user_id);",
    )
    .unwrap();

    // 1. Bulk Load (100k users + 300k orders = 400k rows inside transaction, 1k batches)
    let batch = 1_000usize;
    let t_bulk = Instant::now();
    sess.execute("BEGIN;").unwrap();
    for s in (0..n_users).step_by(batch) {
        let end = (s + batch).min(n_users);
        let mut sql = String::with_capacity(batch * 64);
        sql.push_str("INSERT INTO users VALUES ");
        for i in s..end {
            if i > s {
                sql.push(',');
            }
            let uid = i + 1;
            let region = i % 20;
            let bal = (i % 1000) as f64 * 1.5 + 10.0;
            use std::fmt::Write;
            let _ = write!(
                sql,
                "({},{},'user_{}','user_{}@bench.io',{:.2})",
                uid, region, uid, uid, bal
            );
        }
        sql.push(';');
        sess.execute(&sql).unwrap();
    }
    sess.execute("COMMIT;").unwrap();

    let statuses = ["paid", "shipped", "pending", "delivered"];
    sess.execute("BEGIN;").unwrap();
    for s in (0..n_orders).step_by(batch) {
        let end = (s + batch).min(n_orders);
        let mut sql = String::with_capacity(batch * 48);
        sql.push_str("INSERT INTO orders VALUES ");
        for i in s..end {
            if i > s {
                sql.push(',');
            }
            let oid = i + 1;
            let uid = (i % n_users) + 1;
            let cat = i % 15;
            let amt = ((i * 17) % 500) as f64 + 0.99;
            let st = statuses[i & 3];
            use std::fmt::Write;
            let _ = write!(sql, "({},{},{},{:.2},'{}')", oid, uid, cat, amt, st);
        }
        sql.push(';');
        sess.execute(&sql).unwrap();
    }
    sess.execute("COMMIT;").unwrap();
    let bulk_sec = t_bulk.elapsed().as_secs_f64();
    let bulk_rows_sec = (n_users + n_orders) as f64 / bulk_sec;

    sess.execute("ANALYZE users; ANALYZE orders;").unwrap();

    let q_scan = "SELECT COUNT(*), SUM(amount), AVG(amount), MIN(amount), MAX(amount) FROM orders WHERE amount > 200.0;";
    let q_join = "SELECT u.region, COUNT(*) AS cnt, SUM(o.amount) AS revenue FROM users u JOIN orders o ON u.id = o.user_id WHERE o.amount > 100.0 GROUP BY u.region ORDER BY revenue DESC LIMIT 10;";
    let q_win = "SELECT region, id, balance, ROW_NUMBER() OVER (PARTITION BY region ORDER BY balance DESC, id ASC) AS rn FROM users WHERE region < 3 ORDER BY region ASC, rn ASC LIMIT 20;";

    // Warmup
    let _ = sess.execute_one(q_scan).unwrap();
    let _ = sess.execute_one(q_join).unwrap();
    for i in 1..=50 {
        let _ = sess
            .execute_one(&format!(
                "SELECT id, name, balance FROM users WHERE id = {};",
                i
            ))
            .unwrap();
    }

    // 2. OLTP PK Point Lookup (1 thread, 2,000 queries)
    let point_lookups = 2_000usize;
    let mut lat_us = Vec::with_capacity(point_lookups);
    let t0 = Instant::now();
    for i in 1..=point_lookups {
        let uid = (i * 7919) % n_users + 1;
        let q0 = Instant::now();
        let rows = sess
            .execute_one(&format!(
                "SELECT id, name, balance FROM users WHERE id = {};",
                uid
            ))
            .unwrap()
            .into_rows()
            .unwrap();
        lat_us.push(q0.elapsed().as_secs_f64() * 1e6);
        assert_eq!(rows.len(), 1);
    }
    let dt_pt = t0.elapsed().as_secs_f64();
    lat_us.sort_by(|a, b| a.total_cmp(b));
    let pt_qps = point_lookups as f64 / dt_pt;
    let pt_p50 = lat_us[lat_us.len() / 2];
    let pt_p99 = lat_us[(lat_us.len() * 99) / 100];

    // 3. Concurrent Multi-Client OLTP PK Lookups (4 threads x 1,000 queries)
    let conc_threads = 4usize;
    let conc_per = 1_000usize;
    let t0 = Instant::now();
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(conc_threads);
        for tid in 0..conc_threads {
            let db_ref = &db;
            handles.push(scope.spawn(move || {
                let mut ws = db_ref.new_session();
                let base = tid * 10_007;
                for i in 1..=conc_per {
                    let uid = (base + i * 7919) % n_users + 1;
                    let r = ws
                        .execute_one(&format!(
                            "SELECT id, name, balance FROM users WHERE id = {};",
                            uid
                        ))
                        .unwrap()
                        .into_rows()
                        .unwrap();
                    assert_eq!(r.len(), 1);
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    });
    let dt_conc = t0.elapsed().as_secs_f64();
    let conc_qps = (conc_threads * conc_per) as f64 / dt_conc;

    // 4. Secondary Index Lookup (500 queries)
    let range_lookups = 500usize;
    let t0 = Instant::now();
    for i in 1..=range_lookups {
        let uid = (i * 3571) % n_users + 1;
        let rows = sess
            .execute_one(&format!(
                "SELECT id, amount, status FROM orders WHERE user_id = {};",
                uid
            ))
            .unwrap()
            .into_rows()
            .unwrap();
        assert!(!rows.is_empty());
    }
    let sec_qps = range_lookups as f64 / t0.elapsed().as_secs_f64();

    // 5. OLTP Durable ACID Updates (200 committed txns with WAL fsync)
    let updates = 200usize;
    let t0 = Instant::now();
    for i in 1..=updates {
        let uid = (i * 1009) % n_users + 1;
        sess.execute("BEGIN;").unwrap();
        sess.execute(&format!(
            "UPDATE users SET balance = balance + 1.50 WHERE id = {};",
            uid
        ))
        .unwrap();
        sess.execute("COMMIT;").unwrap();
    }
    let upd_tps = updates as f64 / t0.elapsed().as_secs_f64();

    // 6. OLAP Scan + Filter + Agg (median of 5)
    let mut scan_ms = Vec::new();
    let mut scan_cnt = 0i64;
    for _ in 0..5 {
        let t0 = Instant::now();
        let rows = sess.execute_one(q_scan).unwrap().into_rows().unwrap();
        scan_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        scan_cnt = rows[0][0].as_i64().unwrap();
    }
    scan_ms.sort_by(|a, b| a.total_cmp(b));
    let scan_med = scan_ms[scan_ms.len() / 2];

    // 7. OLAP Join 100k x 300k + GroupBy + TopN (median of 5)
    let mut join_ms = Vec::new();
    let mut join_top_cnt = 0i64;
    for _ in 0..5 {
        let t0 = Instant::now();
        let rows = sess.execute_one(q_join).unwrap().into_rows().unwrap();
        join_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        join_top_cnt = rows[0][1].as_i64().unwrap();
    }
    join_ms.sort_by(|a, b| a.total_cmp(b));
    let join_med = join_ms[join_ms.len() / 2];

    // 8. OLAP Analytical Window Function (median of 5)
    let mut win_ms = Vec::new();
    for _ in 0..5 {
        let t0 = Instant::now();
        let rows = sess.execute_one(q_win).unwrap().into_rows().unwrap();
        win_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        assert_eq!(rows.len(), 20);
    }
    win_ms.sort_by(|a, b| a.total_cmp(b));
    let win_med = win_ms[win_ms.len() / 2];

    // 9. Clean Checkpoint & Cold Restart (Persistent B+Tree `.idx` reload!)
    let restart_ms = if let Some(dir) = &data_dir {
        sess.execute("CHECKPOINT;").unwrap();
        drop(sess);
        drop(db);
        let t0 = Instant::now();
        let reopened = Database::open(dir, cfg).unwrap();
        let check = reopened
            .execute_one("SELECT id, name FROM users WHERE id = 42;")
            .unwrap()
            .into_rows()
            .unwrap();
        assert_eq!(check.len(), 1);
        t0.elapsed().as_secs_f64() * 1000.0
    } else {
        0.0
    };

    if json_mode {
        println!(
            "{{\"engine\":\"DappsQL 0.3 (Embed)\",\"bulk_load_ms\":{:.2},\"bulk_load_rows_sec\":{:.1},\"oltp_pk_1t_qps\":{:.1},\"oltp_pk_1t_p50_us\":{:.1},\"oltp_pk_1t_p99_us\":{:.1},\"oltp_pk_4t_qps\":{:.1},\"oltp_sec_idx_qps\":{:.1},\"oltp_acid_update_tps\":{:.1},\"olap_scan_agg_ms\":{:.2},\"olap_join_groupby_ms\":{:.2},\"olap_window_ms\":{:.2},\"checkpoint_restart_ms\":{:.2},\"verify_scan_count\":{},\"verify_join_top_cnt\":{}}}",
            bulk_sec * 1000.0,
            bulk_rows_sec,
            pt_qps,
            pt_p50,
            pt_p99,
            conc_qps,
            sec_qps,
            upd_tps,
            scan_med,
            join_med,
            win_med,
            restart_ms,
            scan_cnt,
            join_top_cnt
        );
    } else {
        println!(
            "DappsQL 0.3 (Embed): bulk={:.0} rows/s | PK 1T={:.0} QPS (p50={:.1}us) | PK 4T={:.0} QPS | SecIdx={:.0} QPS | Upd={:.0} TPS | Scan={:.2}ms | Join={:.2}ms | Win={:.2}ms | Restart={:.2}ms",
            bulk_rows_sec,
            pt_qps,
            pt_p50,
            conc_qps,
            sec_qps,
            upd_tps,
            scan_med,
            join_med,
            win_med,
            restart_ms
        );
    }
}
