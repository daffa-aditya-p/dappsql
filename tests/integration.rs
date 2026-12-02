use std::{
    io::{Read, Write},
    net::TcpStream,
    thread,
    time::{SystemTime, UNIX_EPOCH},
};

use dappsql::{Database, DatabaseConfig, ErrorCode, PgWireServer, QueryResult, ScalarValue};

fn temp_dir(prefix: &str) -> std::path::PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT_ID: AtomicU64 = AtomicU64::new(1);
    let seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!(
        "dappsql_it_{}_{}_{}_{}",
        prefix,
        std::process::id(),
        seq,
        stamp
    ))
}

#[test]
fn sql_arithmetic_precedence_3vl_nulls_and_utf8() {
    let db = Database::open_in_memory().unwrap();

    // Operator precedence & left-associativity (fixes old parser bug!)
    let rows = db
        .execute_one("SELECT 2 * 3 + 4, 10 - 3 - 2, 20 / 4 / 2, (2 + 3) * 4;")
        .unwrap()
        .into_rows()
        .unwrap();
    assert_eq!(
        rows[0],
        vec![
            ScalarValue::Int32(10),
            ScalarValue::Int32(5),
            ScalarValue::Int32(2),
            ScalarValue::Int32(20),
        ]
    );

    // SQL 3-valued NULL logic
    let rows = db
        .execute_one(
            "SELECT \
                NULL AND FALSE, \
                NULL OR TRUE, \
                NOT NULL, \
                NULL IS NULL, \
                NULL IS NOT NULL, \
                COALESCE(NULL, NULL, 'fallback'), \
                NULLIF(5, 5), \
                NULLIF(5, 6);",
        )
        .unwrap()
        .into_rows()
        .unwrap();
    assert_eq!(
        rows[0],
        vec![
            ScalarValue::Bool(false),
            ScalarValue::Bool(true),
            ScalarValue::Null,
            ScalarValue::Bool(true),
            ScalarValue::Bool(false),
            ScalarValue::Text("fallback".to_string()),
            ScalarValue::Null,
            ScalarValue::Int32(5),
        ]
    );

    // Division by zero returns clean structured SQLSTATE 22012 error (no panic!)
    let err = db.execute_one("SELECT 10 / 0;").unwrap_err();
    assert_eq!(err.error_code, ErrorCode::DivisionByZero);
    assert_eq!(err.sqlstate(), "22012");

    // UTF-8 strings + CASE + CAST + Vector distance operators
    let rows = db
        .execute_one(
            "SELECT 'halo 🚀 café', \
                    LENGTH('café'), \
                    CASE WHEN 10 > 5 THEN CAST(42 AS TEXT) ELSE 'no' END, \
                    [0.0, 3.0] <-> [4.0, 0.0];",
        )
        .unwrap()
        .into_rows()
        .unwrap();
    assert_eq!(rows[0][0], ScalarValue::Text("halo 🚀 café".to_string()));
    assert_eq!(rows[0][1], ScalarValue::Int64(4));
    assert_eq!(rows[0][2], ScalarValue::Text("42".to_string()));
    assert_eq!(rows[0][3], ScalarValue::Float64(5.0));
}

#[test]
fn joins_sorting_aggregates_ctes_subqueries_and_set_ops() {
    let db = Database::open_in_memory().unwrap();
    db.execute(
        "CREATE TABLE users (id INT PRIMARY KEY, name TEXT NOT NULL);
         CREATE TABLE orders (id INT PRIMARY KEY, user_id INT, total DOUBLE NOT NULL);
         INSERT INTO users VALUES (1, 'Ada'), (2, 'Linus'), (3, 'Grace');
         INSERT INTO orders VALUES (10, 1, 50.0), (11, 1, 70.0), (12, 2, 5.0), (13, NULL, 99.0);",
    )
    .unwrap();

    // Verify exact DESC sort order on query-trace query (old engine silently failed to sort!)
    let rows = db
        .execute_one(
            "SELECT u.id, o.total \
             FROM users u JOIN orders o ON u.id = o.user_id \
             WHERE o.total > 10 \
             ORDER BY o.total DESC \
             LIMIT 2;",
        )
        .unwrap()
        .into_rows()
        .unwrap();
    assert_eq!(
        rows,
        vec![
            vec![ScalarValue::Int32(1), ScalarValue::Float64(70.0)],
            vec![ScalarValue::Int32(1), ScalarValue::Float64(50.0)],
        ]
    );

    // LEFT JOIN keeps Grace (no orders) with NULL total, and ignores NULL = NULL join key!
    let rows = db
        .execute_one(
            "SELECT u.name, COUNT(o.id) AS order_cnt, COALESCE(SUM(o.total), 0.0) AS spend \
             FROM users u LEFT JOIN orders o ON u.id = o.user_id \
             GROUP BY u.name \
             ORDER BY spend DESC, u.name ASC;",
        )
        .unwrap()
        .into_rows()
        .unwrap();
    assert_eq!(
        rows,
        vec![
            vec![
                ScalarValue::Text("Ada".to_string()),
                ScalarValue::Int64(2),
                ScalarValue::Float64(120.0),
            ],
            vec![
                ScalarValue::Text("Linus".to_string()),
                ScalarValue::Int64(1),
                ScalarValue::Float64(5.0),
            ],
            vec![
                ScalarValue::Text("Grace".to_string()),
                ScalarValue::Int64(0),
                ScalarValue::Float64(0.0),
            ],
        ]
    );

    // Aggregate WITHOUT GROUP BY + COUNT(*) vs COUNT(col) + COUNT(DISTINCT col)
    let rows = db
        .execute_one(
            "SELECT COUNT(*), COUNT(user_id), COUNT(DISTINCT user_id), SUM(total), MIN(total), MAX(total) FROM orders;",
        )
        .unwrap()
        .into_rows()
        .unwrap();
    assert_eq!(
        rows[0],
        vec![
            ScalarValue::Int64(4),
            ScalarValue::Int64(3),
            ScalarValue::Int64(2),
            ScalarValue::Float64(224.0),
            ScalarValue::Float64(5.0),
            ScalarValue::Float64(99.0),
        ]
    );

    // CTE + IN subquery + EXISTS + ORDER BY non-projected column
    let rows = db
        .execute_one(
            "WITH big_buyers AS (SELECT user_id FROM orders WHERE total >= 50.0 AND user_id IS NOT NULL) \
             SELECT name FROM users \
             WHERE id IN (SELECT user_id FROM big_buyers) \
               AND EXISTS (SELECT 1 FROM orders WHERE total > 60.0) \
             ORDER BY id ASC;",
        )
        .unwrap()
        .into_rows()
        .unwrap();
    assert_eq!(rows, vec![vec![ScalarValue::Text("Ada".to_string())]]);

    // UNION, INTERSECT, EXCEPT + ORDER BY 1
    let union_rows = db
        .execute_one("SELECT 1 UNION SELECT 2 UNION SELECT 1 ORDER BY 1 ASC;")
        .unwrap()
        .into_rows()
        .unwrap();
    assert_eq!(
        union_rows,
        vec![vec![ScalarValue::Int32(1)], vec![ScalarValue::Int32(2)]]
    );

    let except_rows = db
        .execute_one(
            "SELECT id FROM users EXCEPT SELECT user_id FROM orders WHERE user_id IS NOT NULL;",
        )
        .unwrap()
        .into_rows()
        .unwrap();
    assert_eq!(except_rows, vec![vec![ScalarValue::Int32(3)]]);
}

#[test]
fn btree_index_scan_constraints_and_returning() {
    let db = Database::open_in_memory().unwrap();
    db.execute(
        "CREATE TABLE accounts ( \
            id INT PRIMARY KEY, \
            email TEXT NOT NULL UNIQUE, \
            balance DOUBLE NOT NULL DEFAULT 100.0 CHECK (balance >= 0.0) \
         );
         CREATE INDEX idx_acc_balance ON accounts (balance);",
    )
    .unwrap();

    // INSERT with DEFAULT + RETURNING
    let ret = db
        .execute_one("INSERT INTO accounts (id, email) VALUES (1, 'a@x.io') RETURNING id, balance;")
        .unwrap()
        .into_rows()
        .unwrap();
    assert_eq!(
        ret,
        vec![vec![ScalarValue::Int32(1), ScalarValue::Float64(100.0)]]
    );

    // Duplicate PK fails with UniqueViolation (23505)
    let err = db
        .execute_one("INSERT INTO accounts (id, email) VALUES (1, 'b@x.io');")
        .unwrap_err();
    assert_eq!(err.error_code, ErrorCode::UniqueViolation);
    assert_eq!(err.sqlstate(), "23505");

    // ON CONFLICT DO NOTHING skips duplicate cleanly
    let res = db
        .execute_one("INSERT INTO accounts (id, email) VALUES (1, 'b@x.io'), (2, 'b@x.io') ON CONFLICT DO NOTHING;")
        .unwrap();
    assert_eq!(
        res,
        QueryResult::Affected {
            command_tag: "INSERT".to_string(),
            rows_affected: 1,
        }
    );

    // CHECK constraint rejects negative balance with CheckViolation (23514)
    let err = db
        .execute_one("INSERT INTO accounts (id, email, balance) VALUES (3, 'c@x.io', -5.0);")
        .unwrap_err();
    assert_eq!(err.error_code, ErrorCode::CheckViolation);
    assert_eq!(err.sqlstate(), "23514");

    // Populate more rows and verify CBO chooses real IndexScan on custom-named index!
    for i in 10..200 {
        db.execute_one(&format!(
            "INSERT INTO accounts VALUES ({}, 'u{}@x.io', {}.0);",
            i, i, i
        ))
        .unwrap();
    }
    db.execute_one("ANALYZE accounts;").unwrap();

    let plan = match db
        .execute_one("EXPLAIN SELECT id, email FROM accounts WHERE balance BETWEEN 50.0 AND 55.0;")
        .unwrap()
    {
        QueryResult::Explain(s) => s,
        _ => panic!("expected explain"),
    };
    assert!(
        plan.contains("IndexScan using idx_acc_balance"),
        "expected IndexScan, got:\n{}",
        plan
    );

    let rows = db
        .execute_one("SELECT id FROM accounts WHERE balance BETWEEN 50.0 AND 52.0 ORDER BY id ASC;")
        .unwrap()
        .into_rows()
        .unwrap();
    assert_eq!(
        rows,
        vec![
            vec![ScalarValue::Int32(50)],
            vec![ScalarValue::Int32(51)],
            vec![ScalarValue::Int32(52)],
        ]
    );
}

#[test]
fn mvcc_isolation_savepoints_write_conflicts_and_vacuum() {
    let db = Database::open_in_memory().unwrap();
    db.execute(
        "CREATE TABLE kv (k INT PRIMARY KEY, v INT NOT NULL);
         INSERT INTO kv VALUES (1, 100), (2, 200);",
    )
    .unwrap();

    let mut s1 = db.new_session();
    let mut s2 = db.new_session();

    // Start Repeatable Read transaction in s2 BEFORE s1 modifies data
    s2.execute("BEGIN ISOLATION LEVEL REPEATABLE READ;")
        .unwrap();
    let before = s2
        .execute_one("SELECT v FROM kv WHERE k = 1;")
        .unwrap()
        .into_rows()
        .unwrap();
    assert_eq!(before, vec![vec![ScalarValue::Int32(100)]]);

    // s1 updates k=1 -> 150 with a savepoint rollback test
    s1.execute("BEGIN;").unwrap();
    s1.execute("UPDATE kv SET v = 150 WHERE k = 1;").unwrap();
    s1.execute("SAVEPOINT sp1;").unwrap();
    s1.execute("INSERT INTO kv VALUES (3, 300);").unwrap();
    assert_eq!(
        s1.execute_one("SELECT COUNT(*) FROM kv;")
            .unwrap()
            .into_rows()
            .unwrap()[0][0],
        ScalarValue::Int64(3)
    );
    // Rollback to savepoint sp1 removes k=3 but preserves k=1 -> 150!
    s1.execute("ROLLBACK TO SAVEPOINT sp1;").unwrap();
    assert_eq!(
        s1.execute_one("SELECT COUNT(*) FROM kv;")
            .unwrap()
            .into_rows()
            .unwrap()[0][0],
        ScalarValue::Int64(2)
    );

    // Concurrent write conflict: s2 cannot update k=1 while s1 holds row lock!
    // Wrap in a SAVEPOINT so we can verify PostgreSQL abort-on-error (25P02) and recover cleanly.
    s2.execute("SAVEPOINT sp_conflict;").unwrap();
    let conflict = s2
        .execute("UPDATE kv SET v = 999 WHERE k = 1;")
        .unwrap_err();
    assert_eq!(conflict.error_code, ErrorCode::SerializationConflict);
    // Subsequent command inside the aborted txn must fail with 25P02 until ROLLBACK [TO SAVEPOINT].
    let aborted_err = s2.execute("SELECT v FROM kv WHERE k = 1;").unwrap_err();
    assert_eq!(aborted_err.error_code, ErrorCode::InFailedTransaction);
    assert_eq!(aborted_err.sqlstate(), "25P02");
    s2.execute("ROLLBACK TO SAVEPOINT sp_conflict;").unwrap();

    // s1 commits
    s1.execute("COMMIT;").unwrap();

    // s2 (RepeatableRead) STILL sees 100!
    let still_isolated = s2
        .execute_one("SELECT v FROM kv WHERE k = 1;")
        .unwrap()
        .into_rows()
        .unwrap();
    assert_eq!(still_isolated, vec![vec![ScalarValue::Int32(100)]]);
    s2.execute("COMMIT;").unwrap();

    // New read sees committed value 150!
    let after = s2
        .execute_one("SELECT v FROM kv WHERE k = 1;")
        .unwrap()
        .into_rows()
        .unwrap();
    assert_eq!(after, vec![vec![ScalarValue::Int32(150)]]);

    // VACUUM reclaims dead old tuple version!
    let vac = db.execute_one("VACUUM kv;").unwrap();
    match vac {
        QueryResult::Affected {
            command_tag,
            rows_affected,
        } => {
            assert_eq!(command_tag, "VACUUM");
            assert!(rows_affected >= 1, "expected dead tuple reclamation");
        }
        _ => panic!("expected vacuum affected"),
    }
}

#[test]
fn persistent_disk_storage_and_aries_crash_recovery() {
    let dir = temp_dir("aries_disk");
    {
        let db = Database::open(&dir, DatabaseConfig::default()).unwrap();
        db.execute(
            "CREATE TABLE ledger (id INT PRIMARY KEY, owner TEXT NOT NULL, amount INT NOT NULL);
             INSERT INTO ledger VALUES (1, 'Alice', 500), (2, 'Bob', 300);",
        )
        .unwrap();

        // Start a committed transaction WITHOUT calling checkpoint() so pages stay dirty only in WAL!
        let mut s1 = db.new_session();
        s1.execute("BEGIN;").unwrap();
        s1.execute("UPDATE ledger SET amount = 400 WHERE id = 1;")
            .unwrap();
        s1.execute("INSERT INTO ledger VALUES (3, 'Carol', 100);")
            .unwrap();
        s1.execute("COMMIT;").unwrap();

        // Start an UNCOMMITTED transaction and drop the session (and DB) -> must be undone!
        let mut s2 = db.new_session();
        s2.execute("BEGIN;").unwrap();
        s2.execute("INSERT INTO ledger VALUES (99, 'Ghost', 9999);")
            .unwrap();
        // s2 drops without COMMIT; DB drops without checkpoint!
    }

    // Reopen database from disk: ARIES Redo replays committed txn, Undo reverses any uncommitted data!
    {
        let db = Database::open(&dir, DatabaseConfig::default()).unwrap();
        let rows = db
            .execute_one("SELECT id, owner, amount FROM ledger ORDER BY id ASC;")
            .unwrap()
            .into_rows()
            .unwrap();
        assert_eq!(
            rows,
            vec![
                vec![
                    ScalarValue::Int32(1),
                    ScalarValue::Text("Alice".to_string()),
                    ScalarValue::Int32(400),
                ],
                vec![
                    ScalarValue::Int32(2),
                    ScalarValue::Text("Bob".to_string()),
                    ScalarValue::Int32(300),
                ],
                vec![
                    ScalarValue::Int32(3),
                    ScalarValue::Text("Carol".to_string()),
                    ScalarValue::Int32(100),
                ],
            ]
        );
        // Verify PK B+Tree index was rebuilt cleanly on reopen
        let hit = db
            .execute_one("SELECT owner FROM ledger WHERE id = 3;")
            .unwrap()
            .into_rows()
            .unwrap();
        assert_eq!(hit, vec![vec![ScalarValue::Text("Carol".to_string())]]);
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn postgres_wire_protocol_v3_end_to_end_tcp() {
    let db = Database::open_in_memory().unwrap();
    db.execute(
        "CREATE TABLE items (id INT PRIMARY KEY, title TEXT NOT NULL);
         INSERT INTO items VALUES (1, 'Rust Engine');",
    )
    .unwrap();

    let server = PgWireServer::bind("127.0.0.1:0", db, 16).unwrap();
    let addr = server.local_addr();
    let handle = thread::spawn(move || {
        let _ = server.accept_one();
    });

    let mut client = TcpStream::connect(addr).unwrap();
    // 1. Send SSLRequest -> expect 'N'
    let mut ssl_req = Vec::new();
    ssl_req.extend_from_slice(&8_u32.to_be_bytes());
    ssl_req.extend_from_slice(&80_877_103_u32.to_be_bytes());
    client.write_all(&ssl_req).unwrap();
    let mut ssl_resp = [0u8; 1];
    client.read_exact(&mut ssl_resp).unwrap();
    assert_eq!(ssl_resp[0], b'N');

    // 2. Send StartupMessage (v3.0)
    let mut startup_body = Vec::new();
    startup_body.extend_from_slice(&196_608_u32.to_be_bytes());
    startup_body.extend_from_slice(b"user\0root\0database\0dappsql\0\0");
    let mut startup = Vec::new();
    startup.extend_from_slice(&((startup_body.len() + 4) as u32).to_be_bytes());
    startup.extend_from_slice(&startup_body);
    client.write_all(&startup).unwrap();

    // Read until ReadyForQuery ('Z')
    let mut saw_auth_ok = false;
    loop {
        let (tag, body) = read_pg_msg(&mut client);
        if tag == b'R' {
            assert_eq!(body, 0_u32.to_be_bytes());
            saw_auth_ok = true;
        } else if tag == b'Z' {
            assert_eq!(body, b"I");
            break;
        }
    }
    assert!(saw_auth_ok);

    // 3. Send Simple Query ('Q'): SELECT id, title FROM items;
    let query = b"SELECT id, title FROM items;\0";
    let mut qmsg = vec![b'Q'];
    qmsg.extend_from_slice(&((query.len() + 4) as u32).to_be_bytes());
    qmsg.extend_from_slice(query);
    client.write_all(&qmsg).unwrap();

    let mut saw_row_desc = false;
    let mut saw_data_row = false;
    let mut saw_cmd_complete = false;
    loop {
        let (tag, body) = read_pg_msg(&mut client);
        match tag {
            b'T' => saw_row_desc = true,
            b'D' => {
                saw_data_row = true;
                let text = String::from_utf8_lossy(&body);
                assert!(text.contains("Rust Engine"));
            }
            b'C' => {
                saw_cmd_complete = true;
                assert!(String::from_utf8_lossy(&body).starts_with("SELECT 1"));
            }
            b'Z' => break,
            _ => {}
        }
    }
    assert!(saw_row_desc && saw_data_row && saw_cmd_complete);

    // 4. Send Terminate ('X')
    let mut term = vec![b'X'];
    term.extend_from_slice(&4_u32.to_be_bytes());
    client.write_all(&term).unwrap();
    drop(client);
    handle.join().unwrap();
}

fn read_pg_msg(stream: &mut TcpStream) -> (u8, Vec<u8>) {
    let mut hdr = [0u8; 5];
    stream.read_exact(&mut hdr).unwrap();
    let tag = hdr[0];
    let len = u32::from_be_bytes([hdr[1], hdr[2], hdr[3], hdr[4]]) as usize;
    let mut body = vec![0u8; len - 4];
    stream.read_exact(&mut body).unwrap();
    (tag, body)
}

#[test]
fn multithreaded_concurrent_clients() {
    let db = Database::open_in_memory().unwrap();
    db.execute("CREATE TABLE events (id INT PRIMARY KEY, worker INT NOT NULL);")
        .unwrap();

    let mut handles = Vec::new();
    for w in 0..4 {
        let db_clone = db.clone();
        handles.push(thread::spawn(move || {
            let mut s = db_clone.new_session();
            for i in 0..50 {
                let id = w * 1000 + i;
                s.execute(&format!("INSERT INTO events VALUES ({}, {});", id, w))
                    .unwrap();
            }
            let cnt = s
                .execute_one(&format!(
                    "SELECT COUNT(*) FROM events WHERE worker = {};",
                    w
                ))
                .unwrap()
                .into_rows()
                .unwrap();
            assert_eq!(cnt[0][0], ScalarValue::Int64(50));
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    let total = db
        .execute_one("SELECT COUNT(*) FROM events;")
        .unwrap()
        .into_rows()
        .unwrap();
    assert_eq!(total[0][0], ScalarValue::Int64(200));
}

#[test]
fn window_functions_row_number_rank_lag_lead_and_running_sum() {
    let db = Database::open_in_memory().unwrap();
    db.execute(
        "CREATE TABLE sales (id INT PRIMARY KEY, dept TEXT NOT NULL, amount INT NOT NULL);
         INSERT INTO sales VALUES
           (1, 'eng', 100),
           (2, 'eng', 200),
           (3, 'eng', 200),
           (4, 'ops', 50),
           (5, 'ops', 150);",
    )
    .unwrap();

    // Test ROW_NUMBER, RANK, DENSE_RANK, LAG, LEAD, running SUM, and partition SUM!
    let rows = db
        .execute_one(
            "SELECT id, dept, amount, \
                    ROW_NUMBER() OVER (PARTITION BY dept ORDER BY amount DESC, id ASC) AS rn, \
                    RANK() OVER (PARTITION BY dept ORDER BY amount DESC) AS rnk, \
                    DENSE_RANK() OVER (PARTITION BY dept ORDER BY amount DESC) AS drnk, \
                    LAG(amount, 1, 0) OVER (PARTITION BY dept ORDER BY id ASC) AS prev_amt, \
                    LEAD(amount) OVER (PARTITION BY dept ORDER BY id ASC) AS next_amt, \
                    SUM(amount) OVER (PARTITION BY dept ORDER BY id ASC) AS run_sum, \
                    SUM(amount) OVER (PARTITION BY dept) AS dept_sum \
             FROM sales \
             ORDER BY dept ASC, id ASC;",
        )
        .unwrap()
        .into_rows()
        .unwrap();

    assert_eq!(rows.len(), 5);
    // Row 0: id=1, eng, 100 -> rn=3, rnk=3, drnk=2, prev=0, next=200, run_sum=100, dept_sum=500
    assert_eq!(rows[0][3], ScalarValue::Int64(3));
    assert_eq!(rows[0][4], ScalarValue::Int64(3));
    assert_eq!(rows[0][5], ScalarValue::Int64(2));
    assert_eq!(rows[0][6], ScalarValue::Int32(0));
    assert_eq!(rows[0][7], ScalarValue::Int32(200));
    assert_eq!(rows[0][8], ScalarValue::Int64(100));
    assert_eq!(rows[0][9], ScalarValue::Int64(500));

    // Row 1: id=2, eng, 200 -> rn=1, rnk=1, drnk=1, prev=100, next=200, run_sum=300, dept_sum=500
    assert_eq!(rows[1][3], ScalarValue::Int64(1));
    assert_eq!(rows[1][4], ScalarValue::Int64(1));
    assert_eq!(rows[1][5], ScalarValue::Int64(1));
    assert_eq!(rows[1][8], ScalarValue::Int64(300));

    // Row 2: id=3, eng, 200 -> rn=2, rnk=1 (tie!), drnk=1, next=NULL, run_sum=500
    assert_eq!(rows[2][3], ScalarValue::Int64(2));
    assert_eq!(rows[2][4], ScalarValue::Int64(1));
    assert_eq!(rows[2][7], ScalarValue::Null);
    assert_eq!(rows[2][8], ScalarValue::Int64(500));

    // Post-aggregate window function: RANK() OVER (ORDER BY SUM(amount) DESC)
    let agg_win = db
        .execute_one(
            "SELECT dept, SUM(amount) AS total, RANK() OVER (ORDER BY SUM(amount) DESC) AS dept_rank \
             FROM sales \
             GROUP BY dept \
             ORDER BY dept_rank ASC;",
        )
        .unwrap()
        .into_rows()
        .unwrap();
    assert_eq!(
        agg_win,
        vec![
            vec![
                ScalarValue::Text("eng".to_string()),
                ScalarValue::Int64(500),
                ScalarValue::Int64(1),
            ],
            vec![
                ScalarValue::Text("ops".to_string()),
                ScalarValue::Int64(200),
                ScalarValue::Int64(2),
            ],
        ]
    );
}

#[test]
fn external_spill_to_disk_merge_sort_via_sql() {
    // Configure a tiny 4 KiB work_mem so sorting 2,000 rows MUST spill multiple runs to disk!
    let cfg = DatabaseConfig {
        work_mem: 4096,
        ..DatabaseConfig::default()
    };
    let db = Database::open_in_memory_with_config(cfg).unwrap();
    db.execute(
        "CREATE TABLE big_sort (id INT PRIMARY KEY, score INT NOT NULL, tag TEXT NOT NULL);",
    )
    .unwrap();

    let mut sql = String::from("INSERT INTO big_sort VALUES ");
    let n = 2_000i32;
    for i in 0..n {
        if i > 0 {
            sql.push(',');
        }
        let score = (i * 997) % n;
        sql.push_str(&format!("({}, {}, 'payload_tag_{:04}')", i, score, score));
    }
    sql.push(';');
    db.execute(&sql).unwrap();

    let rows = db
        .execute_one("SELECT id, score FROM big_sort ORDER BY score DESC, id ASC;")
        .unwrap()
        .into_rows()
        .unwrap();
    assert_eq!(rows.len(), n as usize);
    assert_eq!(rows[0][1], ScalarValue::Int32(n - 1));
    assert_eq!(rows[n as usize - 1][1], ScalarValue::Int32(0));
    for win in rows.windows(2) {
        let a = win[0][1].as_i64().unwrap();
        let b = win[1][1].as_i64().unwrap();
        assert!(
            a >= b,
            "external merge sort ordering violated: {} < {}",
            a,
            b
        );
    }
}

#[test]
fn persistent_btree_index_fast_reload_after_checkpoint() {
    let dir = temp_dir("persist_btree");
    {
        let db = Database::open(&dir, DatabaseConfig::default()).unwrap();
        db.execute(
            "CREATE TABLE products (id INT PRIMARY KEY, sku TEXT NOT NULL UNIQUE, price DOUBLE NOT NULL);
             CREATE INDEX idx_prod_price ON products (price);",
        )
        .unwrap();
        let mut sql = String::from("INSERT INTO products VALUES ");
        for i in 1..=1000 {
            if i > 1 {
                sql.push(',');
            }
            sql.push_str(&format!("({}, 'SKU-{:05}', {}.5)", i, i, (i % 100) + 1));
        }
        sql.push(';');
        db.execute(&sql).unwrap();
        // Force clean checkpoint -> saves all B+Tree `.idx` files with WAL LSN watermark!
        db.execute("CHECKPOINT;").unwrap();
    }

    // Verify persistent B+Tree `.idx` files exist on disk!
    assert!(dir.join("indexes").join("products_pkey.idx").exists());
    assert!(dir.join("indexes").join("idx_prod_price.idx").exists());

    // Reopen cleanly -> loads B+Trees directly from `.idx` files without heap rebuild!
    {
        let db = Database::open(&dir, DatabaseConfig::default()).unwrap();
        let row = db
            .execute_one("SELECT sku, price FROM products WHERE id = 777;")
            .unwrap()
            .into_rows()
            .unwrap();
        assert_eq!(
            row,
            vec![vec![
                ScalarValue::Text("SKU-00777".to_string()),
                ScalarValue::Float64(78.5),
            ]]
        );
        let range = db
            .execute_one("SELECT COUNT(*) FROM products WHERE price BETWEEN 10.0 AND 15.0;")
            .unwrap()
            .into_rows()
            .unwrap();
        assert_eq!(range[0][0], ScalarValue::Int64(50));
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn projection_pruning_parallel_scan_and_plan_cache_concurrency() {
    let cfg = DatabaseConfig {
        parallel_workers: 2,
        buffer_pool_shards: 16,
        ..DatabaseConfig::default()
    };
    let db = Database::open_in_memory_with_config(cfg).unwrap();
    db.execute(
        "CREATE TABLE metrics ( \
            id INT PRIMARY KEY, \
            region TEXT NOT NULL, \
            amount DOUBLE NOT NULL, \
            notes TEXT NOT NULL \
         );",
    )
    .unwrap();

    // Insert 4,000 wide rows across >30 pages to trigger morsel-driven parallel scan!
    for batch in 0..4 {
        let mut sql = String::from("INSERT INTO metrics VALUES ");
        for j in 0..1000 {
            let id = batch * 1000 + j + 1;
            if j > 0 {
                sql.push(',');
            }
            sql.push_str(&format!(
                "({}, 'reg_{}', {}.0, 'wide_padding_payload_for_page_spread_{:06}')",
                id,
                id % 8,
                (id % 500) + 1,
                id
            ));
        }
        sql.push(';');
        db.execute(&sql).unwrap();
    }

    // Verify Projection Pruning removes unused columns (`id`, `region`, `notes`) from SeqScan!
    let explain = match db
        .execute_one("EXPLAIN SELECT COUNT(*), SUM(amount) FROM metrics WHERE amount > 250.0;")
        .unwrap()
    {
        QueryResult::Explain(s) => s,
        _ => panic!("expected explain"),
    };
    assert!(
        explain.contains("proj=[2]"),
        "expected projection pruned to [2] (amount only), got:\n{}",
        explain
    );

    // Verify `COUNT(*)` prunes projection down to empty `proj=[]` (zero column decoding)!
    let explain_cnt = match db
        .execute_one("EXPLAIN SELECT COUNT(*) FROM metrics;")
        .unwrap()
    {
        QueryResult::Explain(s) => s,
        _ => panic!("expected explain"),
    };
    assert!(
        explain_cnt.contains("proj=[]"),
        "expected COUNT(*) projection pruned to [], got:\n{}",
        explain_cnt
    );

    // Hammer concurrent SELECTs from 4 threads exercising ShardedBufferPool + PlanCache + Parallel Scan!
    let mut handles = Vec::new();
    for t in 0..4 {
        let db_clone = db.clone();
        handles.push(thread::spawn(move || {
            let mut s = db_clone.new_session();
            for i in 0..25 {
                let agg = s
                    .execute_one("SELECT COUNT(*), SUM(amount) FROM metrics WHERE amount > 250.0;")
                    .unwrap()
                    .into_rows()
                    .unwrap();
                assert_eq!(agg[0][0], ScalarValue::Int64(2000));
                let pt = s
                    .execute_one(&format!(
                        "SELECT region, amount FROM metrics WHERE id = {};",
                        (t * 25 + i) + 1
                    ))
                    .unwrap()
                    .into_rows()
                    .unwrap();
                assert_eq!(pt.len(), 1);
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn session_set_show_discard_and_indexed_dml_update() {
    let db = Database::open_in_memory().unwrap();
    let mut s = db.new_session();
    s.execute("SET extra_float_digits = 3;").unwrap();
    s.execute("SET application_name = 'bench_client';").unwrap();
    let iso = s
        .execute_one("SHOW TRANSACTION ISOLATION LEVEL;")
        .unwrap()
        .into_rows()
        .unwrap();
    assert_eq!(iso[0][0], ScalarValue::Text("read committed".to_string()));
    s.execute("DISCARD ALL;").unwrap();

    // Indexed UPDATE / DELETE + indexed FOREIGN KEY validation
    s.execute(
        "CREATE TABLE parents (id INT PRIMARY KEY, label TEXT NOT NULL);
         CREATE TABLE children (id INT PRIMARY KEY, parent_id INT REFERENCES parents(id), val INT NOT NULL);
         INSERT INTO parents VALUES (1, 'p1'), (2, 'p2');
         INSERT INTO children VALUES (10, 1, 50), (11, 2, 60);",
    )
    .unwrap();
    s.execute("UPDATE children SET val = val + 25 WHERE id = 10;")
        .unwrap();
    let row = s
        .execute_one("SELECT val FROM children WHERE id = 10;")
        .unwrap()
        .into_rows()
        .unwrap();
    assert_eq!(row[0][0], ScalarValue::Int32(75));

    // Foreign key violation rejected cleanly via O(log N) B+Tree lookup
    let fk_err = s
        .execute("INSERT INTO children VALUES (12, 999, 10);")
        .unwrap_err();
    assert_eq!(fk_err.error_code, ErrorCode::ForeignKeyViolation);
    assert_eq!(fk_err.sqlstate(), "23503");
}

#[test]
fn cli_end_to_end_init_exec_status_backup_and_formats() {
    use std::io::Write as _;
    use std::process::{Command, Stdio};

    let bin = env!("CARGO_BIN_EXE_dappsql");
    let root = temp_dir("cli_e2e");
    let data_dir = root.join("db");
    let backup_dir = root.join("db_backup");
    let script_path = root.join("seed.sql");

    // 1. version & info --json
    let ver = Command::new(bin).arg("--version").output().unwrap();
    assert!(ver.status.success());
    assert!(String::from_utf8_lossy(&ver.stdout).contains("dappsql"));

    let info = Command::new(bin).args(["info", "--json"]).output().unwrap();
    assert!(info.status.success());
    let info_out = String::from_utf8_lossy(&info.stdout);
    assert!(info_out.contains("\"cpu_cores\":"));
    assert!(info_out.contains("\"crc32c_hw\":"));

    // 2. init
    let init = Command::new(bin)
        .args(["init", "--data", data_dir.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(init.status.success(), "init failed: {:?}", init);
    assert!(data_dir.join("catalog.bin").exists());

    // 3. exec from file (-f)
    std::fs::write(
        &script_path,
        "CREATE TABLE items (id INT PRIMARY KEY, label TEXT, price DOUBLE);
         CREATE INDEX idx_items_price ON items (price);
         INSERT INTO items VALUES (1, 'alpha, \"one\"', 12.5), (2, NULL, 25.0);",
    )
    .unwrap();
    let seed = Command::new(bin)
        .args([
            "exec",
            "--data",
            data_dir.to_str().unwrap(),
            "-f",
            script_path.to_str().unwrap(),
            "--quiet",
        ])
        .output()
        .unwrap();
    assert!(seed.status.success(), "seed failed: {:?}", seed);

    // 4. exec from stdin with --format csv and --format json
    let mut child = Command::new(bin)
        .args([
            "exec",
            "--data",
            data_dir.to_str().unwrap(),
            "--format",
            "csv",
            "--quiet",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(b"SELECT id, label, price FROM items ORDER BY id;")
        .unwrap();
    let csv_out = child.wait_with_output().unwrap();
    assert!(csv_out.status.success());
    let csv_str = String::from_utf8_lossy(&csv_out.stdout);
    assert!(csv_str.contains("id,label,price"));
    assert!(csv_str.contains("1,\"alpha, \"\"one\"\"\",12.5"));
    assert!(csv_str.contains("2,,25"));

    let json = Command::new(bin)
        .args([
            "exec",
            "--data",
            data_dir.to_str().unwrap(),
            "--format",
            "json",
            "--quiet",
            "SELECT id, label, price FROM items ORDER BY id;",
        ])
        .output()
        .unwrap();
    assert!(json.status.success());
    let json_str = String::from_utf8_lossy(&json.stdout);
    assert!(json_str.contains("\"id\": 1"));
    assert!(json_str.contains("\"label\": null"));

    // 5. checkpoint, status --json, and backup
    let ckpt = Command::new(bin)
        .args(["checkpoint", "--data", data_dir.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(ckpt.status.success());

    let status = Command::new(bin)
        .args(["status", "--data", data_dir.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(status.status.success());
    let st_str = String::from_utf8_lossy(&status.stdout);
    assert!(st_str.contains("\"tables\":1"));
    assert!(st_str.contains("\"indexes\":2"));

    let backup = Command::new(bin)
        .args([
            "backup",
            "--data",
            data_dir.to_str().unwrap(),
            "--out",
            backup_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(backup.status.success(), "backup failed: {:?}", backup);

    // Verify backed-up database opens cleanly and serves identical rows
    let verify = Command::new(bin)
        .args([
            "exec",
            "--data",
            backup_dir.to_str().unwrap(),
            "--format",
            "json",
            "--quiet",
            "SELECT COUNT(*) AS cnt FROM items;",
        ])
        .output()
        .unwrap();
    assert!(verify.status.success());
    assert!(String::from_utf8_lossy(&verify.stdout).contains("\"cnt\": 2"));

    let _ = std::fs::remove_dir_all(&root);
}
