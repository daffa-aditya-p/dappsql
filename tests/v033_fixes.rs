#[cfg(unix)]
use std::process::{Command, Stdio};
use std::{
    io::{Read, Write},
    net::TcpStream,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
    thread,
    time::{Duration, Instant},
};

use dappsql::{Database, DatabaseConfig, ErrorCode, PgWireServer, QueryResult, ScalarValue};

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn temp_db_dir(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("dappsql_v033_{}_{}_{}", tag, pid, n));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

fn first_val(res: QueryResult) -> ScalarValue {
    res.into_rows().unwrap()[0][0].clone()
}

// =============================================================================
// K1: Crash recovery when working set exceeds buffer pool (out-of-order evictions
//     creating sparse all-zero holes in pages.db) + real SIGKILL + CRC non-masking
// =============================================================================

#[test]
fn k1_small_buffer_pool_eviction_crash_recovery_and_corruption_detection() {
    let dir = temp_db_dir("k1_evict");
    // Tiny 256 KiB buffer pool (~32 pages across 4 shards) vs >1.5 MiB working set (~200+ pages).
    let cfg = DatabaseConfig {
        buffer_pool_size: 256 * 1024,
        buffer_pool_shards: 4,
        ..DatabaseConfig::default()
    };

    // Phase 1: Heavy inserts + updates with NO checkpoint, forcing hundreds of out-of-order
    // dirty-page evictions (leaving sparse zero holes on disk for higher-PID evictions).
    let expected_sum: i64;
    {
        let db = Database::open(&dir, cfg.clone()).unwrap();
        db.execute(
            "CREATE TABLE kv (id INT PRIMARY KEY, grp INT NOT NULL, payload TEXT NOT NULL);",
        )
        .unwrap();
        db.execute("CREATE INDEX idx_kv_grp ON kv(grp);").unwrap();

        let pad = "x".repeat(1200);
        let mut s = db.new_session();
        s.execute("BEGIN;").unwrap();
        for i in 1..=600 {
            s.execute(&format!(
                "INSERT INTO kv VALUES ({i}, {}, '{pad}');",
                i % 17
            ))
            .unwrap();
        }
        s.execute("COMMIT;").unwrap();

        // Update scattered rows across all pages to force dirty evictions of high page IDs
        // while lower pages remain dirty/unflushed.
        let mut sum = 0i64;
        for i in 1..=600 {
            if i % 3 == 0 {
                let new_grp = (i * 7) % 100;
                db.execute(&format!(
                    "UPDATE kv SET grp = {new_grp}, payload = '{}' WHERE id = {i};",
                    "y".repeat(1250)
                ))
                .unwrap();
                sum += new_grp as i64;
            } else {
                sum += (i % 17) as i64;
            }
        }
        expected_sum = sum;

        // Also leave an uncommitted transaction in WAL before dropping WITHOUT checkpoint.
        let mut ghost = db.new_session();
        ghost.execute("BEGIN;").unwrap();
        ghost
            .execute(&format!(
                "INSERT INTO kv VALUES (99999, 999, '{}');",
                "z".repeat(1200)
            ))
            .unwrap();
        ghost
            .execute("UPDATE kv SET grp = 9999 WHERE id = 1;")
            .unwrap();
        // Simulate abrupt power loss by leaking `db` & `ghost` without clean checkpoint/drop?
        // Actually simulate sparse zero hole explicitly AND test clean reopen after WAL replay!
        std::mem::forget(ghost);
        std::mem::forget(db);
    }

    // Reopen with same small buffer pool: must recover cleanly via ARIES with zero `invalid page type 0`.
    {
        let db = Database::open(&dir, cfg.clone()).unwrap();
        let cnt = first_val(db.execute_one("SELECT COUNT(*) FROM kv;").unwrap());
        assert_eq!(cnt, ScalarValue::Int64(600));
        let sum = first_val(db.execute_one("SELECT SUM(grp) FROM kv;").unwrap());
        assert_eq!(sum, ScalarValue::Int64(expected_sum));
        // Secondary index must also be completely consistent.
        let idx_cnt = first_val(
            db.execute_one("SELECT COUNT(*) FROM kv WHERE grp >= 0;")
                .unwrap(),
        );
        assert_eq!(idx_cnt, ScalarValue::Int64(600));
        db.checkpoint().unwrap();
    }

    // Verify real non-zero page corruption (bit-flip) is NEVER masked by K1 zero-hole handling!
    {
        let pages_path = dir.join("pages.db");
        let mut raw = std::fs::read(&pages_path).unwrap();
        assert!(raw.len() >= 8192);
        // Flip a byte inside page 1's payload area.
        raw[100] ^= 0xFF;
        std::fs::write(&pages_path, &raw).unwrap();
        let err = Database::open(&dir, cfg)
            .err()
            .expect("bit-flip must fail CRC check");
        assert_eq!(err.error_code, ErrorCode::StorageError);
        assert!(
            err.message.contains("checksum mismatch"),
            "expected checksum mismatch, got: {}",
            err.message
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn k1_real_sigkill_small_buffer_pool_eviction_recovery() {
    let dir = temp_db_dir("k1_sigkill");
    let bin = env!("CARGO_BIN_EXE_dappsql");

    // Pick a free ephemeral port.
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let addr = format!("127.0.0.1:{port}");

    // Launch real `dappsql serve` with 1 MiB buffer pool (smallest CLI flag) and drive >3 MiB of pages.
    let mut child = Command::new(bin)
        .args([
            "serve",
            "--data",
            dir.to_str().unwrap(),
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
            "--buffer-pool-mb",
            "1",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn dappsql serve");

    // Wait for TCP readiness.
    let deadline = Instant::now() + Duration::from_secs(10);
    while TcpStream::connect(&addr).is_err() {
        assert!(Instant::now() < deadline, "server failed to start");
        thread::sleep(Duration::from_millis(20));
    }

    // Connect over PG wire v3 and push >3 MiB of rows + updates without CHECKPOINT.
    let mut sock = pg_connect_root(&addr);
    pg_simple_query(
        &mut sock,
        "CREATE TABLE big (id INT PRIMARY KEY, v INT NOT NULL, pad TEXT NOT NULL);",
    )
    .unwrap();
    let pad = "a".repeat(2000);
    let mut expected_sum = 0i64;
    for batch in 0..20 {
        let mut sql = String::from("BEGIN;");
        for j in 1..=80 {
            let id = batch * 80 + j;
            sql.push_str(&format!("INSERT INTO big VALUES ({id}, {id}, '{pad}');"));
            expected_sum += id as i64;
        }
        sql.push_str("COMMIT;");
        pg_simple_query(&mut sock, &sql).unwrap();
    }
    // Hammer scattered updates across pages to induce heavy out-of-order evictions!
    for id in (1..=1600).step_by(5) {
        pg_simple_query(
            &mut sock,
            &format!(
                "UPDATE big SET v = v + 10, pad = '{}' WHERE id = {id};",
                "b".repeat(2100)
            ),
        )
        .unwrap();
        expected_sum += 10;
    }
    // Start an uncommitted transaction right before SIGKILL.
    pg_simple_query(
        &mut sock,
        &format!(
            "BEGIN; UPDATE big SET v = 0 WHERE id = 1; INSERT INTO big VALUES (999999, 999, '{}');",
            "c".repeat(2000)
        ),
    )
    .unwrap();

    // Hard SIGKILL (kill -9) — zero graceful shutdown!
    child.kill().unwrap();
    let _ = child.wait();
    drop(sock);

    // Reopen directly and verify 100% intact recovery!
    let db = Database::open(
        &dir,
        DatabaseConfig {
            buffer_pool_size: 1024 * 1024,
            ..DatabaseConfig::default()
        },
    )
    .expect("K1 recovery after SIGKILL with 1 MiB buffer pool must succeed");
    assert_eq!(
        first_val(db.execute_one("SELECT COUNT(*) FROM big;").unwrap()),
        ScalarValue::Int64(1600)
    );
    assert_eq!(
        first_val(db.execute_one("SELECT SUM(v) FROM big;").unwrap()),
        ScalarValue::Int64(expected_sum)
    );
    drop(db);
    let _ = std::fs::remove_dir_all(&dir);
}

// =============================================================================
// K2: ALTER TABLE ADD COLUMN / DROP COLUMN on populated tables (including
//     crossing the 8-column NULL bitmap boundary and persisting across restart)
// =============================================================================

#[test]
fn k2_alter_table_add_and_drop_column_with_existing_rows_and_restart() {
    let dir = temp_db_dir("k2_alter");
    {
        let db = Database::open(&dir, DatabaseConfig::default()).unwrap();
        db.execute(
            "CREATE TABLE evo (
                id INT PRIMARY KEY,
                c2 INT, c3 INT, c4 INT, c5 INT, c6 INT, c7 TEXT
            );",
        )
        .unwrap();
        db.execute("INSERT INTO evo VALUES (1, 2, 3, 4, 5, 6, 'old1');")
            .unwrap();
        db.execute("INSERT INTO evo VALUES (2, NULL, 30, NULL, 50, 60, 'old2');")
            .unwrap();

        // Cross the 8-column NULL bitmap boundary (7 -> 8 -> 9 -> 10 columns)!
        db.execute("ALTER TABLE evo ADD COLUMN c8 INT;").unwrap();
        db.execute("ALTER TABLE evo ADD COLUMN c9 TEXT DEFAULT 'def_str';")
            .unwrap();
        db.execute("ALTER TABLE evo ADD COLUMN c10 INT NOT NULL DEFAULT 42;")
            .unwrap();

        // Adding NOT NULL without DEFAULT on a non-empty table must fail with 23502!
        let nn_err = db
            .execute("ALTER TABLE evo ADD COLUMN bad_nn INT NOT NULL;")
            .unwrap_err();
        assert_eq!(nn_err.error_code, ErrorCode::NotNullViolation);
        assert_eq!(nn_err.sqlstate(), "23502");

        // Insert a row under the new 10-column schema.
        db.execute("INSERT INTO evo VALUES (3, 20, 30, 40, 50, 60, 'new3', 88, 'custom', 99);")
            .unwrap();

        let rows = db
            .execute_one("SELECT id, c7, c8, c9, c10 FROM evo ORDER BY id;")
            .unwrap()
            .into_rows()
            .unwrap();
        assert_eq!(
            rows,
            vec![
                vec![
                    ScalarValue::Int32(1),
                    ScalarValue::Text("old1".into()),
                    ScalarValue::Null,
                    ScalarValue::Text("def_str".into()),
                    ScalarValue::Int32(42),
                ],
                vec![
                    ScalarValue::Int32(2),
                    ScalarValue::Text("old2".into()),
                    ScalarValue::Null,
                    ScalarValue::Text("def_str".into()),
                    ScalarValue::Int32(42),
                ],
                vec![
                    ScalarValue::Int32(3),
                    ScalarValue::Text("new3".into()),
                    ScalarValue::Int32(88),
                    ScalarValue::Text("custom".into()),
                    ScalarValue::Int32(99),
                ],
            ]
        );

        // Now DROP COLUMN c3 and verify existing rows remain cleanly readable & indexed!
        db.execute("ALTER TABLE evo DROP COLUMN c3;").unwrap();
        let after_drop = db
            .execute_one("SELECT id, c2, c4, c9, c10 FROM evo WHERE id = 2;")
            .unwrap()
            .into_rows()
            .unwrap();
        assert_eq!(
            after_drop,
            vec![vec![
                ScalarValue::Int32(2),
                ScalarValue::Null,
                ScalarValue::Null,
                ScalarValue::Text("def_str".into()),
                ScalarValue::Int32(42),
            ]]
        );
        db.checkpoint().unwrap();
    }

    // Reopen from disk: catalog v4 `missing_default` + schema evolution must persist!
    {
        let db = Database::open(&dir, DatabaseConfig::default()).unwrap();
        let rows = db
            .execute_one("SELECT id, c7, c8, c9, c10 FROM evo ORDER BY id;")
            .unwrap()
            .into_rows()
            .unwrap();
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0][3], ScalarValue::Text("def_str".into()));
        assert_eq!(rows[0][4], ScalarValue::Int32(42));
        assert_eq!(rows[2][2], ScalarValue::Int32(88));
    }
    let _ = std::fs::remove_dir_all(&dir);
}

// =============================================================================
// K3: Parser depth/chain limits (no stack overflow!) + streaming/bounded joins
// =============================================================================

#[test]
fn k3_parser_dos_depth_limits_and_bounded_memory_joins() {
    let db = Database::open_in_memory().unwrap();

    // 1. Deeply nested parentheses (400 levels): must return StatementTooComplex (54001), never crash!
    let deep_parens = format!("SELECT {}1{};", "(".repeat(400), ")".repeat(400));
    let e1 = db.execute(&deep_parens).unwrap_err();
    assert_eq!(e1.error_code, ErrorCode::StatementTooComplex);
    assert_eq!(e1.sqlstate(), "54001");

    // 2. Massive left-associative arithmetic chain (10,000 terms): must return 54001, never overflow Drop stack!
    let mut long_add = String::from("SELECT 1");
    for _ in 0..10_000 {
        long_add.push_str("+1");
    }
    long_add.push(';');
    let e2 = db.execute(&long_add).unwrap_err();
    assert_eq!(e2.error_code, ErrorCode::StatementTooComplex);
    assert_eq!(e2.sqlstate(), "54001");

    // 3. Deep unary NOT chain (400 levels): must return 54001!
    let deep_not = format!("SELECT {}TRUE;", "NOT ".repeat(400));
    let e3 = db.execute(&deep_not).unwrap_err();
    assert_eq!(e3.error_code, ErrorCode::StatementTooComplex);
    assert_eq!(e3.sqlstate(), "54001");

    // 4. Streaming aggregate over non-equi NestedLoopJoin (800 x 800 = 640,000 pairs) in bounded memory!
    db.execute("CREATE TABLE r (id INT PRIMARY KEY, v INT NOT NULL);")
        .unwrap();
    {
        let mut s = db.new_session();
        s.execute("BEGIN;").unwrap();
        for i in 0..800 {
            s.execute(&format!("INSERT INTO r VALUES ({i}, {});", i - 400))
                .unwrap();
        }
        s.execute("COMMIT;").unwrap();
    }

    let cnt = first_val(
        db.execute_one("SELECT COUNT(*) FROM r a, r b WHERE a.v + b.v < 0;")
            .unwrap(),
    );
    // For v in -400..=399: pairs with v1 + v2 < 0 -> sum_{v1=-400}^{399} count(v2 < -v1)
    // Exact mathematical count: 320,400
    assert_eq!(cnt, ScalarValue::Int64(320_400));

    // 5. LIMIT 1 over cross join must short-circuit immediately (early_limit)!
    let t0 = Instant::now();
    let lim = first_val(
        db.execute_one("SELECT COUNT(*) FROM (SELECT 1 FROM r a, r b LIMIT 1) sub;")
            .unwrap(),
    );
    assert_eq!(lim, ScalarValue::Int64(1));
    assert!(
        t0.elapsed() < Duration::from_secs(2),
        "LIMIT 1 cross join must short-circuit fast"
    );

    // 6. Unbounded materializing join exceeding `max_query_memory` must fail cleanly with 53200 (OutOfMemory)!
    let tight_db = Database::open_in_memory_with_config(DatabaseConfig {
        max_query_memory: 256 * 1024, // 256 KiB cap
        ..DatabaseConfig::default()
    })
    .unwrap();
    tight_db
        .execute("CREATE TABLE big_j (id INT PRIMARY KEY, s TEXT NOT NULL);")
        .unwrap();
    {
        let mut s = tight_db.new_session();
        s.execute("BEGIN;").unwrap();
        for i in 1..=200 {
            s.execute(&format!("INSERT INTO big_j VALUES ({i}, 'payload_{i}');"))
                .unwrap();
        }
        s.execute("COMMIT;").unwrap();
    }
    let oom = tight_db
        .execute("SELECT a.id, b.id FROM big_j a, big_j b;")
        .unwrap_err();
    assert_eq!(oom.error_code, ErrorCode::OutOfMemory);
    assert_eq!(oom.sqlstate(), "53200");
}

// =============================================================================
// K4: Transactional DDL (TRUNCATE / DROP TABLE / CREATE TABLE / ALTER TABLE)
// =============================================================================

#[test]
fn k4_transactional_ddl_rollback_savepoint_commit_and_persistence() {
    let dir = temp_db_dir("k4_ddl");
    {
        let db = Database::open(&dir, DatabaseConfig::default()).unwrap();
        db.execute("CREATE TABLE items (id INT PRIMARY KEY, name TEXT NOT NULL);")
            .unwrap();
        db.execute("INSERT INTO items VALUES (1, 'alpha'), (2, 'beta');")
            .unwrap();

        let mut s = db.new_session();

        // 1. BEGIN; TRUNCATE; ROLLBACK; -> rows preserved!
        s.execute("BEGIN;").unwrap();
        s.execute("TRUNCATE TABLE items;").unwrap();
        assert_eq!(
            first_val(s.execute_one("SELECT COUNT(*) FROM items;").unwrap()),
            ScalarValue::Int64(0)
        );
        // Concurrent reader still sees both rows (MVCC isolation)!
        assert_eq!(
            first_val(db.execute_one("SELECT COUNT(*) FROM items;").unwrap()),
            ScalarValue::Int64(2)
        );
        s.execute("ROLLBACK;").unwrap();
        assert_eq!(
            first_val(s.execute_one("SELECT COUNT(*) FROM items;").unwrap()),
            ScalarValue::Int64(2)
        );

        // 2. BEGIN; DROP TABLE; ROLLBACK; -> table + rows + PK index preserved!
        s.execute("BEGIN;").unwrap();
        s.execute("DROP TABLE items;").unwrap();
        s.execute("ROLLBACK;").unwrap();
        assert_eq!(
            first_val(
                s.execute_one("SELECT name FROM items WHERE id = 2;")
                    .unwrap()
            ),
            ScalarValue::Text("beta".into())
        );

        // 3. BEGIN; CREATE TABLE tmp; INSERT; ROLLBACK; -> tmp does not exist (42P01)!
        s.execute("BEGIN;").unwrap();
        s.execute("CREATE TABLE tmp_ghost (k INT PRIMARY KEY);")
            .unwrap();
        s.execute("INSERT INTO tmp_ghost VALUES (1);").unwrap();
        s.execute("ROLLBACK;").unwrap();
        let missing = s.execute("SELECT * FROM tmp_ghost;").unwrap_err();
        assert_eq!(missing.error_code, ErrorCode::UndefinedTable);
        assert_eq!(missing.sqlstate(), "42P01");

        // 4. BEGIN; ALTER TABLE ADD/DROP COLUMN; ROLLBACK; -> schema & rows intact!
        s.execute("BEGIN;").unwrap();
        s.execute("ALTER TABLE items ADD COLUMN extra INT DEFAULT 7;")
            .unwrap();
        s.execute("ALTER TABLE items DROP COLUMN name;").unwrap();
        s.execute("ROLLBACK;").unwrap();
        assert_eq!(
            first_val(
                s.execute_one("SELECT name FROM items WHERE id = 1;")
                    .unwrap()
            ),
            ScalarValue::Text("alpha".into())
        );

        // 5. SAVEPOINT + DDL + ROLLBACK TO SAVEPOINT + COMMIT
        s.execute("BEGIN;").unwrap();
        s.execute("CREATE TABLE keeper (id INT PRIMARY KEY);")
            .unwrap();
        s.execute("SAVEPOINT sp_ddl;").unwrap();
        s.execute("CREATE TABLE discarded (id INT PRIMARY KEY);")
            .unwrap();
        s.execute("ROLLBACK TO SAVEPOINT sp_ddl;").unwrap();
        s.execute("INSERT INTO keeper VALUES (10);").unwrap();
        s.execute("COMMIT;").unwrap();

        assert_eq!(
            first_val(db.execute_one("SELECT id FROM keeper;").unwrap()),
            ScalarValue::Int32(10)
        );
        assert_eq!(
            db.execute("SELECT * FROM discarded;")
                .unwrap_err()
                .error_code,
            ErrorCode::UndefinedTable
        );
    }

    // Reopen from disk and confirm committed transactional DDL persisted cleanly!
    {
        let db = Database::open(&dir, DatabaseConfig::default()).unwrap();
        assert_eq!(
            first_val(db.execute_one("SELECT id FROM keeper;").unwrap()),
            ScalarValue::Int32(10)
        );
        assert_eq!(
            first_val(db.execute_one("SELECT COUNT(*) FROM items;").unwrap()),
            ScalarValue::Int64(2)
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

// =============================================================================
// K5: TOAST / Overflow pages for >8 KB TEXT & BYTEA + UPDATE/DELETE/VACUUM/Recovery
// =============================================================================

#[test]
fn k5_toast_overflow_large_values_crud_vacuum_and_recovery() {
    let dir = temp_db_dir("k5_toast");
    let big_text_1: String = (0..25_000)
        .map(|i| (b'a' + (i % 26) as u8) as char)
        .collect();
    let big_text_2: String = (0..180_000)
        .map(|i| (b'A' + (i % 26) as u8) as char)
        .collect();
    let updated_text: String = (0..65_000)
        .map(|i| (b'0' + (i % 10) as u8) as char)
        .collect();
    let big_bytes: Vec<u8> = (0..40_000).map(|i| (i % 251) as u8).collect();

    {
        let db = Database::open(&dir, DatabaseConfig::default()).unwrap();
        db.execute("CREATE TABLE blobs (id INT PRIMARY KEY, body TEXT NOT NULL, raw BYTEA);")
            .unwrap();

        db.execute_params(
            "INSERT INTO blobs VALUES ($1, $2, $3);",
            &[
                ScalarValue::Int32(1),
                ScalarValue::Text(big_text_1.clone()),
                ScalarValue::Bytes(big_bytes.clone()),
            ],
        )
        .unwrap();
        db.execute_params(
            "INSERT INTO blobs VALUES ($1, $2, NULL);",
            &[ScalarValue::Int32(2), ScalarValue::Text(big_text_2.clone())],
        )
        .unwrap();
        db.execute_params(
            "INSERT INTO blobs VALUES ($1, $2, NULL);",
            &[ScalarValue::Int32(3), ScalarValue::Text(big_text_1.clone())],
        )
        .unwrap();

        // Point lookup via PK index + full seq scan must both resolve overflow stubs cleanly.
        let r1 = db
            .execute_one("SELECT body, raw FROM blobs WHERE id = 1;")
            .unwrap()
            .into_rows()
            .unwrap();
        assert_eq!(r1[0][0], ScalarValue::Text(big_text_1.clone()));
        assert_eq!(r1[0][1], ScalarValue::Bytes(big_bytes.clone()));

        let r2 = db
            .execute_one("SELECT LENGTH(body) FROM blobs WHERE id = 2;")
            .unwrap();
        assert_eq!(first_val(r2), ScalarValue::Int64(180_000));

        // UPDATE and DELETE overflow rows + VACUUM reclaim.
        db.execute_params(
            "UPDATE blobs SET body = $1 WHERE id = 1;",
            &[ScalarValue::Text(updated_text.clone())],
        )
        .unwrap();
        db.execute("DELETE FROM blobs WHERE id = 3;").unwrap();
        db.execute("VACUUM blobs;").unwrap();

        // Drop without checkpoint so WAL replay of OverflowWrite is exercised!
    }

    // Reopen from disk (WAL replay of OverflowWrite + PageVacuum) and verify exact bytes!
    {
        let db = Database::open(&dir, DatabaseConfig::default()).unwrap();
        assert_eq!(
            first_val(db.execute_one("SELECT COUNT(*) FROM blobs;").unwrap()),
            ScalarValue::Int64(2)
        );
        let r1 = db
            .execute_one("SELECT body, raw FROM blobs WHERE id = 1;")
            .unwrap()
            .into_rows()
            .unwrap();
        assert_eq!(r1[0][0], ScalarValue::Text(updated_text));
        assert_eq!(r1[0][1], ScalarValue::Bytes(big_bytes));

        let r2 = db
            .execute_one("SELECT body FROM blobs WHERE id = 2;")
            .unwrap()
            .into_rows()
            .unwrap();
        assert_eq!(r2[0][0], ScalarValue::Text(big_text_2));
    }
    let _ = std::fs::remove_dir_all(&dir);
}

// =============================================================================
// T1, T2, T3, T4, T6: ORDER BY ordinals, NULLS ordering (all sort paths),
//                     VARCHAR(n), strict ISO dates, literal type coercion
// =============================================================================

#[test]
fn t1_t2_t3_t4_t6_sql_correctness_and_type_semantics() {
    let db = Database::open_in_memory_with_config(DatabaseConfig {
        work_mem: 4 * 1024, // Tiny work_mem to exercise external spill sort too!
        ..DatabaseConfig::default()
    })
    .unwrap();

    // T1: ORDER BY ordinal positions + out-of-range error
    db.execute("CREATE TABLE t1 (a INT, b INT);").unwrap();
    db.execute("INSERT INTO t1 VALUES (1, 10), (2, 30), (3, 30), (4, 20);")
        .unwrap();
    let ord_rows = db
        .execute_one("SELECT a, b FROM t1 ORDER BY 2 DESC, 1 ASC;")
        .unwrap()
        .into_rows()
        .unwrap();
    assert_eq!(
        ord_rows,
        vec![
            vec![ScalarValue::Int32(2), ScalarValue::Int32(30)],
            vec![ScalarValue::Int32(3), ScalarValue::Int32(30)],
            vec![ScalarValue::Int32(4), ScalarValue::Int32(20)],
            vec![ScalarValue::Int32(1), ScalarValue::Int32(10)],
        ]
    );
    assert!(db.execute("SELECT a, b FROM t1 ORDER BY 5;").is_err());

    // T2: PostgreSQL NULLS ordering (ASC -> NULLS LAST, DESC -> NULLS FIRST)
    db.execute("CREATE TABLE t2 (k INT, v INT);").unwrap();
    db.execute("INSERT INTO t2 VALUES (1, 10), (2, NULL), (3, 30), (4, 20);")
        .unwrap();

    // DESC default = NULLS FIRST
    let desc_default = db
        .execute_one("SELECT v FROM t2 ORDER BY v DESC;")
        .unwrap()
        .into_rows()
        .unwrap();
    assert_eq!(
        desc_default,
        vec![
            vec![ScalarValue::Null],
            vec![ScalarValue::Int32(30)],
            vec![ScalarValue::Int32(20)],
            vec![ScalarValue::Int32(10)],
        ]
    );

    // DESC NULLS LAST
    let desc_nulls_last = db
        .execute_one("SELECT v FROM t2 ORDER BY v DESC NULLS LAST;")
        .unwrap()
        .into_rows()
        .unwrap();
    assert_eq!(
        desc_nulls_last,
        vec![
            vec![ScalarValue::Int32(30)],
            vec![ScalarValue::Int32(20)],
            vec![ScalarValue::Int32(10)],
            vec![ScalarValue::Null],
        ]
    );

    // Top-N (LIMIT 2) DESC must return [NULL, 30]
    let topn_desc = db
        .execute_one("SELECT v FROM t2 ORDER BY v DESC LIMIT 2;")
        .unwrap()
        .into_rows()
        .unwrap();
    assert_eq!(
        topn_desc,
        vec![vec![ScalarValue::Null], vec![ScalarValue::Int32(30)]]
    );

    // Window function ORDER BY v DESC must put NULL at row_number 1!
    let win_desc = db
        .execute_one("SELECT v, ROW_NUMBER() OVER (ORDER BY v DESC) AS rn FROM t2 ORDER BY rn;")
        .unwrap()
        .into_rows()
        .unwrap();
    assert_eq!(win_desc[0], vec![ScalarValue::Null, ScalarValue::Int64(1)]);
    assert_eq!(
        win_desc[1],
        vec![ScalarValue::Int32(30), ScalarValue::Int64(2)]
    );

    // External spill sort (with 4 KiB work_mem and 300 rows) must also honor DESC NULLS FIRST!
    db.execute("CREATE TABLE spill_nulls (id INT, v INT, pad TEXT);")
        .unwrap();
    {
        let mut s = db.new_session();
        s.execute("BEGIN;").unwrap();
        let pad = "p".repeat(64);
        for i in 1..=250 {
            if i == 125 {
                s.execute(&format!(
                    "INSERT INTO spill_nulls VALUES ({i}, NULL, '{pad}');"
                ))
                .unwrap();
            } else {
                s.execute(&format!(
                    "INSERT INTO spill_nulls VALUES ({i}, {i}, '{pad}');"
                ))
                .unwrap();
            }
        }
        s.execute("COMMIT;").unwrap();
    }
    let spill_rows = db
        .execute_one("SELECT v FROM spill_nulls ORDER BY v DESC;")
        .unwrap()
        .into_rows()
        .unwrap();
    assert_eq!(spill_rows[0][0], ScalarValue::Null);
    assert_eq!(spill_rows[1][0], ScalarValue::Int32(250));

    // T3: VARCHAR(n) enforcement (22001) & CAST truncation
    db.execute("CREATE TABLE vtest (code VARCHAR(3));").unwrap();
    db.execute("INSERT INTO vtest VALUES ('abc'), ('éüñ');")
        .unwrap();
    let trunc_err = db
        .execute("INSERT INTO vtest VALUES ('abcd');")
        .unwrap_err();
    assert_eq!(trunc_err.error_code, ErrorCode::StringDataRightTruncation);
    assert_eq!(trunc_err.sqlstate(), "22001");
    assert_eq!(
        first_val(
            db.execute_one("SELECT CAST('abcdef' AS VARCHAR(2));")
                .unwrap()
        ),
        ScalarValue::Text("ab".into())
    );

    // T4: Strict calendar date/timestamp validation (22008)
    db.execute("CREATE TABLE dtest (d DATE, ts TIMESTAMP);")
        .unwrap();
    db.execute("INSERT INTO dtest VALUES ('2024-02-29', '2024-02-29 23:59:59');")
        .unwrap();
    for bad_sql in [
        "INSERT INTO dtest VALUES ('2024-02-30', NULL);",
        "INSERT INTO dtest VALUES ('2023-02-29', NULL);",
        "INSERT INTO dtest VALUES ('2024-13-01', NULL);",
        "INSERT INTO dtest VALUES (NULL, '2024-01-01 25:00:00');",
    ] {
        let err = db.execute(bad_sql).unwrap_err();
        assert_eq!(
            err.error_code,
            ErrorCode::InvalidDatetime,
            "expected InvalidDatetime for {bad_sql}, got {err:?}"
        );
        assert_eq!(err.sqlstate(), "22008");
    }

    // T6: Cross-type text literal coercion in WHERE, BETWEEN, IN
    db.execute("CREATE TABLE t6 (id INT PRIMARY KEY, d DATE);")
        .unwrap();
    db.execute("INSERT INTO t6 VALUES (1, '2024-01-31'), (2, '2024-02-15'), (3, '2024-03-01');")
        .unwrap();
    assert_eq!(
        first_val(
            db.execute_one("SELECT id FROM t6 WHERE d = '2024-01-31';")
                .unwrap()
        ),
        ScalarValue::Int32(1)
    );
    assert_eq!(
        first_val(db.execute_one("SELECT id FROM t6 WHERE id = '2';").unwrap()),
        ScalarValue::Int32(2)
    );
    assert_eq!(
        first_val(
            db.execute_one("SELECT COUNT(*) FROM t6 WHERE id IN ('1', '3');")
                .unwrap()
        ),
        ScalarValue::Int64(2)
    );
    assert_eq!(
        first_val(
            db.execute_one(
                "SELECT COUNT(*) FROM t6 WHERE d BETWEEN '2024-01-01' AND '2024-02-20';"
            )
            .unwrap()
        ),
        ScalarValue::Int64(2)
    );
}

// =============================================================================
// T5, T7, T8: Txn abort-on-error (25P02), atomic multi-statement, VACUUM FULL
//             disk shrinking, and WAL truncation on CHECKPOINT
// =============================================================================

#[test]
fn t5_t7_t8_txn_abort_space_reclamation_and_wal_truncation() {
    let dir = temp_db_dir("t5_t7_t8");
    {
        let db = Database::open(&dir, DatabaseConfig::default()).unwrap();
        db.execute("CREATE TABLE acct (id INT PRIMARY KEY, pad TEXT NOT NULL);")
            .unwrap();

        // T5a: Defensive COMMIT / ROLLBACK outside a transaction succeed cleanly.
        let mut s = db.new_session();
        s.execute("ROLLBACK;").unwrap();
        s.execute("COMMIT;").unwrap();

        // T5b: Error inside BEGIN puts txn into 25P02 aborted state; COMMIT rolls back!
        s.execute("BEGIN;").unwrap();
        s.execute("INSERT INTO acct VALUES (1, 'ok');").unwrap();
        assert!(s.execute("SELECT 1 / 0;").is_err());
        assert!(s.in_aborted_transaction());
        let blocked = s
            .execute("INSERT INTO acct VALUES (2, 'blocked');")
            .unwrap_err();
        assert_eq!(blocked.error_code, ErrorCode::InFailedTransaction);
        assert_eq!(blocked.sqlstate(), "25P02");
        let commit_res = s.execute_one("COMMIT;").unwrap();
        assert_eq!(
            commit_res,
            QueryResult::Affected {
                command_tag: "ROLLBACK".to_string(),
                rows_affected: 0,
            }
        );
        assert!(!s.in_transaction());
        assert_eq!(
            first_val(db.execute_one("SELECT COUNT(*) FROM acct;").unwrap()),
            ScalarValue::Int64(0)
        );

        // T5c: Atomic multi-statement outside explicit BEGIN rolls back earlier statements on error!
        let batch_err = s
            .execute("INSERT INTO acct VALUES (10, 'first'); SELECT 1 / 0;")
            .unwrap_err();
        assert_eq!(batch_err.error_code, ErrorCode::DivisionByZero);
        assert_eq!(
            first_val(db.execute_one("SELECT COUNT(*) FROM acct;").unwrap()),
            ScalarValue::Int64(0)
        );

        // T7 + T8: Populate ~1.5 MiB of rows + updates so pages.db & dappsql.wal both grow large.
        let pad = "w".repeat(800);
        s.execute("BEGIN;").unwrap();
        for i in 1..=1200 {
            s.execute(&format!("INSERT INTO acct VALUES ({i}, '{pad}');"))
                .unwrap();
        }
        s.execute("COMMIT;").unwrap();
        db.execute("CHECKPOINT;").unwrap();

        let pages_before = std::fs::metadata(dir.join("pages.db")).unwrap().len();
        assert!(
            pages_before > 400_000,
            "expected >400 KiB pages.db before VACUUM FULL, got {pages_before}"
        );

        // Delete 95% of rows (leaving 60 surviving rows spread across the table).
        db.execute("DELETE FROM acct WHERE id > 60;").unwrap();
        let wal_before_ckpt = std::fs::metadata(dir.join("dappsql.wal")).unwrap().len();
        assert!(
            wal_before_ckpt > 10_000,
            "expected grown WAL before VACUUM FULL / CHECKPOINT, got {wal_before_ckpt}"
        );

        // T7: VACUUM FULL compacts surviving rows to page 1..N and shrinks pages.db!
        db.execute("VACUUM FULL acct;").unwrap();
        let pages_after = std::fs::metadata(dir.join("pages.db")).unwrap().len();
        assert!(
            pages_after < pages_before / 3,
            "VACUUM FULL must shrink pages.db dramatically (before={pages_before}, after={pages_after})"
        );
        assert_eq!(
            first_val(db.execute_one("SELECT COUNT(*) FROM acct;").unwrap()),
            ScalarValue::Int64(60)
        );
        assert_eq!(
            first_val(
                db.execute_one("SELECT id FROM acct WHERE id = 60;")
                    .unwrap()
            ),
            ScalarValue::Int32(60)
        );

        // T8: CHECKPOINT truncates dappsql.wal down to a tiny single Checkpoint v2 record!
        db.execute("CHECKPOINT;").unwrap();
        let wal_after_ckpt = std::fs::metadata(dir.join("dappsql.wal")).unwrap().len();
        assert!(
            wal_after_ckpt < 512,
            "CHECKPOINT must truncate WAL to <512 bytes, got {wal_after_ckpt}"
        );
    }

    // Reopen after WAL truncation: MVCC CLOG watermark in Checkpoint v2 must keep all 60 rows visible!
    {
        let db = Database::open(&dir, DatabaseConfig::default()).unwrap();
        assert_eq!(
            first_val(db.execute_one("SELECT COUNT(*) FROM acct;").unwrap()),
            ScalarValue::Int64(60)
        );
        // Standalone TRUNCATE must shrink pages.db all the way to 0 bytes!
        db.execute("TRUNCATE TABLE acct;").unwrap();
        let pages_truncated = std::fs::metadata(dir.join("pages.db")).unwrap().len();
        assert_eq!(
            pages_truncated, 0,
            "standalone TRUNCATE should shrink pages.db to 0 bytes"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

// =============================================================================
// T9, T10, and Medium Fixes: statement_timeout, wire CancelRequest, JOIN ON
// pushdown, LIKE ESCAPE, TRIM/SUBSTRING/LEFT/RIGHT/math domain, Unicode idents,
// MySQL IF/LAST_INSERT_ID/ENGINE=InnoDB, 42P01, SELECT * without FROM
// =============================================================================

#[test]
fn t9_t10_and_medium_fixes_end_to_end() {
    let db = Database::open_in_memory().unwrap();

    // T10: JOIN ON single-side predicate pushdown (`a.id < 5` pushed to IndexScan!)
    db.execute("CREATE TABLE j (id INT PRIMARY KEY, g INT NOT NULL);")
        .unwrap();
    {
        let mut s = db.new_session();
        s.execute("BEGIN;").unwrap();
        for i in 1..=1000 {
            s.execute(&format!("INSERT INTO j VALUES ({i}, {});", i % 50))
                .unwrap();
        }
        s.execute("COMMIT;").unwrap();
    }
    let explain = match db
        .execute_one("EXPLAIN SELECT a.id, b.id FROM j a JOIN j b ON a.g = b.g AND a.id < 5;")
        .unwrap()
    {
        QueryResult::Explain(s) => s,
        other => panic!("expected Explain, got {other:?}"),
    };
    assert!(
        explain.contains("IndexScan"),
        "expected T10 JOIN ON predicate pushdown to use IndexScan, got:\n{explain}"
    );
    let join_cnt = first_val(
        db.execute_one("SELECT COUNT(*) FROM j a JOIN j b ON a.g = b.g AND a.id < 5;")
            .unwrap(),
    );
    // 4 rows on left (id=1..4 -> g=1..4), each matches 20 rows on right => 80 pairs.
    assert_eq!(join_cnt, ScalarValue::Int64(80));

    // T9a: SET / SHOW statement_timeout cancels slow query with 57014
    {
        let mut s = db.new_session();
        s.execute("SET statement_timeout = '25ms';").unwrap();
        assert_eq!(
            first_val(s.execute_one("SHOW statement_timeout;").unwrap()),
            ScalarValue::Text("25ms".into())
        );
        let timeout_err = s
            .execute("SELECT COUNT(*) FROM j a, j b, j c WHERE a.id + b.id + c.id > 0;")
            .unwrap_err();
        assert_eq!(timeout_err.error_code, ErrorCode::QueryCanceled);
        assert_eq!(timeout_err.sqlstate(), "57014");
    }

    // T9b: Live TCP wire CancelRequest cancels an active query with SQLSTATE 57014
    {
        let server = PgWireServer::bind("127.0.0.1:0", db.clone(), 16).unwrap();
        let addr = server.local_addr().to_string();
        let shutdown = server.shutdown_handle();
        let srv_thread = thread::spawn(move || {
            let _ = server.serve();
        });

        let (mut sock, backend_pid, backend_secret) = pg_connect_root_with_key(&addr);
        // Launch heavy 3-way cross join (1000^3 pairs!) in a background thread.
        let addr_clone = addr.clone();
        let cancel_thread = thread::spawn(move || {
            thread::sleep(Duration::from_millis(60));
            pg_send_cancel(&addr_clone, backend_pid, backend_secret);
        });
        let err_sqlstate = pg_simple_query(
            &mut sock,
            "SELECT COUNT(*) FROM j a, j b, j c WHERE a.id + b.id + c.id > 0;",
        )
        .unwrap_err();
        cancel_thread.join().unwrap();
        assert_eq!(err_sqlstate, "57014");

        // Connection stays alive and usable after cancellation!
        pg_simple_query(&mut sock, "SELECT 1;").unwrap();

        drop(sock);
        shutdown.store(true, Ordering::Release);
        let _ = srv_thread.join();
    }

    // Medium fixes: LIKE escape, TRIM chars, SUBSTRING start<=0, LEFT/RIGHT negative, math domain
    assert_eq!(
        first_val(db.execute_one(r"SELECT 'a_c' LIKE 'a\_c';").unwrap()),
        ScalarValue::Bool(true)
    );
    assert_eq!(
        first_val(db.execute_one(r"SELECT 'abc' LIKE 'a\_c';").unwrap()),
        ScalarValue::Bool(false)
    );
    assert_eq!(
        first_val(
            db.execute_one("SELECT 'a%b' LIKE 'a!%b' ESCAPE '!';")
                .unwrap()
        ),
        ScalarValue::Bool(true)
    );
    assert_eq!(
        first_val(
            db.execute_one("SELECT 'axxxb' LIKE 'a!%b' ESCAPE '!';")
                .unwrap()
        ),
        ScalarValue::Bool(false)
    );
    assert_eq!(
        first_val(db.execute_one("SELECT LTRIM('xxabc', 'x');").unwrap()),
        ScalarValue::Text("abc".into())
    );
    assert_eq!(
        first_val(db.execute_one("SELECT RTRIM('abcxx', 'x');").unwrap()),
        ScalarValue::Text("abc".into())
    );
    assert_eq!(
        first_val(db.execute_one("SELECT TRIM('xyabcxy', 'xy');").unwrap()),
        ScalarValue::Text("abc".into())
    );
    assert_eq!(
        first_val(db.execute_one("SELECT SUBSTRING('hello', 0, 3);").unwrap()),
        ScalarValue::Text("he".into())
    );
    assert_eq!(
        first_val(db.execute_one("SELECT LEFT('hello', -2);").unwrap()),
        ScalarValue::Text("hel".into())
    );
    assert_eq!(
        first_val(db.execute_one("SELECT RIGHT('hello', -2);").unwrap()),
        ScalarValue::Text("llo".into())
    );
    let sqrt_err = db.execute("SELECT SQRT(-1);").unwrap_err();
    assert_eq!(sqrt_err.error_code, ErrorCode::MathDomainError);
    assert_eq!(sqrt_err.sqlstate(), "2201E");
    let ln_err = db.execute("SELECT LN(0);").unwrap_err();
    assert_eq!(ln_err.error_code, ErrorCode::MathDomainError);
    assert_eq!(ln_err.sqlstate(), "2201E");

    // Standard SQL scalar helpers
    assert_eq!(
        first_val(
            db.execute_one("SELECT GREATEST(3, 9, 5), LEAST(3, 9, 5);")
                .unwrap()
        ),
        ScalarValue::Int32(9)
    );
    assert_eq!(
        first_val(
            db.execute_one("SELECT SPLIT_PART('a,b,c', ',', 2);")
                .unwrap()
        ),
        ScalarValue::Text("b".into())
    );
    assert_eq!(
        first_val(
            db.execute_one("SELECT CONCAT_WS('-', 'x', NULL, 'y');")
                .unwrap()
        ),
        ScalarValue::Text("x-y".into())
    );
    assert_eq!(
        first_val(db.execute_one("SELECT LPAD('7', 3, '0');").unwrap()),
        ScalarValue::Text("007".into())
    );
    assert_eq!(
        first_val(db.execute_one("SELECT REVERSE('abc');").unwrap()),
        ScalarValue::Text("cba".into())
    );

    // Unicode unquoted identifiers (`ünï`)
    db.execute("CREATE TABLE ünï (v INT);").unwrap();
    db.execute("INSERT INTO ünï VALUES (77);").unwrap();
    assert_eq!(
        first_val(db.execute_one("SELECT v FROM ünï;").unwrap()),
        ScalarValue::Int32(77)
    );

    // SELECT * without FROM -> 42601; missing table -> 42P01
    let star_err = db.execute("SELECT *;").unwrap_err();
    assert_eq!(star_err.sqlstate(), "42601");
    let missing_err = db.execute("SELECT * FROM no_such_table_xyz;").unwrap_err();
    assert_eq!(missing_err.error_code, ErrorCode::UndefinedTable);
    assert_eq!(missing_err.sqlstate(), "42P01");

    // MySQL ergonomics: IF(), LAST_INSERT_ID(), ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    let mut s = db.new_session();
    s.execute(
        "CREATE TABLE mysql_t (id INT AUTO_INCREMENT PRIMARY KEY, label VARCHAR(16)) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;",
    )
    .unwrap();
    s.execute("INSERT INTO mysql_t (label) VALUES ('first'), ('second');")
        .unwrap();
    assert_eq!(
        first_val(s.execute_one("SELECT LAST_INSERT_ID();").unwrap()),
        ScalarValue::Int64(2)
    );
    assert_eq!(
        first_val(s.execute_one("SELECT IF(1 < 2, 'yes', 1 / 0);").unwrap()),
        ScalarValue::Text("yes".into())
    );
}

// =============================================================================
// Minimal PG v3 wire helpers for live TCP tests
// =============================================================================

#[cfg(unix)]
fn pg_connect_root(addr: &str) -> TcpStream {
    pg_connect_root_with_key(addr).0
}

fn pg_connect_root_with_key(addr: &str) -> (TcpStream, u32, u32) {
    let mut stream = TcpStream::connect(addr).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(30)))
        .unwrap();
    let mut body = Vec::new();
    body.extend_from_slice(&196_608u32.to_be_bytes());
    body.extend_from_slice(b"user\0root\0database\0dappsql\0\0");
    let len = (body.len() + 4) as u32;
    stream.write_all(&len.to_be_bytes()).unwrap();
    stream.write_all(&body).unwrap();
    stream.flush().unwrap();

    let mut pid = 0u32;
    let mut secret = 0u32;
    loop {
        let mut hdr = [0u8; 5];
        stream.read_exact(&mut hdr).unwrap();
        let mlen = u32::from_be_bytes([hdr[1], hdr[2], hdr[3], hdr[4]]) as usize;
        let mut payload = vec![0u8; mlen - 4];
        stream.read_exact(&mut payload).unwrap();
        match hdr[0] {
            b'K' if payload.len() >= 8 => {
                pid = u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]);
                secret = u32::from_be_bytes([payload[4], payload[5], payload[6], payload[7]]);
            }
            b'Z' => break,
            b'E' => panic!("startup error: {}", String::from_utf8_lossy(&payload)),
            _ => {}
        }
    }
    (stream, pid, secret)
}

fn pg_send_cancel(addr: &str, pid: u32, secret: u32) {
    let mut s = TcpStream::connect(addr).unwrap();
    let mut pkt = [0u8; 16];
    pkt[0..4].copy_from_slice(&16u32.to_be_bytes());
    pkt[4..8].copy_from_slice(&80_877_102u32.to_be_bytes());
    pkt[8..12].copy_from_slice(&pid.to_be_bytes());
    pkt[12..16].copy_from_slice(&secret.to_be_bytes());
    s.write_all(&pkt).unwrap();
    s.flush().unwrap();
}

fn pg_simple_query(stream: &mut TcpStream, sql: &str) -> Result<(), String> {
    let mut msg = Vec::with_capacity(sql.len() + 6);
    msg.push(b'Q');
    msg.extend_from_slice(&((sql.len() + 5) as u32).to_be_bytes());
    msg.extend_from_slice(sql.as_bytes());
    msg.push(0);
    stream.write_all(&msg).unwrap();
    stream.flush().unwrap();

    let mut err_code: Option<String> = None;
    loop {
        let mut hdr = [0u8; 5];
        stream.read_exact(&mut hdr).unwrap();
        let mlen = u32::from_be_bytes([hdr[1], hdr[2], hdr[3], hdr[4]]) as usize;
        let mut payload = vec![0u8; mlen - 4];
        stream.read_exact(&mut payload).unwrap();
        match hdr[0] {
            b'E' => {
                let mut i = 0;
                while i < payload.len() && payload[i] != 0 {
                    let field = payload[i];
                    i += 1;
                    let start = i;
                    while i < payload.len() && payload[i] != 0 {
                        i += 1;
                    }
                    let val = String::from_utf8_lossy(&payload[start..i]).to_string();
                    i += 1;
                    if field == b'C' {
                        err_code = Some(val);
                    }
                }
            }
            b'Z' => break,
            _ => {}
        }
    }
    match err_code {
        Some(code) => Err(code),
        None => Ok(()),
    }
}
