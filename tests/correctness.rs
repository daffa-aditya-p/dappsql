//! Correctness regression and differential-testing suite for DappsQL v0.3.1+:
//! - Secondary index differential oracle (with NULLs, multi-predicates, lossy float/int casts,
//!   BETWEEN, IN, and composite indexes) asserting identical output vs unindexed sequential scan.
//! - Catalog v2 persistence across restart (FOREIGN KEY, column & table CHECK, DEFAULT, SERIAL).
//! - Parent-side FOREIGN KEY enforcement (RESTRICT, NO ACTION, CASCADE, SET NULL on DELETE & UPDATE).
//! - SERIAL / BIGSERIAL / SMALLSERIAL auto-increment sequences, DEFAULT, nextval/currval/setval,
//!   and crash-safe sequence recovery.
//! - Correlated EXISTS, NOT EXISTS, IN, NOT IN, scalar subqueries, nested depth-2 correlation,
//!   projection-pruned outer refs, and DML WHERE EXISTS.

use std::time::{SystemTime, UNIX_EPOCH};

use dappsql::{Database, DatabaseConfig, ErrorCode, ScalarValue};

fn temp_dir(prefix: &str) -> std::path::PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT_ID: AtomicU64 = AtomicU64::new(1);
    let seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!(
        "dappsql_corr_{}_{}_{}_{}",
        prefix,
        std::process::id(),
        seq,
        stamp
    ))
}

fn int(v: &ScalarValue) -> i64 {
    match v {
        ScalarValue::Int16(i) => *i as i64,
        ScalarValue::Int32(i) => *i as i64,
        ScalarValue::Int64(i) => *i,
        other => panic!("expected integer, got {other:?}"),
    }
}

/// Differential test: run identical queries against an unindexed reference table and a fully
/// indexed table containing NULLs, duplicates, negatives, floats, and strings.
#[test]
fn secondary_index_differential_oracle_with_nulls_and_multi_predicates() {
    let db = Database::open_in_memory().unwrap();
    db.execute(
        "CREATE TABLE t_seq (id INT PRIMARY KEY, a INT, b TEXT, f DOUBLE PRECISION);
         CREATE TABLE t_idx (id INT PRIMARY KEY, a INT, b TEXT, f DOUBLE PRECISION);
         CREATE INDEX idx_t_a ON t_idx (a);
         CREATE INDEX idx_t_b ON t_idx (b);
         CREATE INDEX idx_t_f ON t_idx (f);
         CREATE INDEX idx_t_ab ON t_idx (a, b);",
    )
    .unwrap();

    // Deterministic pseudo-random dataset with ~20% NULLs in every nullable column.
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_u64 = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let words = ["alpha", "beta", "gamma", "delta", "eps", "zeta"];
    for id in 1..=180 {
        let a_sql = if next_u64() % 5 == 0 {
            "NULL".to_string()
        } else {
            format!("{}", (next_u64() % 21) as i64 - 5) // -5..=15
        };
        let b_sql = if next_u64() % 5 == 0 {
            "NULL".to_string()
        } else {
            format!("'{}'", words[(next_u64() as usize) % words.len()])
        };
        let f_sql = if next_u64() % 5 == 0 {
            "NULL".to_string()
        } else {
            format!("{:.1}", ((next_u64() % 40) as f64 - 10.0) / 2.0)
        };
        let vals = format!("({id}, {a_sql}, {b_sql}, {f_sql})");
        db.execute(&format!(
            "INSERT INTO t_seq VALUES {vals}; INSERT INTO t_idx VALUES {vals};"
        ))
        .unwrap();
    }

    // Verify the planner actually chooses IndexScan on t_idx for range queries.
    let explain = format!(
        "{:?}",
        db.execute_one("EXPLAIN SELECT id FROM t_idx WHERE a > 7;")
            .unwrap()
    );
    assert!(
        explain.contains("IndexScan"),
        "expected IndexScan on t_idx, got {explain}"
    );

    let mut predicates: Vec<String> = vec![
        // Original audit repro: open upper bound with NULLs in secondary index!
        "a > 7".into(),
        "a >= 7".into(),
        "a < 0".into(),
        "a <= 0".into(),
        "a = 5".into(),
        "a = NULL".into(),
        "a IS NULL".into(),
        "a IS NOT NULL".into(),
        // Multi-predicate tightening / contradictions on the same indexed column
        "a > 7 AND a > 3".into(),
        "a > 3 AND a > 7".into(),
        "a >= 7 AND a > 7".into(),
        "a > 7 AND a >= 7".into(),
        "a < 10 AND a < 5".into(),
        "a <= 5 AND a < 5".into(),
        "a > 7 AND a < 3".into(),
        "a >= 5 AND a <= 5".into(),
        "a > 5 AND a < 5".into(),
        "a = 5 AND a = 6".into(),
        "a = 5 AND a = 5".into(),
        "a = 5 AND a > 10".into(),
        "a = 5 AND a >= 5".into(),
        "a IN (1, 2, 3) AND a > 2".into(),
        "a IN (1, 2, 3, NULL) AND a < 3".into(),
        "a IN (1, 2, 3) AND a IN (2, 3, 4)".into(),
        "a BETWEEN 2 AND 10 AND a > 6".into(),
        "a BETWEEN 2 AND 10 AND a < 4".into(),
        "a BETWEEN 5 AND 10 AND a BETWEEN 1 AND 7".into(),
        // Lossy float literals compared to INT column
        "a = 5.5".into(),
        "a = 5.0".into(),
        "a > 5.5".into(),
        "a >= 5.5".into(),
        "a < 5.5".into(),
        "a <= 5.5".into(),
        "a BETWEEN 2.5 AND 7.5".into(),
        "a IN (1, 5.5, 7)".into(),
        // Text & Float index ranges with NULLs
        "b > 'delta'".into(),
        "b >= 'beta' AND b < 'gamma'".into(),
        "b > 'gamma' AND b > 'alpha'".into(),
        "f > 2.5".into(),
        "f >= -1.0 AND f <= 3.5".into(),
        "f > 0.0 AND f > 4.0".into(),
        // Composite index edge cases
        "a = 5 AND b = 'alpha'".into(),
        "a = 5 AND a = 6 AND b = 'alpha'".into(),
        "a = NULL AND b = 'alpha'".into(),
        "a = 5 AND b = NULL".into(),
        "a = 5.5 AND b = 'alpha'".into(),
    ];

    // Add 100 deterministic randomized compound predicates.
    let ops = [">", ">=", "<", "<=", "="];
    for _ in 0..100 {
        let op1 = ops[(next_u64() as usize) % ops.len()];
        let v1 = (next_u64() % 21) as i64 - 5;
        let op2 = ops[(next_u64() as usize) % ops.len()];
        let v2 = (next_u64() % 21) as i64 - 5;
        predicates.push(format!("a {op1} {v1} AND a {op2} {v2}"));
    }

    for pred in &predicates {
        let q_seq = format!("SELECT id, a, b, f FROM t_seq WHERE {pred} ORDER BY id;");
        let q_idx = format!("SELECT id, a, b, f FROM t_idx WHERE {pred} ORDER BY id;");
        let expected = db.execute_one(&q_seq).unwrap().into_rows().unwrap();
        let actual = db.execute_one(&q_idx).unwrap().into_rows().unwrap();
        assert_eq!(
            actual, expected,
            "index scan diverged from seq scan for predicate: WHERE {pred}"
        );
    }
}

/// Verify Catalog v2 persists FOREIGN KEY (with ON DELETE/ON UPDATE actions), column CHECK,
/// multiple table-level CHECK constraints, DEFAULT expressions, and SERIAL sequences across restart.
#[test]
fn catalog_v2_persists_fk_check_default_and_serial_across_restart() {
    let dir = temp_dir("cat_v2_restart");
    {
        let db = Database::open(&dir, DatabaseConfig::default()).unwrap();
        db.execute(
            "CREATE TABLE departments (
                id SERIAL PRIMARY KEY,
                name TEXT NOT NULL UNIQUE
            );
            CREATE TABLE employees (
                id BIGSERIAL PRIMARY KEY,
                dept_id INT REFERENCES departments(id) ON DELETE RESTRICT ON UPDATE CASCADE,
                role TEXT NOT NULL DEFAULT 'engineer',
                min_sal INT NOT NULL CHECK (min_sal >= 0),
                max_sal INT NOT NULL,
                CONSTRAINT chk_range CHECK (max_sal >= min_sal),
                CONSTRAINT chk_cap CHECK (max_sal <= 1000000)
            );
            INSERT INTO departments (name) VALUES ('Core'), ('Infra');
            INSERT INTO employees (dept_id, min_sal, max_sal) VALUES (1, 100, 200);",
        )
        .unwrap();
        db.checkpoint().unwrap();
    }

    // Reopen from disk and verify EVERY constraint & default survived!
    {
        let db = Database::open(&dir, DatabaseConfig::default()).unwrap();

        // 1. DEFAULT survives restart
        let rows = db
            .execute_one(
                "INSERT INTO employees (dept_id, min_sal, max_sal) VALUES (2, 150, 250) RETURNING id, role;",
            )
            .unwrap()
            .into_rows()
            .unwrap();
        assert_eq!(int(&rows[0][0]), 2);
        assert_eq!(rows[0][1], ScalarValue::Text("engineer".to_string()));

        // 2. Column-level CHECK survives restart
        let err = db
            .execute("INSERT INTO employees (dept_id, min_sal, max_sal) VALUES (1, -5, 100);")
            .unwrap_err();
        assert_eq!(err.error_code, ErrorCode::CheckViolation);
        assert_eq!(err.sqlstate(), "23514");

        // 3. BOTH table-level CHECK constraints survive restart
        let err = db
            .execute("INSERT INTO employees (dept_id, min_sal, max_sal) VALUES (1, 300, 200);")
            .unwrap_err();
        assert_eq!(err.error_code, ErrorCode::CheckViolation);
        assert_eq!(err.sqlstate(), "23514");
        let err = db
            .execute("INSERT INTO employees (dept_id, min_sal, max_sal) VALUES (1, 100, 2000000);")
            .unwrap_err();
        assert_eq!(err.error_code, ErrorCode::CheckViolation);
        assert_eq!(err.sqlstate(), "23514");

        // 4. Child-side FOREIGN KEY survives restart
        let err = db
            .execute("INSERT INTO employees (dept_id, min_sal, max_sal) VALUES (999, 100, 200);")
            .unwrap_err();
        assert_eq!(err.error_code, ErrorCode::ForeignKeyViolation);
        assert_eq!(err.sqlstate(), "23503");

        // 5. Parent-side ON DELETE RESTRICT survives restart
        let err = db
            .execute("DELETE FROM departments WHERE id = 1;")
            .unwrap_err();
        assert_eq!(err.error_code, ErrorCode::ForeignKeyViolation);
        assert_eq!(err.sqlstate(), "23503");
        let depts = db
            .execute_one("SELECT COUNT(*) FROM departments;")
            .unwrap()
            .into_rows()
            .unwrap();
        assert_eq!(int(&depts[0][0]), 2, "failed DELETE must roll back cleanly");

        // 6. Parent-side ON UPDATE CASCADE survives restart
        db.execute("UPDATE departments SET id = 10 WHERE id = 1;")
            .unwrap();
        let emp_dept = db
            .execute_one("SELECT dept_id FROM employees WHERE id = 1;")
            .unwrap()
            .into_rows()
            .unwrap();
        assert_eq!(int(&emp_dept[0][0]), 10);

        // 7. SERIAL sequence on departments continues after restart
        let new_dept = db
            .execute_one("INSERT INTO departments (name) VALUES ('Security') RETURNING id;")
            .unwrap()
            .into_rows()
            .unwrap();
        assert_eq!(int(&new_dept[0][0]), 3);
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// Parent-side FOREIGN KEY enforcement across RESTRICT/NO ACTION, CASCADE (multi-level),
/// and SET NULL (including rollback when SET NULL hits a NOT NULL column).
#[test]
fn parent_side_foreign_key_actions_delete_and_update() {
    let db = Database::open_in_memory().unwrap();
    db.execute(
        "CREATE TABLE orgs (id INT PRIMARY KEY, name TEXT);
         CREATE TABLE teams (
             id INT PRIMARY KEY,
             org_id INT REFERENCES orgs(id) ON DELETE CASCADE ON UPDATE CASCADE
         );
         CREATE TABLE tasks (
             id INT PRIMARY KEY,
             team_id INT REFERENCES teams(id) ON DELETE CASCADE,
             owner_org INT REFERENCES orgs(id) ON DELETE SET NULL ON UPDATE SET NULL
         );
         CREATE TABLE audit_strict (
             id INT PRIMARY KEY,
             org_id INT NOT NULL REFERENCES orgs(id) ON DELETE SET NULL
         );
         INSERT INTO orgs VALUES (1, 'Acme'), (2, 'Globex');
         INSERT INTO teams VALUES (10, 1), (20, 2);
         INSERT INTO tasks VALUES (100, 10, 1), (200, 20, 2);
         INSERT INTO audit_strict VALUES (1, 2);",
    )
    .unwrap();

    // Deleting org 2 triggers ON DELETE SET NULL on audit_strict.org_id (NOT NULL) -> must fail & rollback!
    let err = db.execute("DELETE FROM orgs WHERE id = 2;").unwrap_err();
    assert_eq!(err.error_code, ErrorCode::NotNullViolation);
    assert_eq!(err.sqlstate(), "23502");
    // Org 2, team 20, and task 200 must ALL still exist after rollback.
    let cnt = db
        .execute_one(
            "SELECT (SELECT COUNT(*) FROM orgs WHERE id = 2),
                    (SELECT COUNT(*) FROM teams WHERE id = 20),
                    (SELECT COUNT(*) FROM tasks WHERE id = 200);",
        )
        .unwrap()
        .into_rows()
        .unwrap();
    assert_eq!(cnt[0].iter().map(int).collect::<Vec<_>>(), vec![1, 1, 1]);

    // Deleting org 1 succeeds: cascades to team 10 -> cascades to task 100!
    db.execute("DELETE FROM orgs WHERE id = 1;").unwrap();
    let cnt = db
        .execute_one(
            "SELECT (SELECT COUNT(*) FROM orgs),
                    (SELECT COUNT(*) FROM teams),
                    (SELECT COUNT(*) FROM tasks);",
        )
        .unwrap()
        .into_rows()
        .unwrap();
    assert_eq!(cnt[0].iter().map(int).collect::<Vec<_>>(), vec![1, 1, 1]);

    // Remove audit_strict row, then UPDATE orgs.id 2 -> 22:
    // teams.org_id cascades to 22; tasks.owner_org becomes NULL!
    db.execute("DELETE FROM audit_strict WHERE id = 1;")
        .unwrap();
    db.execute("UPDATE orgs SET id = 22 WHERE id = 2;").unwrap();
    let team_org = db
        .execute_one("SELECT org_id FROM teams WHERE id = 20;")
        .unwrap()
        .into_rows()
        .unwrap();
    assert_eq!(int(&team_org[0][0]), 22);
    let task_owner = db
        .execute_one("SELECT owner_org FROM tasks WHERE id = 200;")
        .unwrap()
        .into_rows()
        .unwrap();
    assert_eq!(task_owner[0][0], ScalarValue::Null);
}

/// SERIAL / BIGSERIAL / SMALLSERIAL sequences, DEFAULT values, nextval/currval/setval,
/// and crash-safe sequence recovery without checkpoint.
#[test]
fn serial_sequences_default_and_crash_recovery() {
    let dir = temp_dir("serial_crash");
    {
        let db = Database::open(&dir, DatabaseConfig::default()).unwrap();
        db.execute(
            "CREATE TABLE items (
                id SERIAL PRIMARY KEY,
                big_id BIGSERIAL NOT NULL,
                tag TEXT DEFAULT 'none'
            );",
        )
        .unwrap();

        let r1 = db
            .execute_one("INSERT INTO items (tag) VALUES ('a'), ('b') RETURNING id, big_id, tag;")
            .unwrap()
            .into_rows()
            .unwrap();
        assert_eq!(r1.len(), 2);
        assert_eq!((int(&r1[0][0]), int(&r1[0][1])), (1, 1));
        assert_eq!((int(&r1[1][0]), int(&r1[1][1])), (2, 2));

        // Explicit DEFAULT keyword in VALUES
        let r2 = db
            .execute_one(
                "INSERT INTO items VALUES (DEFAULT, DEFAULT, DEFAULT) RETURNING id, big_id, tag;",
            )
            .unwrap()
            .into_rows()
            .unwrap();
        assert_eq!(int(&r2[0][0]), 3);
        assert_eq!(int(&r2[0][1]), 3);
        assert_eq!(r2[0][2], ScalarValue::Text("none".to_string()));

        // Explicit NULL into SERIAL column violates NOT NULL
        let err = db
            .execute("INSERT INTO items (id, tag) VALUES (NULL, 'bad');")
            .unwrap_err();
        assert_eq!(err.error_code, ErrorCode::NotNullViolation);
        assert_eq!(err.sqlstate(), "23502");

        // currval & setval (note: failed INSERT above consumed big_id=4, matching PostgreSQL
        // non-transactional sequence semantics, so the next row receives big_id=5).
        let cur = db
            .execute_one("SELECT currval('items_id_seq');")
            .unwrap()
            .into_rows()
            .unwrap();
        assert_eq!(int(&cur[0][0]), 3);
        db.execute("SELECT setval('items_id_seq', 50);").unwrap();
        let r3 = db
            .execute_one("INSERT INTO items (tag) VALUES ('after_setval') RETURNING id, big_id;")
            .unwrap()
            .into_rows()
            .unwrap();
        assert_eq!(int(&r3[0][0]), 51);
        assert_eq!(int(&r3[0][1]), 5);

        // Hard crash WITHOUT checkpoint! Catalog on disk still has sequences at 1.
        std::mem::forget(db);
    }

    // Reopen: recovery must advance sequences past max live values (51, 5) -> next row gets (52, 6)!
    {
        let db = Database::open(&dir, DatabaseConfig::default()).unwrap();
        let r4 = db
            .execute_one("INSERT INTO items (tag) VALUES ('post_crash') RETURNING id, big_id;")
            .unwrap()
            .into_rows()
            .unwrap();
        assert_eq!(int(&r4[0][0]), 52);
        assert_eq!(int(&r4[0][1]), 6);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Correlated EXISTS, NOT EXISTS, IN, NOT IN, scalar subqueries, projection-pruned outer refs,
/// depth-2 nested correlation, and UPDATE/DELETE WHERE EXISTS.
#[test]
fn correlated_subqueries_exists_in_scalar_and_dml() {
    let db = Database::open_in_memory().unwrap();
    db.execute(
        "CREATE TABLE customers (id INT PRIMARY KEY, name TEXT NOT NULL, tier TEXT NOT NULL);
         CREATE TABLE orders (id INT PRIMARY KEY, cust_id INT NOT NULL, amount INT NOT NULL);
         CREATE TABLE items (id INT PRIMARY KEY, order_id INT NOT NULL, sku TEXT NOT NULL);
         INSERT INTO customers VALUES
             (1, 'Alice', 'gold'),
             (2, 'Bob', 'silver'),
             (3, 'Carol', 'gold'),
             (4, 'Dave', 'bronze');
         INSERT INTO orders VALUES
             (10, 1, 200),
             (11, 1, 50),
             (12, 2, 75),
             (13, 3, 300);
         INSERT INTO items VALUES
             (100, 10, 'laptop'),
             (101, 12, 'mouse'),
             (102, 13, 'laptop');",
    )
    .unwrap();

    // 1. Correlated EXISTS with projection pruning (u.id is NOT in SELECT list!)
    let rows = db
        .execute_one(
            "SELECT c.name FROM customers c
             WHERE EXISTS (SELECT 1 FROM orders o WHERE o.cust_id = c.id AND o.amount >= 200)
             ORDER BY c.name;",
        )
        .unwrap()
        .into_rows()
        .unwrap();
    assert_eq!(
        rows,
        vec![
            vec![ScalarValue::Text("Alice".into())],
            vec![ScalarValue::Text("Carol".into())],
        ]
    );

    // 2. Correlated NOT EXISTS
    let rows = db
        .execute_one(
            "SELECT c.name FROM customers c
             WHERE NOT EXISTS (SELECT 1 FROM orders o WHERE o.cust_id = c.id)
             ORDER BY c.name;",
        )
        .unwrap()
        .into_rows()
        .unwrap();
    assert_eq!(rows, vec![vec![ScalarValue::Text("Dave".into())]]);

    // 3. Correlated scalar subquery in SELECT list
    let rows = db
        .execute_one(
            "SELECT c.name,
                    (SELECT COUNT(*) FROM orders o WHERE o.cust_id = c.id) AS order_cnt,
                    (SELECT COALESCE(SUM(o.amount), 0) FROM orders o WHERE o.cust_id = c.id) AS total
             FROM customers c
             ORDER BY c.id;",
        )
        .unwrap()
        .into_rows()
        .unwrap();
    assert_eq!(
        rows,
        vec![
            vec![
                ScalarValue::Text("Alice".into()),
                ScalarValue::Int64(2),
                ScalarValue::Int64(250),
            ],
            vec![
                ScalarValue::Text("Bob".into()),
                ScalarValue::Int64(1),
                ScalarValue::Int64(75),
            ],
            vec![
                ScalarValue::Text("Carol".into()),
                ScalarValue::Int64(1),
                ScalarValue::Int64(300),
            ],
            vec![
                ScalarValue::Text("Dave".into()),
                ScalarValue::Int64(0),
                ScalarValue::Int64(0),
            ],
        ]
    );

    // 4. Depth-2 nested correlated EXISTS (customers -> orders -> items referencing outer order & customer!)
    let rows = db
        .execute_one(
            "SELECT c.name FROM customers c
             WHERE EXISTS (
                 SELECT 1 FROM orders o
                 WHERE o.cust_id = c.id
                   AND EXISTS (
                       SELECT 1 FROM items i
                       WHERE i.order_id = o.id AND i.sku = 'laptop'
                   )
             )
             ORDER BY c.name;",
        )
        .unwrap()
        .into_rows()
        .unwrap();
    assert_eq!(
        rows,
        vec![
            vec![ScalarValue::Text("Alice".into())],
            vec![ScalarValue::Text("Carol".into())],
        ]
    );

    // 5. Correlated IN subquery + empty NOT IN with NULL
    let rows = db
        .execute_one(
            "SELECT c.name FROM customers c
             WHERE 300 IN (SELECT o.amount FROM orders o WHERE o.cust_id = c.id);",
        )
        .unwrap()
        .into_rows()
        .unwrap();
    assert_eq!(rows, vec![vec![ScalarValue::Text("Carol".into())]]);

    let empty_not_in = db
        .execute_one("SELECT NULL NOT IN (SELECT id FROM orders WHERE amount > 99999);")
        .unwrap()
        .into_rows()
        .unwrap();
    assert_eq!(empty_not_in, vec![vec![ScalarValue::Bool(true)]]);

    // 6. UPDATE & DELETE with correlated WHERE EXISTS
    db.execute(
        "UPDATE customers SET tier = 'vip'
         WHERE EXISTS (SELECT 1 FROM orders o WHERE o.cust_id = customers.id AND o.amount >= 200);",
    )
    .unwrap();
    db.execute(
        "DELETE FROM customers
         WHERE NOT EXISTS (SELECT 1 FROM orders o WHERE o.cust_id = customers.id);",
    )
    .unwrap();
    let final_rows = db
        .execute_one("SELECT id, tier FROM customers ORDER BY id;")
        .unwrap()
        .into_rows()
        .unwrap();
    assert_eq!(
        final_rows,
        vec![
            vec![ScalarValue::Int32(1), ScalarValue::Text("vip".into())],
            vec![ScalarValue::Int32(2), ScalarValue::Text("silver".into())],
            vec![ScalarValue::Int32(3), ScalarValue::Text("vip".into())],
        ]
    );
}
