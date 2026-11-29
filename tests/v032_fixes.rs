use std::{
    io::{Read, Write},
    net::TcpStream,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
    thread,
    time::Duration,
};

use dappsql::{Database, DatabaseConfig, ErrorCode, PgWireServer, ScalarValue};

static NEXT_DIR_ID: AtomicU64 = AtomicU64::new(1);

fn temp_dir(prefix: &str) -> PathBuf {
    let n = NEXT_DIR_ID.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "dappsql_v032_{}_{}_{}",
        prefix,
        std::process::id(),
        n
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

// =============================================================================
// 1. Exact Fixed-Point NUMERIC / DECIMAL (No Float64 Drift)
// =============================================================================

#[test]
fn exact_decimal_numeric_arithmetic_aggregates_window_and_persistence() {
    let dir = temp_dir("exact_numeric");
    {
        let db = Database::open(&dir, DatabaseConfig::default()).unwrap();

        // The classic financial test: 0.1 + 0.2 MUST be exact 0.3, NOT 0.30000000000000004!
        let rows = db
            .execute_one("SELECT 0.1 + 0.2, 0.1 + 0.2 = 0.3, 100 - 0.01, 1.25 * 4, 1.00 / 4;")
            .unwrap()
            .into_rows()
            .unwrap();
        assert_eq!(rows[0][0].to_string(), "0.3");
        assert_eq!(rows[0][1], ScalarValue::Bool(true));
        assert_eq!(rows[0][2].to_string(), "99.99");
        assert_eq!(rows[0][3].to_string(), "5.00");
        assert_eq!(rows[0][4].to_string(), "0.25");

        // NUMERIC(10, 2) table with secondary B+Tree index, rounding, and precision enforcement.
        db.execute(
            "CREATE TABLE ledger (
                id INT PRIMARY KEY,
                acct TEXT NOT NULL,
                amount NUMERIC(10, 2) NOT NULL
            );
            CREATE INDEX idx_ledger_amount ON ledger (amount);",
        )
        .unwrap();

        db.execute(
            "INSERT INTO ledger VALUES
                (1, 'alice', 0.10),
                (2, 'alice', 0.20),
                (3, 'bob', 100.005),
                (4, 'bob', -100.005),
                (5, 'carol', 99999999.99);",
        )
        .unwrap();

        // Precision overflow into NUMERIC(10, 2) -> SQLSTATE 22003
        let err = db
            .execute("INSERT INTO ledger VALUES (6, 'carol', 100000000.00);")
            .unwrap_err();
        assert_eq!(err.error_code, ErrorCode::NumericOverflow);
        assert_eq!(err.sqlstate(), "22003");

        // Verify half-away-from-zero rounding on insert (100.005 -> 100.01, -100.005 -> -100.01)
        let bob = db
            .execute_one("SELECT amount FROM ledger WHERE acct = 'bob' ORDER BY id;")
            .unwrap()
            .into_rows()
            .unwrap();
        assert_eq!(bob[0][0].to_string(), "100.01");
        assert_eq!(bob[1][0].to_string(), "-100.01");

        // Exact SUM, AVG, MIN, MAX, ROUND, FLOOR, CEIL, ABS
        let agg = db
            .execute_one(
                "SELECT SUM(amount), AVG(amount), MIN(amount), MAX(amount)
                 FROM ledger WHERE acct = 'alice';",
            )
            .unwrap()
            .into_rows()
            .unwrap();
        assert_eq!(agg[0][0].to_string(), "0.30");
        assert_eq!(agg[0][1].to_string(), "0.15");
        assert_eq!(agg[0][2].to_string(), "0.10");
        assert_eq!(agg[0][3].to_string(), "0.20");

        let math = db
            .execute_one("SELECT ROUND(12.345, 2), ABS(-42.50), FLOOR(-1.01), CEIL(1.01);")
            .unwrap()
            .into_rows()
            .unwrap();
        assert_eq!(math[0][0].to_string(), "12.35");
        assert_eq!(math[0][1].to_string(), "42.50");
        assert_eq!(math[0][2].to_string(), "-2");
        assert_eq!(math[0][3].to_string(), "2");

        // Window running SUM stays exact Decimal
        let win = db
            .execute_one(
                "SELECT id, SUM(amount) OVER (ORDER BY id)
                 FROM ledger WHERE id <= 3 ORDER BY id;",
            )
            .unwrap()
            .into_rows()
            .unwrap();
        assert_eq!(win[0][1].to_string(), "0.10");
        assert_eq!(win[1][1].to_string(), "0.30");
        assert_eq!(win[2][1].to_string(), "100.31");

        // Indexed lookup on NUMERIC column
        let idx_hit = db
            .execute_one("SELECT id FROM ledger WHERE amount = 0.2 ORDER BY id;")
            .unwrap()
            .into_rows()
            .unwrap();
        assert_eq!(idx_hit, vec![vec![ScalarValue::Int32(2)]]);

        db.checkpoint().unwrap();
    }

    // Reopen from disk and verify exact Decimal values and B+Tree index survived restart
    {
        let db = Database::open(&dir, DatabaseConfig::default()).unwrap();
        let rows = db
            .execute_one("SELECT SUM(amount) FROM ledger;")
            .unwrap()
            .into_rows()
            .unwrap();
        // 0.10 + 0.20 + 100.01 - 100.01 + 99999999.99 = 100000000.29
        assert_eq!(rows[0][0].to_string(), "100000000.29");

        let idx_range = db
            .execute_one("SELECT id FROM ledger WHERE amount > 0.15 AND amount < 200 ORDER BY id;")
            .unwrap()
            .into_rows()
            .unwrap();
        assert_eq!(
            idx_range,
            vec![vec![ScalarValue::Int32(2)], vec![ScalarValue::Int32(3)]]
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

// =============================================================================
// 2. Checked Integer Overflow Across INT8 / INT16 / INT32 / INT64 (SQLSTATE 22003)
// =============================================================================

#[test]
fn checked_integer_overflow_across_all_widths() {
    let db = Database::open_in_memory().unwrap();

    // Literal INT32 overflow must fail with 22003 (not silently widen to Int64!)
    for sql in [
        "SELECT 2147483647 + 1;",
        "SELECT (-2147483648)::INT - 1;",
        "SELECT 100000 * 100000;",
        "SELECT (-2147483648)::INT / -1;",
        "SELECT ABS((-2147483648)::INT);",
        "SELECT 100::INT8 + 100::INT8;",
        "SELECT 32767::SMALLINT + 1::SMALLINT;",
        "SELECT 9223372036854775807 + 1;",
    ] {
        let err = db.execute_one(sql).unwrap_err();
        assert_eq!(
            err.error_code,
            ErrorCode::NumericOverflow,
            "expected NumericOverflow for `{sql}`, got {err:?}"
        );
        assert_eq!(err.sqlstate(), "22003");
    }

    // Explicit BIGINT promotion succeeds without overflow
    let ok = db
        .execute_one("SELECT 2147483647::BIGINT + 1;")
        .unwrap()
        .into_rows()
        .unwrap();
    assert_eq!(ok[0][0], ScalarValue::Int64(2_147_483_648));

    // Table column INT32 overflow on SELECT & UPDATE
    db.execute(
        "CREATE TABLE counters (id INT PRIMARY KEY, v INT NOT NULL);
         INSERT INTO counters VALUES (1, 2147483647);",
    )
    .unwrap();
    let err = db
        .execute_one("SELECT v + 1 FROM counters WHERE id = 1;")
        .unwrap_err();
    assert_eq!(err.error_code, ErrorCode::NumericOverflow);
    assert_eq!(err.sqlstate(), "22003");

    let err = db
        .execute("UPDATE counters SET v = v + 1 WHERE id = 1;")
        .unwrap_err();
    assert_eq!(err.error_code, ErrorCode::NumericOverflow);
    assert_eq!(err.sqlstate(), "22003");

    // Failed UPDATE must leave original row untouched
    let row = db
        .execute_one("SELECT v FROM counters WHERE id = 1;")
        .unwrap()
        .into_rows()
        .unwrap();
    assert_eq!(row[0][0], ScalarValue::Int32(2_147_483_647));
}

// =============================================================================
// 3. Exact PostgreSQL SQLSTATEs (Embedded + Wire Protocol)
// =============================================================================

#[test]
fn exact_postgresql_sqlstates_embedded_and_wire() {
    let db = Database::open_in_memory().unwrap();
    db.execute(
        "CREATE TABLE parents (id INT PRIMARY KEY);
         CREATE TABLE strict_t (
             id INT PRIMARY KEY,
             code TEXT NOT NULL UNIQUE,
             parent_id INT REFERENCES parents(id),
             age INT CHECK (age >= 0),
             min_v INT,
             max_v INT,
             CHECK (min_v <= max_v)
         );
         INSERT INTO parents VALUES (1);
         INSERT INTO strict_t VALUES (1, 'A', 1, 20, 1, 10);",
    )
    .unwrap();

    // Embedded assertions
    let e_nn = db
        .execute("INSERT INTO strict_t VALUES (2, NULL, 1, 20, 1, 10);")
        .unwrap_err();
    assert_eq!(e_nn.error_code, ErrorCode::NotNullViolation);
    assert_eq!(e_nn.sqlstate(), "23502");

    let e_fk = db
        .execute("INSERT INTO strict_t VALUES (2, 'B', 999, 20, 1, 10);")
        .unwrap_err();
    assert_eq!(e_fk.error_code, ErrorCode::ForeignKeyViolation);
    assert_eq!(e_fk.sqlstate(), "23503");

    let e_fk_del = db.execute("DELETE FROM parents WHERE id = 1;").unwrap_err();
    assert_eq!(e_fk_del.error_code, ErrorCode::ForeignKeyViolation);
    assert_eq!(e_fk_del.sqlstate(), "23503");

    let e_uniq = db
        .execute("INSERT INTO strict_t VALUES (2, 'A', 1, 20, 1, 10);")
        .unwrap_err();
    assert_eq!(e_uniq.error_code, ErrorCode::UniqueViolation);
    assert_eq!(e_uniq.sqlstate(), "23505");

    let e_chk_col = db
        .execute("INSERT INTO strict_t VALUES (2, 'B', 1, -1, 1, 10);")
        .unwrap_err();
    assert_eq!(e_chk_col.error_code, ErrorCode::CheckViolation);
    assert_eq!(e_chk_col.sqlstate(), "23514");

    let e_chk_tbl = db
        .execute("INSERT INTO strict_t VALUES (2, 'B', 1, 20, 50, 10);")
        .unwrap_err();
    assert_eq!(e_chk_tbl.error_code, ErrorCode::CheckViolation);
    assert_eq!(e_chk_tbl.sqlstate(), "23514");

    // Verify exact SQLSTATEs over TCP PostgreSQL Wire Protocol
    let server = PgWireServer::bind("127.0.0.1:0", db, 16).unwrap();
    let addr = server.local_addr();
    let shutdown = server.shutdown_handle();
    let handle = thread::spawn(move || {
        let _ = server.serve();
    });
    thread::sleep(Duration::from_millis(20));

    let mut stream = pg_connect_root(addr);
    for (sql, expected_state) in [
        (
            "INSERT INTO strict_t VALUES (2, NULL, 1, 20, 1, 10);",
            "23502",
        ),
        (
            "INSERT INTO strict_t VALUES (2, 'B', 999, 20, 1, 10);",
            "23503",
        ),
        (
            "INSERT INTO strict_t VALUES (2, 'A', 1, 20, 1, 10);",
            "23505",
        ),
        (
            "INSERT INTO strict_t VALUES (2, 'B', 1, -1, 1, 10);",
            "23514",
        ),
        ("SELECT 2147483647 + 1;", "22003"),
        ("SELECT 1 / 0;", "22012"),
    ] {
        let state = pg_simple_query_sqlstate(&mut stream, sql);
        assert_eq!(
            state.as_deref(),
            Some(expected_state),
            "wire SQLSTATE mismatch for `{sql}`"
        );
    }

    send_pg_msg(&mut stream, b'X', &[]);

    // Nonexistent explicit database name must be rejected with FATAL SQLSTATE 3D000
    {
        let mut bad_db = TcpStream::connect(addr).unwrap();
        bad_db
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let mut body = Vec::new();
        body.extend_from_slice(&196_608_u32.to_be_bytes());
        body.extend_from_slice(b"user\0root\0database\0does_not_exist_db\0\0");
        let len = (body.len() + 4) as u32;
        bad_db.write_all(&len.to_be_bytes()).unwrap();
        bad_db.write_all(&body).unwrap();
        bad_db.flush().unwrap();

        let err_payload = loop {
            let (tag, payload) = read_pg_msg(&mut bad_db);
            if tag == b'E' {
                break payload;
            }
            assert_ne!(tag, b'Z', "should not succeed for unknown database");
        };
        let text = String::from_utf8_lossy(&err_payload);
        assert!(text.contains("3D000"), "expected 3D000 in {text:?}");
    }

    shutdown.store(true, Ordering::Release);
    let _ = handle.join();
}

// =============================================================================
// 4. PostgreSQL Extended Query Protocol v3 (Text + Binary + Parameter Inference)
// =============================================================================

#[test]
fn extended_query_protocol_text_and_binary_psycopg3_compat() {
    let db = Database::open_in_memory().unwrap();
    db.execute(
        "CREATE TABLE wire_types (
            id INT PRIMARY KEY,
            small SMALLINT NOT NULL,
            big BIGINT NOT NULL,
            code TEXT NOT NULL,
            price NUMERIC(12, 2) NOT NULL,
            active BOOL NOT NULL,
            raw BYTEA NOT NULL,
            created DATE NOT NULL,
            ts TIMESTAMP NOT NULL,
            uid UUID NOT NULL,
            ratio DOUBLE NOT NULL
        );",
    )
    .unwrap();

    let server = PgWireServer::bind("127.0.0.1:0", db, 16).unwrap();
    let addr = server.local_addr();
    let shutdown = server.shutdown_handle();
    let handle = thread::spawn(move || {
        let _ = server.serve();
    });
    thread::sleep(Duration::from_millis(20));

    let mut stream = pg_connect_root(addr);

    // -------------------------------------------------------------------------
    // A. Parse with 0 client OIDs + Describe 'S' + Flush (psycopg3 / pgx style)
    // -------------------------------------------------------------------------
    let insert_sql = "INSERT INTO wire_types VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)";
    send_pg_parse(&mut stream, "ins_stmt", insert_sql, &[]);
    send_pg_describe(&mut stream, b'S', "ins_stmt");
    send_pg_msg(&mut stream, b'H', &[]); // Flush (must NOT hang!)

    let (t1, _) = read_pg_msg(&mut stream);
    assert_eq!(t1, b'1', "expected ParseComplete");
    let (t2, pdesc) = read_pg_msg(&mut stream);
    assert_eq!(t2, b't', "expected ParameterDescription");
    let param_count = u16::from_be_bytes([pdesc[0], pdesc[1]]) as usize;
    assert_eq!(param_count, 11);
    let oids: Vec<u32> = (0..param_count)
        .map(|i| {
            let off = 2 + i * 4;
            u32::from_be_bytes([pdesc[off], pdesc[off + 1], pdesc[off + 2], pdesc[off + 3]])
        })
        .collect();
    assert_eq!(
        oids,
        vec![23, 21, 20, 25, 1700, 16, 17, 1082, 1114, 2950, 701],
        "server must infer exact PG OIDs from table schema"
    );
    let (t3, _) = read_pg_msg(&mut stream);
    assert_eq!(t3, b'n', "expected NoData for INSERT without RETURNING");

    // -------------------------------------------------------------------------
    // B. Text-format Bind: '007' into TEXT column MUST stay '007' (never int 7!)
    // -------------------------------------------------------------------------
    let text_params: Vec<Option<&[u8]>> = vec![
        Some(b"1"),
        Some(b"7"),
        Some(b"9000000000"),
        Some(b"007"),
        Some(b"19.95"),
        Some(b"t"),
        Some(b"\\xdeadbeef"),
        Some(b"2026-05-01"),
        Some(b"2026-05-01 12:30:45"),
        Some(b"550e8400-e29b-41d4-a716-446655440000"),
        Some(b"3.5"),
    ];
    send_pg_bind(&mut stream, "", "ins_stmt", &[0], &text_params, &[0]);
    send_pg_execute(&mut stream, "");
    send_pg_msg(&mut stream, b'S', &[]); // Sync

    assert_eq!(read_pg_msg(&mut stream).0, b'2'); // BindComplete
    let (tag, cc) = read_pg_msg(&mut stream);
    assert_eq!(tag, b'C');
    assert_eq!(String::from_utf8_lossy(&cc[..cc.len() - 1]), "INSERT 0 1");
    assert_eq!(read_pg_msg(&mut stream).0, b'Z'); // ReadyForQuery

    // Query back by text parameter "007"
    send_pg_parse(
        &mut stream,
        "sel_code",
        "SELECT code, price, active, raw FROM wire_types WHERE code = $1",
        &[],
    );
    send_pg_bind(&mut stream, "", "sel_code", &[0], &[Some(b"007")], &[0]);
    send_pg_describe(&mut stream, b'P', "");
    send_pg_execute(&mut stream, "");
    send_pg_msg(&mut stream, b'S', &[]);

    assert_eq!(read_pg_msg(&mut stream).0, b'1');
    assert_eq!(read_pg_msg(&mut stream).0, b'2');
    assert_eq!(read_pg_msg(&mut stream).0, b'T'); // RowDescription from Describe 'P'
    let (dtag, drow) = read_pg_msg(&mut stream);
    assert_eq!(dtag, b'D');
    let cols = decode_data_row(&drow);
    assert_eq!(cols[0].as_deref(), Some(b"007".as_slice()));
    assert_eq!(cols[1].as_deref(), Some(b"19.95".as_slice()));
    assert_eq!(cols[2].as_deref(), Some(b"t".as_slice()));
    assert_eq!(cols[3].as_deref(), Some(b"\\xdeadbeef".as_slice()));
    assert_eq!(read_pg_msg(&mut stream).0, b'C');
    assert_eq!(read_pg_msg(&mut stream).0, b'Z');

    // -------------------------------------------------------------------------
    // C. Full Binary Protocol Round-Trip (Binary Bind Params + Binary DataRow)
    // -------------------------------------------------------------------------
    // Construct PG binary NUMERIC for -12345.67:
    // ndigits=3, weight=1, sign=0x4000, dscale=2, digits=[1, 2345, 6700]
    let mut bin_numeric = Vec::new();
    for v in [3u16, 1u16, 0x4000u16, 2u16, 1u16, 2345u16, 6700u16] {
        bin_numeric.extend_from_slice(&v.to_be_bytes());
    }
    let bin_id = 2_i32.to_be_bytes();
    let bin_small = (-123_i16).to_be_bytes();
    let bin_big = 9_876_543_210_i64.to_be_bytes();
    let bin_code = b"0042";
    let bin_active = [0u8];
    let bin_raw = [0xCAu8, 0xFE, 0xBA, 0xBE];
    // PG epoch 2000-01-01 + 100 days = 2000-04-10
    let bin_date = 100_i32.to_be_bytes();
    // PG epoch 2000-01-01 00:00:00 + 5_000_000 us (5 seconds)
    let bin_ts = 5_000_000_i64.to_be_bytes();
    let bin_uid: [u8; 16] = [
        0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff,
        0x00,
    ];
    let bin_ratio = 6.25_f64.to_be_bytes();

    let bin_params: Vec<Option<&[u8]>> = vec![
        Some(&bin_id),
        Some(&bin_small),
        Some(&bin_big),
        Some(bin_code),
        Some(&bin_numeric),
        Some(&bin_active),
        Some(&bin_raw),
        Some(&bin_date),
        Some(&bin_ts),
        Some(&bin_uid),
        Some(&bin_ratio),
    ];
    // Format code [1] applies binary format to ALL 11 parameters!
    send_pg_bind(&mut stream, "", "ins_stmt", &[1], &bin_params, &[0]);
    send_pg_execute(&mut stream, "");
    send_pg_msg(&mut stream, b'S', &[]);

    assert_eq!(read_pg_msg(&mut stream).0, b'2');
    assert_eq!(read_pg_msg(&mut stream).0, b'C');
    assert_eq!(read_pg_msg(&mut stream).0, b'Z');

    // Now SELECT row 2 back in FULL BINARY FORMAT (result_formats = [1])!
    send_pg_parse(
        &mut stream,
        "sel_bin",
        "SELECT id, small, big, code, price, active, raw, created, ts, uid, ratio FROM wire_types WHERE id = $1",
        &[23],
    );
    send_pg_bind(&mut stream, "", "sel_bin", &[1], &[Some(&bin_id)], &[1]);
    send_pg_describe(&mut stream, b'P', "");
    send_pg_execute(&mut stream, "");
    send_pg_msg(&mut stream, b'S', &[]);

    assert_eq!(read_pg_msg(&mut stream).0, b'1');
    assert_eq!(read_pg_msg(&mut stream).0, b'2');
    let (rtag, rdesc) = read_pg_msg(&mut stream);
    assert_eq!(rtag, b'T');
    // Verify RowDescription advertises binary format code `1` on all 11 columns
    let fmt_codes = decode_row_desc_formats(&rdesc);
    assert_eq!(fmt_codes, vec![1u16; 11]);

    // Execute MUST immediately send DataRow ('D') with NO duplicate RowDescription!
    let (dtag, drow) = read_pg_msg(&mut stream);
    assert_eq!(dtag, b'D');
    let out = decode_data_row(&drow);
    assert_eq!(out[0].as_deref(), Some(bin_id.as_slice()));
    assert_eq!(out[1].as_deref(), Some(bin_small.as_slice()));
    assert_eq!(out[2].as_deref(), Some(bin_big.as_slice()));
    assert_eq!(out[3].as_deref(), Some(bin_code.as_slice()));
    assert_eq!(out[4].as_deref(), Some(bin_numeric.as_slice()));
    assert_eq!(out[5].as_deref(), Some(bin_active.as_slice()));
    assert_eq!(out[6].as_deref(), Some(bin_raw.as_slice()));
    assert_eq!(out[7].as_deref(), Some(bin_date.as_slice()));
    assert_eq!(out[8].as_deref(), Some(bin_ts.as_slice()));
    assert_eq!(out[9].as_deref(), Some(bin_uid.as_slice()));
    assert_eq!(out[10].as_deref(), Some(bin_ratio.as_slice()));
    assert_eq!(read_pg_msg(&mut stream).0, b'C');
    assert_eq!(read_pg_msg(&mut stream).0, b'Z');

    // -------------------------------------------------------------------------
    // D. Pipelined Error Recovery Until Sync (No Extra Desync Errors!)
    // -------------------------------------------------------------------------
    send_pg_parse(&mut stream, "bad_stmt", "SELECT FROM WHERE", &[]);
    send_pg_bind(&mut stream, "", "bad_stmt", &[], &[], &[]);
    send_pg_execute(&mut stream, "");
    send_pg_msg(&mut stream, b'S', &[]);

    let (etag, _) = read_pg_msg(&mut stream);
    assert_eq!(
        etag, b'E',
        "expected single ErrorResponse from failed Parse"
    );
    let (ztag, _) = read_pg_msg(&mut stream);
    assert_eq!(
        ztag, b'Z',
        "Bind & Execute after Parse error must be ignored until Sync"
    );

    // Subsequent statement on same connection works cleanly!
    send_pg_parse(&mut stream, "ok_stmt", "SELECT 0.1 + 0.2", &[]);
    send_pg_bind(&mut stream, "", "ok_stmt", &[], &[], &[0]);
    send_pg_execute(&mut stream, "");
    send_pg_msg(&mut stream, b'S', &[]);
    assert_eq!(read_pg_msg(&mut stream).0, b'1');
    assert_eq!(read_pg_msg(&mut stream).0, b'2');
    let (dtag, drow) = read_pg_msg(&mut stream);
    assert_eq!(dtag, b'D');
    assert_eq!(
        decode_data_row(&drow)[0].as_deref(),
        Some(b"0.3".as_slice())
    );
    assert_eq!(read_pg_msg(&mut stream).0, b'C');
    assert_eq!(read_pg_msg(&mut stream).0, b'Z');

    send_pg_msg(&mut stream, b'X', &[]);
    shutdown.store(true, Ordering::Release);
    let _ = handle.join();
}

// =============================================================================
// 5. MySQL Syntax Ergonomics (Alongside PostgreSQL)
// =============================================================================

#[test]
fn mysql_syntax_ergonomics_end_to_end() {
    let db = Database::open_in_memory().unwrap();

    // 1. AUTO_INCREMENT
    db.execute(
        "CREATE TABLE products (
            id INT AUTO_INCREMENT PRIMARY KEY,
            sku TEXT NOT NULL UNIQUE,
            name TEXT NOT NULL,
            hits INT NOT NULL DEFAULT 1 CHECK (hits >= 0)
        );",
    )
    .unwrap();
    db.execute(
        "INSERT INTO products (sku, name) VALUES ('A1', 'Alpha'), ('B2', 'Beta'), ('C3', 'Gamma');",
    )
    .unwrap();
    let ids = db
        .execute_one("SELECT id FROM products ORDER BY id;")
        .unwrap()
        .into_rows()
        .unwrap();
    assert_eq!(
        ids,
        vec![
            vec![ScalarValue::Int32(1)],
            vec![ScalarValue::Int32(2)],
            vec![ScalarValue::Int32(3)],
        ]
    );

    // 2. IFNULL(a, b)
    let ifn = db
        .execute_one(
            "SELECT IFNULL(NULL, 'fallback'), IFNULL('real', 'fallback'), IFNULL(NULL, 42);",
        )
        .unwrap()
        .into_rows()
        .unwrap();
    assert_eq!(
        ifn[0],
        vec![
            ScalarValue::Text("fallback".to_string()),
            ScalarValue::Text("real".to_string()),
            ScalarValue::Int32(42),
        ]
    );

    // 3. MySQL `LIMIT offset, count`
    let lim = db
        .execute_one("SELECT id FROM products ORDER BY id LIMIT 1, 2;")
        .unwrap()
        .into_rows()
        .unwrap();
    assert_eq!(
        lim,
        vec![vec![ScalarValue::Int32(2)], vec![ScalarValue::Int32(3)]]
    );

    // 4. INSERT IGNORE INTO (skips unique duplicates, still enforces NOT NULL & CHECK!)
    db.execute(
        "INSERT IGNORE INTO products (id, sku, name) VALUES (1, 'A1', 'Dup'), (4, 'D4', 'Delta');",
    )
    .unwrap();
    let cnt = db
        .execute_one("SELECT COUNT(*) FROM products;")
        .unwrap()
        .into_rows()
        .unwrap();
    assert_eq!(cnt[0][0], ScalarValue::Int64(4));

    let err_nn = db
        .execute("INSERT IGNORE INTO products (id, sku, name) VALUES (5, NULL, 'Bad');")
        .unwrap_err();
    assert_eq!(err_nn.error_code, ErrorCode::NotNullViolation);

    let err_chk = db
        .execute("INSERT IGNORE INTO products (id, sku, name, hits) VALUES (5, 'E5', 'Bad', -1);")
        .unwrap_err();
    assert_eq!(err_chk.error_code, ErrorCode::CheckViolation);

    // 5. MySQL ON DUPLICATE KEY UPDATE with VALUES(col) + unqualified existing column
    db.execute(
        "INSERT INTO products (id, sku, name, hits)
         VALUES (2, 'B2', 'Beta-v2', 10)
         ON DUPLICATE KEY UPDATE name = VALUES(name), hits = hits + VALUES(hits);",
    )
    .unwrap();
    let row2 = db
        .execute_one("SELECT name, hits FROM products WHERE id = 2;")
        .unwrap()
        .into_rows()
        .unwrap();
    assert_eq!(
        row2[0],
        vec![
            ScalarValue::Text("Beta-v2".to_string()),
            ScalarValue::Int32(11)
        ]
    );

    // 6. PostgreSQL ON CONFLICT (id) DO UPDATE SET with EXCLUDED + RETURNING
    let ret = db
        .execute_one(
            "INSERT INTO products (id, sku, name, hits)
             VALUES (2, 'B2', 'Beta-v3', 5), (5, 'E5', 'Epsilon', 1)
             ON CONFLICT (id) DO UPDATE SET name = EXCLUDED.name, hits = hits + EXCLUDED.hits
             RETURNING id, name, hits;",
        )
        .unwrap()
        .into_rows()
        .unwrap();
    assert_eq!(
        ret,
        vec![
            vec![
                ScalarValue::Int32(2),
                ScalarValue::Text("Beta-v3".to_string()),
                ScalarValue::Int32(16),
            ],
            vec![
                ScalarValue::Int32(5),
                ScalarValue::Text("Epsilon".to_string()),
                ScalarValue::Int32(1),
            ],
        ]
    );

    // 7. MySQL REPLACE INTO (replaces conflicting PK and handles multi-row same key)
    db.execute(
        "REPLACE INTO products (id, sku, name, hits)
         VALUES (1, 'A1', 'Alpha-Replaced-1', 7), (1, 'A1', 'Alpha-Replaced-2', 9);",
    )
    .unwrap();
    let row1 = db
        .execute_one("SELECT sku, name, hits FROM products WHERE id = 1;")
        .unwrap()
        .into_rows()
        .unwrap();
    assert_eq!(
        row1,
        vec![vec![
            ScalarValue::Text("A1".to_string()),
            ScalarValue::Text("Alpha-Replaced-2".to_string()),
            ScalarValue::Int32(9),
        ]]
    );
    let total = db
        .execute_one("SELECT COUNT(*) FROM products;")
        .unwrap()
        .into_rows()
        .unwrap();
    assert_eq!(total[0][0], ScalarValue::Int64(5));
}

// =============================================================================
// Raw PG v3 Wire Helpers
// =============================================================================

fn pg_connect_root(addr: std::net::SocketAddr) -> TcpStream {
    let mut stream = TcpStream::connect(addr).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let mut body = Vec::new();
    body.extend_from_slice(&196_608_u32.to_be_bytes());
    body.extend_from_slice(b"user\0root\0database\0dappsql\0\0");
    let len = (body.len() + 4) as u32;
    stream.write_all(&len.to_be_bytes()).unwrap();
    stream.write_all(&body).unwrap();
    stream.flush().unwrap();

    loop {
        let (tag, _) = read_pg_msg(&mut stream);
        if tag == b'Z' {
            return stream;
        }
        assert_ne!(tag, b'E', "unexpected startup error");
    }
}

fn send_pg_msg(stream: &mut TcpStream, tag: u8, body: &[u8]) {
    let len = (body.len() + 4) as u32;
    stream.write_all(&[tag]).unwrap();
    stream.write_all(&len.to_be_bytes()).unwrap();
    stream.write_all(body).unwrap();
    stream.flush().unwrap();
}

fn read_pg_msg(stream: &mut TcpStream) -> (u8, Vec<u8>) {
    let mut hdr = [0u8; 5];
    stream.read_exact(&mut hdr).unwrap();
    let len = u32::from_be_bytes([hdr[1], hdr[2], hdr[3], hdr[4]]) as usize;
    let mut payload = vec![0u8; len - 4];
    stream.read_exact(&mut payload).unwrap();
    (hdr[0], payload)
}

fn pg_simple_query_sqlstate(stream: &mut TcpStream, sql: &str) -> Option<String> {
    let mut body = sql.as_bytes().to_vec();
    body.push(0);
    send_pg_msg(stream, b'Q', &body);
    let mut sqlstate = None;
    loop {
        let (tag, payload) = read_pg_msg(stream);
        if tag == b'E' {
            let mut pos = 0;
            while pos < payload.len() && payload[pos] != 0 {
                let code = payload[pos];
                pos += 1;
                let start = pos;
                while pos < payload.len() && payload[pos] != 0 {
                    pos += 1;
                }
                if code == b'C' {
                    sqlstate = Some(String::from_utf8_lossy(&payload[start..pos]).to_string());
                }
                pos += 1;
            }
        } else if tag == b'Z' {
            break;
        }
    }
    sqlstate
}

fn send_pg_parse(stream: &mut TcpStream, name: &str, sql: &str, oids: &[u32]) {
    let mut body = Vec::new();
    body.extend_from_slice(name.as_bytes());
    body.push(0);
    body.extend_from_slice(sql.as_bytes());
    body.push(0);
    body.extend_from_slice(&(oids.len() as u16).to_be_bytes());
    for &oid in oids {
        body.extend_from_slice(&oid.to_be_bytes());
    }
    send_pg_msg(stream, b'P', &body);
}

fn send_pg_describe(stream: &mut TcpStream, kind: u8, name: &str) {
    let mut body = vec![kind];
    body.extend_from_slice(name.as_bytes());
    body.push(0);
    send_pg_msg(stream, b'D', &body);
}

fn send_pg_bind(
    stream: &mut TcpStream,
    portal: &str,
    stmt: &str,
    param_formats: &[u16],
    params: &[Option<&[u8]>],
    result_formats: &[u16],
) {
    let mut body = Vec::new();
    body.extend_from_slice(portal.as_bytes());
    body.push(0);
    body.extend_from_slice(stmt.as_bytes());
    body.push(0);
    body.extend_from_slice(&(param_formats.len() as u16).to_be_bytes());
    for &f in param_formats {
        body.extend_from_slice(&f.to_be_bytes());
    }
    body.extend_from_slice(&(params.len() as u16).to_be_bytes());
    for p in params {
        match p {
            None => body.extend_from_slice(&(-1_i32).to_be_bytes()),
            Some(bytes) => {
                body.extend_from_slice(&(bytes.len() as i32).to_be_bytes());
                body.extend_from_slice(bytes);
            }
        }
    }
    body.extend_from_slice(&(result_formats.len() as u16).to_be_bytes());
    for &f in result_formats {
        body.extend_from_slice(&f.to_be_bytes());
    }
    send_pg_msg(stream, b'B', &body);
}

fn send_pg_execute(stream: &mut TcpStream, portal: &str) {
    let mut body = portal.as_bytes().to_vec();
    body.push(0);
    body.extend_from_slice(&0_u32.to_be_bytes()); // max_rows = 0 (unlimited)
    send_pg_msg(stream, b'E', &body);
}

fn decode_data_row(payload: &[u8]) -> Vec<Option<Vec<u8>>> {
    let ncols = u16::from_be_bytes([payload[0], payload[1]]) as usize;
    let mut pos = 2;
    let mut out = Vec::with_capacity(ncols);
    for _ in 0..ncols {
        let len = i32::from_be_bytes([
            payload[pos],
            payload[pos + 1],
            payload[pos + 2],
            payload[pos + 3],
        ]);
        pos += 4;
        if len < 0 {
            out.push(None);
        } else {
            let l = len as usize;
            out.push(Some(payload[pos..pos + l].to_vec()));
            pos += l;
        }
    }
    out
}

fn decode_row_desc_formats(payload: &[u8]) -> Vec<u16> {
    let ncols = u16::from_be_bytes([payload[0], payload[1]]) as usize;
    let mut pos = 2;
    let mut fmts = Vec::with_capacity(ncols);
    for _ in 0..ncols {
        while payload[pos] != 0 {
            pos += 1;
        }
        pos += 1; // NUL
        pos += 4 + 2 + 4 + 2 + 4; // table_oid + attr + type_oid + type_size + typmod
        fmts.push(u16::from_be_bytes([payload[pos], payload[pos + 1]]));
        pos += 2;
    }
    fmts
}
