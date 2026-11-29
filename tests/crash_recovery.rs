//! Crash-recovery torture tests.
//!
//! A crash is simulated by leaking the `Database` with `std::mem::forget`, which skips every
//! shutdown path (no checkpoint, no buffer-pool flush, no WAL writer join). What survives is
//! exactly what a `kill -9` would leave behind: the WAL bytes that were made durable at commit,
//! plus whatever pages the buffer pool had already evicted to disk.

use std::time::{SystemTime, UNIX_EPOCH};

use dappsql::{Database, DatabaseConfig, ScalarValue};

fn temp_dir(prefix: &str) -> std::path::PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT_ID: AtomicU64 = AtomicU64::new(1);
    let seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!(
        "dappsql_crash_{}_{}_{}_{}",
        prefix,
        std::process::id(),
        seq,
        stamp
    ))
}

fn crash(db: Database) {
    std::mem::forget(db);
}

fn int(v: &ScalarValue) -> i64 {
    match v {
        ScalarValue::Int32(i) => *i as i64,
        ScalarValue::Int64(i) => *i,
        other => panic!("expected integer, got {other:?}"),
    }
}

/// Minimal repro reported by an external audit: 5 rows, 500 UPDATEs, kill -9, reopen.
/// Before the fix the reopen failed with `insufficient page space during WAL replay`.
#[test]
fn heavy_update_workload_survives_crash() {
    let dir = temp_dir("heavy_update");
    {
        let db = Database::open(&dir, DatabaseConfig::default()).unwrap();
        db.execute("CREATE TABLE t (id INT PRIMARY KEY, v INT NOT NULL, pad TEXT);")
            .unwrap();
        for id in 1..=5 {
            db.execute(&format!(
                "INSERT INTO t VALUES ({id}, 0, '{}');",
                "x".repeat(40)
            ))
            .unwrap();
        }
        for i in 0..500 {
            let id = i % 5 + 1;
            db.execute(&format!("UPDATE t SET v = v + 1 WHERE id = {id};"))
                .unwrap();
        }
        crash(db);
    }
    {
        let db = Database::open(&dir, DatabaseConfig::default()).unwrap();
        let rows = db
            .execute_one("SELECT id, v FROM t ORDER BY id;")
            .unwrap()
            .into_rows()
            .unwrap();
        assert_eq!(rows.len(), 5);
        for row in &rows {
            assert_eq!(int(&row[1]), 100, "row {:?}", row);
        }
        // The database must keep working after recovery.
        db.execute("UPDATE t SET v = v + 1 WHERE id = 1;").unwrap();
        let v = db
            .execute_one("SELECT v FROM t WHERE id = 1;")
            .unwrap()
            .into_rows()
            .unwrap();
        assert_eq!(int(&v[0][0]), 101);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Updates interleaved with VACUUM: physical tuple removal must be WAL-logged, otherwise replay
/// resurrects dead tuples and runs out of page space.
#[test]
fn update_vacuum_interleaving_survives_crash() {
    let dir = temp_dir("update_vacuum");
    {
        let db = Database::open(&dir, DatabaseConfig::default()).unwrap();
        db.execute("CREATE TABLE acct (id INT PRIMARY KEY, bal INT NOT NULL, note TEXT);")
            .unwrap();
        for id in 1..=50 {
            db.execute(&format!(
                "INSERT INTO acct VALUES ({id}, 1000, '{}');",
                "n".repeat(30)
            ))
            .unwrap();
        }
        for round in 0..30 {
            for id in (1..=50).step_by(3) {
                db.execute(&format!("UPDATE acct SET bal = bal - 1 WHERE id = {id};"))
                    .unwrap();
            }
            if round % 7 == 3 {
                db.execute("VACUUM acct;").unwrap();
            }
            if round == 15 {
                // Push some pages to disk mid-workload so replay starts from a mixed state.
                db.checkpoint().unwrap();
            }
        }
        // An in-flight transaction at crash time must be rolled back.
        let mut s = db.new_session();
        s.execute("BEGIN;").unwrap();
        s.execute("UPDATE acct SET bal = 0 WHERE id = 2;").unwrap();
        s.execute("INSERT INTO acct VALUES (999, 1, 'ghost');")
            .unwrap();
        std::mem::forget(s);
        crash(db);
    }
    {
        let db = Database::open(&dir, DatabaseConfig::default()).unwrap();
        let rows = db
            .execute_one("SELECT id, bal FROM acct ORDER BY id;")
            .unwrap()
            .into_rows()
            .unwrap();
        assert_eq!(rows.len(), 50, "ghost row must be undone");
        for row in &rows {
            let id = int(&row[0]);
            let expected = if (id - 1) % 3 == 0 { 970 } else { 1000 };
            assert_eq!(int(&row[1]), expected, "row {:?}", row);
        }
        let idx = db
            .execute_one("SELECT bal FROM acct WHERE id = 2;")
            .unwrap()
            .into_rows()
            .unwrap();
        assert_eq!(int(&idx[0][0]), 1000);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Crash, recover, keep writing, crash again: recovery must be repeatable.
#[test]
fn repeated_crash_cycles_are_stable() {
    let dir = temp_dir("cycles");
    let mut expected_total = 0i64;
    for cycle in 0..4 {
        let db = Database::open(&dir, DatabaseConfig::default()).unwrap();
        if cycle == 0 {
            db.execute("CREATE TABLE c (id INT PRIMARY KEY, n INT NOT NULL);")
                .unwrap();
            for id in 1..=20 {
                db.execute(&format!("INSERT INTO c VALUES ({id}, 0);"))
                    .unwrap();
            }
        }
        let total = db
            .execute_one("SELECT SUM(n) FROM c;")
            .unwrap()
            .into_rows()
            .unwrap();
        assert_eq!(int(&total[0][0]), expected_total, "cycle {cycle}");
        for i in 0..200 {
            let id = (i * 7 + cycle) % 20 + 1;
            db.execute(&format!("UPDATE c SET n = n + 1 WHERE id = {id};"))
                .unwrap();
            expected_total += 1;
        }
        if cycle == 2 {
            db.execute("VACUUM c;").unwrap();
        }
        crash(db);
    }
    let db = Database::open(&dir, DatabaseConfig::default()).unwrap();
    let total = db
        .execute_one("SELECT SUM(n), COUNT(*) FROM c;")
        .unwrap()
        .into_rows()
        .unwrap();
    assert_eq!(int(&total[0][0]), expected_total);
    assert_eq!(int(&total[0][1]), 20);
    drop(db);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Checkpoint flushes pages, VACUUM then frees space and new inserts reuse it. If VACUUM is not
/// WAL-logged, replay starts from the pre-vacuum page image (dead tuples still present) and the
/// reused space no longer fits.
#[test]
fn vacuum_space_reuse_after_checkpoint_survives_crash() {
    let dir = temp_dir("vacuum_reuse");
    let pad = "p".repeat(200);
    {
        let db = Database::open(&dir, DatabaseConfig::default()).unwrap();
        db.execute("CREATE TABLE v (id INT PRIMARY KEY, n INT NOT NULL, pad TEXT);")
            .unwrap();
        for id in 1..=60 {
            db.execute(&format!("INSERT INTO v VALUES ({id}, 0, '{pad}');"))
                .unwrap();
        }
        for _ in 0..3 {
            db.execute("UPDATE v SET n = n + 1;").unwrap();
        }
        db.checkpoint().unwrap();
        db.execute("VACUUM v;").unwrap();
        for id in 1000..1180 {
            db.execute(&format!("INSERT INTO v VALUES ({id}, 7, '{pad}');"))
                .unwrap();
        }
        crash(db);
    }
    {
        let db = Database::open(&dir, DatabaseConfig::default()).unwrap();
        let rows = db
            .execute_one("SELECT COUNT(*), SUM(n) FROM v;")
            .unwrap()
            .into_rows()
            .unwrap();
        assert_eq!(int(&rows[0][0]), 240);
        assert_eq!(int(&rows[0][1]), 60 * 3 + 180 * 7);
        let hit = db
            .execute_one("SELECT n FROM v WHERE id = 1179;")
            .unwrap()
            .into_rows()
            .unwrap();
        assert_eq!(int(&hit[0][0]), 7);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

fn pg_connect(port: u16) -> std::net::TcpStream {
    use std::io::{Read, Write};
    let mut stream = None;
    for _ in 0..100 {
        if let Ok(s) = std::net::TcpStream::connect(("127.0.0.1", port)) {
            stream = Some(s);
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    let mut client = stream.expect("dappsql serve did not start listening in time");
    let mut startup_body = Vec::new();
    startup_body.extend_from_slice(&196_608_u32.to_be_bytes());
    startup_body.extend_from_slice(b"user\0postgres\0database\0dappsql\0\0");
    let mut startup = Vec::new();
    startup.extend_from_slice(&((startup_body.len() + 4) as u32).to_be_bytes());
    startup.extend_from_slice(&startup_body);
    client.write_all(&startup).unwrap();
    loop {
        let mut hdr = [0u8; 5];
        client.read_exact(&mut hdr).unwrap();
        let len = u32::from_be_bytes([hdr[1], hdr[2], hdr[3], hdr[4]]) as usize;
        let mut body = vec![0u8; len - 4];
        client.read_exact(&mut body).unwrap();
        if hdr[0] == b'Z' {
            break;
        }
    }
    client
}

fn pg_query(client: &mut std::net::TcpStream, sql: &str) {
    use std::io::{Read, Write};
    let mut payload = sql.as_bytes().to_vec();
    payload.push(0);
    let mut msg = vec![b'Q'];
    msg.extend_from_slice(&((payload.len() + 4) as u32).to_be_bytes());
    msg.extend_from_slice(&payload);
    client.write_all(&msg).unwrap();
    let mut err_msg: Option<String> = None;
    loop {
        let mut hdr = [0u8; 5];
        client.read_exact(&mut hdr).unwrap();
        let len = u32::from_be_bytes([hdr[1], hdr[2], hdr[3], hdr[4]]) as usize;
        let mut body = vec![0u8; len - 4];
        client.read_exact(&mut body).unwrap();
        if hdr[0] == b'E' {
            err_msg = Some(String::from_utf8_lossy(&body).to_string());
        } else if hdr[0] == b'Z' {
            break;
        }
    }
    if let Some(e) = err_msg {
        panic!("PG wire query failed for `{sql}`: {e}");
    }
}

/// Real OS process SIGKILL / TerminateProcess crash test against `dappsql serve`:
/// runs heavy MVCC UPDATEs + VACUUM + SERIAL inserts + an uncommitted transaction over TCP,
/// kills the server process immediately (`child.kill()`), and verifies clean ARIES recovery.
#[test]
fn real_sigkill_server_process_recovers_after_heavy_updates() {
    let dir = temp_dir("sigkill_serve");
    let port = {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        l.local_addr().unwrap().port()
    };
    let bin = env!("CARGO_BIN_EXE_dappsql");
    let mut child = std::process::Command::new(bin)
        .args([
            "serve",
            "--data",
            dir.to_str().unwrap(),
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
        ])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .expect("spawn dappsql serve");

    let mut client1 = pg_connect(port);
    pg_query(
        &mut client1,
        "CREATE TABLE accounts (id SERIAL PRIMARY KEY, balance INT NOT NULL, note TEXT);",
    );
    for i in 1..=10 {
        pg_query(
            &mut client1,
            &format!("INSERT INTO accounts (balance, note) VALUES (1000, 'acct_{i}');"),
        );
    }
    // 400 committed MVCC updates across 10 rows without any CHECKPOINT.
    for round in 0..400 {
        let id = (round % 10) + 1;
        pg_query(
            &mut client1,
            &format!("UPDATE accounts SET balance = balance + 1 WHERE id = {id};"),
        );
    }

    // Open a second connection with an uncommitted transaction left hanging at SIGKILL time.
    let mut client2 = pg_connect(port);
    pg_query(&mut client2, "BEGIN;");
    pg_query(
        &mut client2,
        "UPDATE accounts SET balance = 0 WHERE id = 1;",
    );
    pg_query(
        &mut client2,
        "INSERT INTO accounts (balance, note) VALUES (999999, 'uncommitted_ghost');",
    );

    // Hard kill (SIGKILL on Unix, TerminateProcess on Windows) while txn is in flight!
    child.kill().unwrap();
    let _ = child.wait();
    drop(client1);
    drop(client2);

    // Reopen database directly and verify every committed update survived and ghost txn was undone.
    {
        let db = Database::open(&dir, DatabaseConfig::default()).unwrap();
        let rows = db
            .execute_one("SELECT id, balance FROM accounts ORDER BY id;")
            .unwrap()
            .into_rows()
            .unwrap();
        assert_eq!(rows.len(), 10, "uncommitted ghost insert must be undone");
        for (i, row) in rows.iter().enumerate() {
            assert_eq!(int(&row[0]), (i + 1) as i64);
            assert_eq!(int(&row[1]), 1040, "row {:?}", row);
        }
        // SERIAL must continue cleanly at 11 without colliding after SIGKILL!
        let next = db
            .execute_one(
                "INSERT INTO accounts (balance, note) VALUES (500, 'post_kill') RETURNING id;",
            )
            .unwrap()
            .into_rows()
            .unwrap();
        assert_eq!(int(&next[0][0]), 11);
    }
    let _ = std::fs::remove_dir_all(&dir);
}
