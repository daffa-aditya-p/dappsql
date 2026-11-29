use std::{
    io::{Read, Write},
    net::{SocketAddr, TcpStream},
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicU64, Ordering},
    thread,
    time::Duration,
};

use dappsql::{
    Database, DatabaseConfig, ErrorCode, PgWireServer, RoleLevel, ScalarValue, auth::ScramClient,
};

static NEXT_DIR_ID: AtomicU64 = AtomicU64::new(1);

fn temp_dir(prefix: &str) -> PathBuf {
    let id = NEXT_DIR_ID.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "dappsql_auth_{}_{}_{}",
        prefix,
        std::process::id(),
        id
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[derive(Debug)]
struct PgTestClient {
    stream: TcpStream,
}

#[derive(Debug)]
enum WireConnectResult {
    Ok(PgTestClient),
    Error { sqlstate: String, message: String },
}

fn read_pg_msg(stream: &mut TcpStream) -> std::io::Result<(u8, Vec<u8>)> {
    let mut hdr = [0u8; 5];
    stream.read_exact(&mut hdr)?;
    let tag = hdr[0];
    let len = u32::from_be_bytes([hdr[1], hdr[2], hdr[3], hdr[4]]) as usize;
    let mut body = vec![0u8; len.saturating_sub(4)];
    stream.read_exact(&mut body)?;
    Ok((tag, body))
}

fn send_pg_msg(stream: &mut TcpStream, tag: u8, body: &[u8]) {
    let len = (body.len() + 4) as u32;
    stream.write_all(&[tag]).unwrap();
    stream.write_all(&len.to_be_bytes()).unwrap();
    stream.write_all(body).unwrap();
    stream.flush().unwrap();
}

fn parse_error_fields(body: &[u8]) -> (String, String) {
    let mut pos = 0;
    let mut code = String::new();
    let mut msg = String::new();
    while pos < body.len() && body[pos] != 0 {
        let field_type = body[pos];
        pos += 1;
        let start = pos;
        while pos < body.len() && body[pos] != 0 {
            pos += 1;
        }
        let val = String::from_utf8_lossy(&body[start..pos]).to_string();
        pos += 1;
        match field_type {
            b'C' => code = val,
            b'M' => msg = val,
            _ => {}
        }
    }
    (code, msg)
}

fn pg_connect(addr: SocketAddr, user: &str, password: &str) -> WireConnectResult {
    let mut stream = TcpStream::connect(addr).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    stream
        .set_write_timeout(Some(Duration::from_secs(5)))
        .unwrap();

    // Send StartupMessage v3.0
    let mut body = Vec::new();
    body.extend_from_slice(&196_608_u32.to_be_bytes());
    body.extend_from_slice(b"user\0");
    body.extend_from_slice(user.as_bytes());
    body.push(0);
    body.extend_from_slice(b"database\0dappsql\0\0");
    let total_len = (body.len() + 4) as u32;
    stream.write_all(&total_len.to_be_bytes()).unwrap();
    stream.write_all(&body).unwrap();
    stream.flush().unwrap();

    let mut scram_client: Option<ScramClient> = None;

    loop {
        let (tag, payload) = read_pg_msg(&mut stream).expect("expected server message");
        match tag {
            b'R' => {
                let auth_code =
                    u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]);
                match auth_code {
                    0 => {
                        // AuthenticationOk -> wait for ReadyForQuery ('Z')
                    }
                    10 => {
                        // AuthenticationSASL
                        let mechs = String::from_utf8_lossy(&payload[4..]);
                        assert!(
                            mechs.contains("SCRAM-SHA-256"),
                            "expected SCRAM-SHA-256 in SASL list, got {:?}",
                            mechs
                        );
                        let (client, client_first) = ScramClient::start(user).unwrap();
                        scram_client = Some(client);

                        let mut resp = Vec::new();
                        resp.extend_from_slice(b"SCRAM-SHA-256\0");
                        resp.extend_from_slice(&(client_first.len() as i32).to_be_bytes());
                        resp.extend_from_slice(client_first.as_bytes());
                        send_pg_msg(&mut stream, b'p', &resp);
                    }
                    11 => {
                        // AuthenticationSASLContinue
                        let server_first = std::str::from_utf8(&payload[4..]).unwrap();
                        let client_final = scram_client
                            .as_mut()
                            .unwrap()
                            .step(server_first, password)
                            .unwrap();
                        send_pg_msg(&mut stream, b'p', client_final.as_bytes());
                    }
                    12 => {
                        // AuthenticationSASLFinal -> verify server mutual authentication!
                        let server_final = std::str::from_utf8(&payload[4..]).unwrap();
                        scram_client
                            .as_ref()
                            .unwrap()
                            .verify_server_final(server_final)
                            .expect("server SCRAM signature must verify");
                    }
                    other => panic!("unexpected auth code {}", other),
                }
            }
            b'S' | b'K' => {}
            b'Z' => return WireConnectResult::Ok(PgTestClient { stream }),
            b'E' => {
                let (sqlstate, message) = parse_error_fields(&payload);
                return WireConnectResult::Error { sqlstate, message };
            }
            other => panic!("unexpected tag {} during startup", other as char),
        }
    }
}

impl PgTestClient {
    fn query(&mut self, sql: &str) -> Result<Vec<Vec<String>>, (String, String)> {
        let mut body = sql.as_bytes().to_vec();
        body.push(0);
        send_pg_msg(&mut self.stream, b'Q', &body);

        let mut rows = Vec::new();
        let mut err: Option<(String, String)> = None;
        loop {
            let (tag, payload) = read_pg_msg(&mut self.stream).unwrap();
            match tag {
                b'D' => {
                    let ncols = u16::from_be_bytes([payload[0], payload[1]]) as usize;
                    let mut pos = 2;
                    let mut row = Vec::with_capacity(ncols);
                    for _ in 0..ncols {
                        let len = i32::from_be_bytes([
                            payload[pos],
                            payload[pos + 1],
                            payload[pos + 2],
                            payload[pos + 3],
                        ]);
                        pos += 4;
                        if len < 0 {
                            row.push("NULL".to_string());
                        } else {
                            let end = pos + len as usize;
                            row.push(String::from_utf8_lossy(&payload[pos..end]).to_string());
                            pos = end;
                        }
                    }
                    rows.push(row);
                }
                b'E' => err = Some(parse_error_fields(&payload)),
                b'Z' => break,
                _ => {}
            }
        }
        match err {
            Some(e) => Err(e),
            None => Ok(rows),
        }
    }

    fn close(mut self) {
        send_pg_msg(&mut self.stream, b'X', &[]);
    }
}

#[test]
fn tcp_default_root_and_scram_sha256_lifecycle() {
    let db = Database::open_in_memory().unwrap();
    let server = PgWireServer::bind("127.0.0.1:0", db.clone(), 32).unwrap();
    let addr = server.local_addr();
    let shutdown = server.shutdown_handle();
    let handle = thread::spawn(move || server.serve().unwrap());

    // 1. Default `root` connects with empty password on localhost.
    let mut root = match pg_connect(addr, "root", "") {
        WireConnectResult::Ok(c) => c,
        WireConnectResult::Error { sqlstate, message } => {
            panic!(
                "default root localhost login failed: {} {}",
                sqlstate, message
            )
        }
    };
    assert_eq!(
        root.query("SELECT CURRENT_USER;").unwrap(),
        vec![vec!["root"]]
    );

    // 2. Unknown user is rejected with 28P01 after completing dummy SCRAM roundtrip.
    match pg_connect(addr, "postgres", "anything") {
        WireConnectResult::Error { sqlstate, .. } => assert_eq!(sqlstate, "28P01"),
        WireConnectResult::Ok(_) => panic!("unknown user 'postgres' must be rejected"),
    }

    // 3. Set root password and create admin / superadmin / app / readonly users via SQL.
    root.query("ALTER USER root WITH PASSWORD 'RootMaster#2026';")
        .unwrap();
    root.query("CREATE USER boss IDENTIFIED BY 'BossPass#1' ROLE SUPERADMIN;")
        .unwrap();
    root.query("CREATE USER ops_admin WITH PASSWORD 'AdminPass#2' ADMIN;")
        .unwrap();
    root.query("CREATE USER app_user IDENTIFIED BY 'AppPass#3' ROLE READWRITE;")
        .unwrap();
    root.query("CREATE USER analyst PASSWORD 'RoPass#4' READONLY;")
        .unwrap();
    root.close();

    // 4. After setting root password, empty/wrong password MUST fail via SCRAM-SHA-256.
    match pg_connect(addr, "root", "") {
        WireConnectResult::Error { sqlstate, .. } => assert_eq!(sqlstate, "28P01"),
        WireConnectResult::Ok(_) => panic!("root empty password must fail after password set"),
    }
    match pg_connect(addr, "root", "wrong_pw") {
        WireConnectResult::Error { sqlstate, .. } => assert_eq!(sqlstate, "28P01"),
        WireConnectResult::Ok(_) => panic!("root wrong password must fail"),
    }

    // 5. Full SCRAM-SHA-256 mutual-auth logins succeed for root, boss, ops_admin, app_user, analyst.
    let mut root2 = match pg_connect(addr, "root", "RootMaster#2026") {
        WireConnectResult::Ok(c) => c,
        WireConnectResult::Error { sqlstate, message } => {
            panic!("root SCRAM login failed: {} {}", sqlstate, message)
        }
    };
    assert_eq!(
        root2.query("SELECT CURRENT_USER;").unwrap(),
        vec![vec!["root"]]
    );
    root2.close();

    let mut ops = match pg_connect(addr, "ops_admin", "AdminPass#2") {
        WireConnectResult::Ok(c) => c,
        WireConnectResult::Error { sqlstate, message } => {
            panic!("ops_admin SCRAM login failed: {} {}", sqlstate, message)
        }
    };
    assert_eq!(
        ops.query("SELECT CURRENT_USER;").unwrap(),
        vec![vec!["ops_admin"]]
    );
    ops.query("CREATE TABLE items (id INT PRIMARY KEY, note TEXT, created_by TEXT);")
        .unwrap();
    // Admin cannot create another ADMIN or SUPERADMIN
    let (code, _) = ops
        .query("CREATE USER rogue PASSWORD 'x' ROLE ADMIN;")
        .unwrap_err();
    assert_eq!(code, "42501");
    ops.close();

    // 6. app_user (READWRITE) can INSERT using CURRENT_USER, but cannot CREATE TABLE.
    let mut app = match pg_connect(addr, "app_user", "AppPass#3") {
        WireConnectResult::Ok(c) => c,
        WireConnectResult::Error { sqlstate, message } => {
            panic!("app_user SCRAM login failed: {} {}", sqlstate, message)
        }
    };
    app.query("INSERT INTO items VALUES (1, 'hello', CURRENT_USER);")
        .unwrap();
    assert_eq!(
        app.query("SELECT id, note, created_by FROM items;")
            .unwrap(),
        vec![vec!["1", "hello", "app_user"]]
    );
    let (code, _) = app.query("DROP TABLE items;").unwrap_err();
    assert_eq!(code, "42501");
    app.close();

    // 7. analyst (READONLY) can SELECT, cannot INSERT, and only sees own row in dql_users.
    let mut ro = match pg_connect(addr, "analyst", "RoPass#4") {
        WireConnectResult::Ok(c) => c,
        WireConnectResult::Error { sqlstate, message } => {
            panic!("analyst SCRAM login failed: {} {}", sqlstate, message)
        }
    };
    assert_eq!(
        ro.query("SELECT COUNT(*) FROM items;").unwrap(),
        vec![vec!["1"]]
    );
    let (code, _) = ro
        .query("INSERT INTO items VALUES (2, 'denied', CURRENT_USER);")
        .unwrap_err();
    assert_eq!(code, "42501");
    assert_eq!(
        ro.query("SELECT username FROM dql_catalog.dql_users;")
            .unwrap(),
        vec![vec!["analyst"]]
    );
    ro.close();

    // 8. Lock analyst -> TCP login fails with 28000 after dummy SCRAM roundtrip.
    db.execute("ALTER USER analyst LOCK;").unwrap();
    match pg_connect(addr, "analyst", "RoPass#4") {
        WireConnectResult::Error { sqlstate, .. } => assert_eq!(sqlstate, "28000"),
        WireConnectResult::Ok(_) => panic!("locked account must be rejected"),
    }

    shutdown.store(true, Ordering::Release);
    handle.join().unwrap();
}

#[test]
fn rbac_hierarchy_boundaries_and_self_password_change() {
    let db = Database::open_in_memory().unwrap();
    let mut root = db.new_session();

    // Seed schema + users across all 4 roles.
    root.execute(
        "CREATE TABLE docs (id SERIAL PRIMARY KEY, body TEXT, author TEXT);
         CREATE USER super2 PASSWORD 'sp2' SUPERADMIN;
         CREATE USER admin1 PASSWORD 'ad1' ADMIN;
         CREATE USER writer1 PASSWORD 'wr1' READWRITE;
         CREATE USER reader1 PASSWORD 'rd1' READONLY;",
    )
    .unwrap();

    // Cannot drop built-in root even as SUPERADMIN.
    let err = root.execute("DROP USER root;").unwrap_err();
    assert_eq!(err.error_code, ErrorCode::PermissionDenied);

    // Since super2 exists, locking root is allowed; locking super2 afterward is forbidden (last SUPERADMIN).
    let mut super2 = db.authenticate_password("super2", "sp2").unwrap();
    super2.execute("ALTER USER root LOCK;").unwrap();
    let err = super2.execute("ALTER USER super2 LOCK;").unwrap_err();
    assert_eq!(err.error_code, ErrorCode::ConstraintViolation);
    let err = super2
        .execute("REVOKE SUPERADMIN FROM super2;")
        .unwrap_err();
    assert_eq!(err.error_code, ErrorCode::ConstraintViolation);
    super2.execute("ALTER USER root UNLOCK;").unwrap();

    // Admin capabilities & strict privilege boundaries.
    let mut admin = db.authenticate_password("admin1", "ad1").unwrap();
    assert_eq!(admin.current_role().unwrap(), RoleLevel::Admin);
    admin
        .execute("CREATE USER junior PASSWORD 'jr1' READONLY;")
        .unwrap();
    admin.execute("GRANT READWRITE TO junior;").unwrap();
    assert_eq!(
        db.lookup_user("junior").unwrap().unwrap().role,
        RoleLevel::ReadWrite
    );
    admin.execute("REVOKE READWRITE FROM junior;").unwrap();
    assert_eq!(
        db.lookup_user("junior").unwrap().unwrap().role,
        RoleLevel::ReadOnly
    );
    // Admin CANNOT promote junior to ADMIN or SUPERADMIN, nor modify root/super2/admin.
    assert_eq!(
        admin
            .execute("GRANT ADMIN TO junior;")
            .unwrap_err()
            .error_code,
        ErrorCode::PermissionDenied
    );
    assert_eq!(
        admin
            .execute("ALTER USER junior ROLE SUPERADMIN;")
            .unwrap_err()
            .error_code,
        ErrorCode::PermissionDenied
    );
    assert_eq!(
        admin
            .execute("ALTER USER root PASSWORD 'hacked';")
            .unwrap_err()
            .error_code,
        ErrorCode::PermissionDenied
    );
    assert_eq!(
        admin.execute("DROP USER super2;").unwrap_err().error_code,
        ErrorCode::PermissionDenied
    );
    // Admin CAN drop lower-privilege user it manages.
    admin.execute("DROP USER junior;").unwrap();

    // ReadOnly user cannot mutate data or sequences, but CAN change own password.
    let mut reader = db.authenticate_password("reader1", "rd1").unwrap();
    assert_eq!(
        reader
            .execute("INSERT INTO docs (body, author) VALUES ('nope', CURRENT_USER);")
            .unwrap_err()
            .error_code,
        ErrorCode::PermissionDenied
    );
    assert_eq!(
        reader
            .execute("SELECT nextval('docs_id_seq');")
            .unwrap_err()
            .error_code,
        ErrorCode::PermissionDenied
    );
    assert_eq!(
        reader
            .execute("ALTER USER reader1 ROLE ADMIN;")
            .unwrap_err()
            .error_code,
        ErrorCode::PermissionDenied
    );
    reader
        .execute("ALTER USER reader1 WITH PASSWORD 'rd1_rotated';")
        .unwrap();
    assert!(db.authenticate_password("reader1", "rd1").is_err());
    assert!(db.authenticate_password("reader1", "rd1_rotated").is_ok());

    // ReadWrite user can insert/update/delete + nextval, cannot DDL or SHOW USERS.
    let mut writer = db.authenticate_password("writer1", "wr1").unwrap();
    writer
        .execute("INSERT INTO docs (body, author) VALUES ('ok', CURRENT_USER);")
        .unwrap();
    writer
        .execute("UPDATE docs SET body = 'updated' WHERE author = CURRENT_USER;")
        .unwrap();
    assert_eq!(
        writer.execute("SHOW USERS;").unwrap_err().error_code,
        ErrorCode::PermissionDenied
    );
    assert_eq!(
        writer
            .execute("CREATE INDEX idx_docs_author ON docs(author);")
            .unwrap_err()
            .error_code,
        ErrorCode::PermissionDenied
    );
    assert_eq!(
        writer.execute("VACUUM;").unwrap_err().error_code,
        ErrorCode::PermissionDenied
    );
}

#[test]
fn live_session_immediate_revocation_and_plan_cache_enforcement() {
    let db = Database::open_in_memory().unwrap();
    let mut root = db.new_session();
    root.execute(
        "CREATE TABLE ledger (id INT PRIMARY KEY, amt INT);
         INSERT INTO ledger VALUES (1, 100);
         CREATE USER worker PASSWORD 'wk' READWRITE;",
    )
    .unwrap();

    let mut worker = db.authenticate_password("worker", "wk").unwrap();
    // Warm QueryPlanCache with repeated identical SELECT.
    for _ in 0..3 {
        let rows = worker
            .execute_one("SELECT amt FROM ledger WHERE id = 1;")
            .unwrap()
            .into_rows()
            .unwrap();
        assert_eq!(rows, vec![vec![ScalarValue::Int32(100)]]);
    }
    worker
        .execute("INSERT INTO ledger VALUES (2, 200);")
        .unwrap();

    // Demote live session to READONLY -> next write fails immediately.
    root.execute("REVOKE READWRITE FROM worker;").unwrap();
    assert_eq!(
        worker
            .execute("INSERT INTO ledger VALUES (3, 300);")
            .unwrap_err()
            .error_code,
        ErrorCode::PermissionDenied
    );
    // Cached SELECT still works while unlocked.
    let rows = worker
        .execute_one("SELECT amt FROM ledger WHERE id = 1;")
        .unwrap()
        .into_rows()
        .unwrap();
    assert_eq!(rows, vec![vec![ScalarValue::Int32(100)]]);

    // Lock live session -> even cached SELECT fails immediately!
    root.execute("ALTER USER worker LOCK;").unwrap();
    assert_eq!(
        worker
            .execute_one("SELECT amt FROM ledger WHERE id = 1;")
            .unwrap_err()
            .error_code,
        ErrorCode::AuthDenied
    );

    // Unlock -> works again.
    root.execute("ALTER USER worker UNLOCK;").unwrap();
    assert!(
        worker
            .execute_one("SELECT amt FROM ledger WHERE id = 1;")
            .is_ok()
    );

    // Drop user -> live session immediately denied.
    root.execute("DROP USER worker;").unwrap();
    assert_eq!(
        worker
            .execute_one("SELECT amt FROM ledger WHERE id = 1;")
            .unwrap_err()
            .error_code,
        ErrorCode::AuthDenied
    );
}

#[test]
fn catalog_v3_persists_users_scram_verifiers_and_locks_across_restart() {
    let dir = temp_dir("persist");
    {
        let db = Database::open(&dir, DatabaseConfig::default()).unwrap();
        assert!(db.set_root_password_if_empty("InitRoot#99").unwrap());
        // Calling a second time must NOT overwrite an existing root password.
        assert!(!db.set_root_password_if_empty("Overwritten").unwrap());

        let mut root = db.authenticate_password("root", "InitRoot#99").unwrap();
        root.execute(
            "CREATE USER dba IDENTIFIED BY 'DbaSecret!' ROLE ADMIN;
             CREATE USER svc PASSWORD 'SvcSecret!' READWRITE;
             CREATE USER locked_u PASSWORD 'Locked#1' READONLY;
             ALTER USER locked_u LOCK;",
        )
        .unwrap();
        db.checkpoint().unwrap();
    }

    // Verify Unix catalog.bin permissions are 0o600 (owner read/write only).
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(dir.join("catalog.bin"))
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600, "catalog.bin must have mode 0600");
    }

    // Reopen from disk and verify every account & credential survived accurately.
    {
        let db = Database::open(&dir, DatabaseConfig::default()).unwrap();
        assert!(db.authenticate_password("root", "").is_err());
        assert!(db.authenticate_password("root", "Overwritten").is_err());
        let mut root = db.authenticate_password("root", "InitRoot#99").unwrap();
        assert_eq!(root.current_role().unwrap(), RoleLevel::SuperAdmin);

        let mut dba = db.authenticate_password("dba", "DbaSecret!").unwrap();
        assert_eq!(dba.current_role().unwrap(), RoleLevel::Admin);

        let mut svc = db.authenticate_password("svc", "SvcSecret!").unwrap();
        assert_eq!(svc.current_role().unwrap(), RoleLevel::ReadWrite);

        let err = db
            .authenticate_password("locked_u", "Locked#1")
            .err()
            .unwrap();
        assert_eq!(err.error_code, ErrorCode::AuthDenied);

        let users = root
            .execute_one("SHOW USERS;")
            .unwrap()
            .into_rows()
            .unwrap();
        assert_eq!(users.len(), 4);
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_init_root_password_and_exec_auth_enforcement() {
    let dir = temp_dir("cli");
    let bin = env!("CARGO_BIN_EXE_dappsql");

    // 1. Initialize with --root-password
    let out = Command::new(bin)
        .args([
            "init",
            "--data",
            dir.to_str().unwrap(),
            "--root-password",
            "CliRoot#42",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "init failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    // 2. exec without password must fail
    let out = Command::new(bin)
        .args(["exec", "--data", dir.to_str().unwrap(), "SELECT 1;"])
        .output()
        .unwrap();
    assert!(
        !out.status.success(),
        "exec without root password must fail"
    );

    // 3. exec with --password succeeds and creates a READONLY user
    let out = Command::new(bin)
        .args([
            "exec",
            "--data",
            dir.to_str().unwrap(),
            "--password",
            "CliRoot#42",
            "--quiet",
            "CREATE TABLE t (id INT PRIMARY KEY);
             INSERT INTO t VALUES (7);
             CREATE USER viewer PASSWORD 'View#1' READONLY;",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "exec as root failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    // 4. exec as -U viewer with password can SELECT, cannot INSERT
    let out = Command::new(bin)
        .args([
            "exec",
            "--data",
            dir.to_str().unwrap(),
            "-U",
            "viewer",
            "--password",
            "View#1",
            "--format",
            "csv",
            "--quiet",
            "SELECT id, CURRENT_USER AS who FROM t;",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "viewer SELECT failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("7,viewer"), "unexpected output: {}", stdout);

    let out = Command::new(bin)
        .args([
            "exec",
            "--data",
            dir.to_str().unwrap(),
            "-U",
            "viewer",
            "--password",
            "View#1",
            "INSERT INTO t VALUES (8);",
        ])
        .output()
        .unwrap();
    assert!(!out.status.success(), "viewer INSERT must be denied");
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("42501"),
        "expected SQLSTATE 42501, got: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let _ = std::fs::remove_dir_all(&dir);
}
