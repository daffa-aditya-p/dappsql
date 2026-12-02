use std::{
    io::{BufReader, BufWriter, Read, Write},
    net::{IpAddr, SocketAddr, TcpListener, TcpStream},
    sync::{
        Arc, RwLock,
        atomic::{AtomicBool, AtomicU32, Ordering},
    },
    thread,
    time::Duration,
};

use crate::{
    auth::{AuthThrottle, PasswordAuth, RoleLevel, ScramServerChallenge, csprng_bytes},
    checksum::FxHashMap,
    dql_err,
    engine::{Database, QueryResult, Session},
    error::{DqlError, DqlResult, ErrorCode},
    planner::OutputColumn,
    types::{DataType, ScalarValue},
};

const SSL_REQUEST_CODE: u32 = 80_877_103;
const CANCEL_REQUEST_CODE: u32 = 80_877_102;
const PROTOCOL_V3: u32 = 196_608; // (3 << 16) | 0
const AUTH_OK: u32 = 0;
const AUTH_SASL: u32 = 10;
const AUTH_SASL_CONTINUE: u32 = 11;
const AUTH_SASL_FINAL: u32 = 12;
const SASL_MECHANISM_SCRAM_SHA256: &str = "SCRAM-SHA-256";
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(15);
/// Days between Unix epoch (1970-01-01) and PostgreSQL epoch (2000-01-01).
const PG_EPOCH_DAYS: i32 = 10_957;
/// Microseconds between Unix epoch (1970-01-01) and PostgreSQL epoch (2000-01-01 00:00:00 UTC).
const PG_EPOCH_MICROS: i64 = 946_684_800_000_000;

type CancelMap = Arc<RwLock<FxHashMap<(u32, u32), Arc<AtomicBool>>>>;

struct CancelRegistrationGuard {
    map: CancelMap,
    key: (u32, u32),
}

impl Drop for CancelRegistrationGuard {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.map.write() {
            guard.remove(&self.key);
        }
    }
}

/// Multi-client PostgreSQL Wire Protocol v3.0 Server with RFC 7677 SCRAM-SHA-256 authentication,
/// RBAC enforcement, anti-enumeration dummy challenges, live CancelRequest routing, and per-(IP, user) brute-force throttling.
/// Compatible with `psql`, `psycopg`, Node `pg`, Go `pgx`, and Rust `tokio-postgres`.
pub struct PgWireServer {
    db: Database,
    listener: TcpListener,
    local_addr: SocketAddr,
    shutdown: Arc<AtomicBool>,
    active_conns: Arc<AtomicU32>,
    max_conns: u32,
    throttle: Arc<AuthThrottle>,
    active_cancels: CancelMap,
}

impl PgWireServer {
    pub fn bind(addr: &str, db: Database, max_conns: u32) -> DqlResult<Self> {
        let listener = TcpListener::bind(addr).map_err(|e| {
            dql_err!(
                ErrorCode::IoError,
                "pgwire::bind",
                "failed to bind {}: {}",
                addr,
                e
            )
        })?;
        let local_addr = listener
            .local_addr()
            .map_err(|e| dql_err!(ErrorCode::IoError, "pgwire::local_addr", "failed: {}", e))?;
        Ok(Self {
            db,
            listener,
            local_addr,
            shutdown: Arc::new(AtomicBool::new(false)),
            active_conns: Arc::new(AtomicU32::new(0)),
            max_conns: max_conns.max(1),
            throttle: Arc::new(AuthThrottle::new()),
            active_cancels: Arc::new(RwLock::new(FxHashMap::default())),
        })
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    pub fn shutdown_handle(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.shutdown)
    }

    pub fn active_connections(&self) -> u32 {
        self.active_conns.load(Ordering::Acquire)
    }

    /// Run accept loop until `shutdown` flag is set.
    pub fn serve(&self) -> DqlResult<()> {
        let _ = self.listener.set_nonblocking(true);
        let mut next_pid = 1000u32;

        while !self.shutdown.load(Ordering::Acquire) {
            match self.listener.accept() {
                Ok((mut stream, peer)) => {
                    let cur = self.active_conns.fetch_add(1, Ordering::AcqRel) + 1;
                    if cur > self.max_conns {
                        self.active_conns.fetch_sub(1, Ordering::AcqRel);
                        let _ = stream.set_write_timeout(Some(Duration::from_millis(250)));
                        let _ = write_raw_fatal_error(
                            &mut stream,
                            "53300",
                            "sorry, too many clients already",
                        );
                        let _ = stream.flush();
                        let _ = stream.shutdown(std::net::Shutdown::Both);
                        continue;
                    }
                    let _ = stream.set_nonblocking(false);
                    let _ = stream.set_nodelay(true);
                    let db = self.db.clone();
                    let active = Arc::clone(&self.active_conns);
                    let throttle = Arc::clone(&self.throttle);
                    let active_cancels = Arc::clone(&self.active_cancels);
                    let pid = next_pid;
                    next_pid = next_pid.wrapping_add(1);
                    thread::spawn(move || {
                        let _ = handle_connection(stream, peer, db, pid, throttle, active_cancels);
                        active.fetch_sub(1, Ordering::AcqRel);
                    });
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(2));
                }
                Err(_) => break,
            }
        }
        Ok(())
    }

    /// Handle a single connection synchronously (useful for deterministic tests).
    pub fn accept_one(&self) -> DqlResult<()> {
        let _ = self.listener.set_nonblocking(false);
        let (stream, peer) = self
            .listener
            .accept()
            .map_err(|e| dql_err!(ErrorCode::IoError, "pgwire::accept_one", "{}", e))?;
        let _ = stream.set_nodelay(true);
        handle_connection(
            stream,
            peer,
            self.db.clone(),
            1000,
            Arc::clone(&self.throttle),
            Arc::clone(&self.active_cancels),
        )
    }
}

/// Returns true iff `ip` is a local loopback peer (`127.0.0.0/8`, `::1`, or IPv4-mapped `::ffff:127.x.x.x`).
/// Empty-password TCP authentication is strictly restricted to loopback peers.
pub fn is_loopback_peer(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => v4.is_loopback(),
        IpAddr::V6(v6) => {
            v6.is_loopback() || v6.to_ipv4_mapped().is_some_and(|v4| v4.is_loopback())
        }
    }
}

struct PreparedStmt {
    sql: String,
    param_types: Vec<Option<DataType>>,
    output_cols: Option<Vec<OutputColumn>>,
}

struct Portal {
    sql: String,
    params: Vec<ScalarValue>,
    result_formats: Vec<u16>,
    output_cols: Option<Vec<OutputColumn>>,
}

fn handle_connection(
    stream: TcpStream,
    peer_addr: SocketAddr,
    db: Database,
    backend_pid: u32,
    throttle: Arc<AuthThrottle>,
    active_cancels: CancelMap,
) -> DqlResult<()> {
    // Bound unauthenticated handshake reads so slowloris sockets cannot hold threads forever.
    let _ = stream.set_read_timeout(Some(HANDSHAKE_TIMEOUT));
    let _ = stream.set_write_timeout(Some(HANDSHAKE_TIMEOUT));
    let reader_stream = stream
        .try_clone()
        .map_err(|e| dql_err!(ErrorCode::IoError, "pgwire::clone", "{}", e))?;
    let mut reader = BufReader::new(reader_stream);
    let mut writer = BufWriter::new(stream);

    // Phase 1: Startup / optional SSL negotiation + parameter extraction
    let startup_params = loop {
        let mut len_buf = [0u8; 4];
        if reader.read_exact(&mut len_buf).is_err() {
            return Ok(());
        }
        let len = u32::from_be_bytes(len_buf) as usize;
        if !(8..=64 * 1024).contains(&len) {
            return Err(dql_err!(
                ErrorCode::ProtocolError,
                "pgwire::startup",
                "invalid startup length {}",
                len
            ));
        }
        let mut body = vec![0u8; len - 4];
        reader
            .read_exact(&mut body)
            .map_err(|e| dql_err!(ErrorCode::ProtocolError, "pgwire::startup", "{}", e))?;
        let code = u32::from_be_bytes([body[0], body[1], body[2], body[3]]);
        if code == SSL_REQUEST_CODE {
            // Decline SSL and wait for plain StartupMessage.
            writer
                .write_all(b"N")
                .and_then(|_| writer.flush())
                .map_err(|e| dql_err!(ErrorCode::IoError, "pgwire::ssl_no", "{}", e))?;
            continue;
        }
        if code == CANCEL_REQUEST_CODE {
            if body.len() >= 12 {
                let target_pid = u32::from_be_bytes([body[4], body[5], body[6], body[7]]);
                let target_key = u32::from_be_bytes([body[8], body[9], body[10], body[11]]);
                if let Ok(map) = active_cancels.read()
                    && let Some(flag) = map.get(&(target_pid, target_key))
                {
                    flag.store(true, Ordering::Release);
                }
            }
            return Ok(());
        }
        if code != PROTOCOL_V3 {
            let err = dql_err!(
                ErrorCode::ProtocolError,
                "pgwire::startup",
                "unsupported protocol version {}",
                code
            );
            let _ = write_fatal_error_response(&mut writer, &err);
            let _ = writer.flush();
            return Err(err);
        }
        break parse_startup_params(&body[4..]);
    };

    let username = startup_params
        .iter()
        .find(|(k, _)| k == "user")
        .map(|(_, v)| v.trim().to_ascii_lowercase())
        .unwrap_or_default();
    if username.is_empty() {
        let err = dql_err!(
            ErrorCode::AuthDenied,
            "pgwire::auth",
            "no PostgreSQL user name specified in startup packet"
        );
        let _ = write_fatal_error_response(&mut writer, &err);
        let _ = writer.flush();
        return Ok(());
    }

    // Phase 1b: Authentication (Loopback empty-password or RFC 7677 SCRAM-SHA-256)
    let peer_ip = peer_addr.ip();
    let backoff = throttle.backoff_for(peer_ip, &username);
    if !backoff.is_zero() {
        thread::sleep(backoff);
    }

    if let Err(auth_err) =
        authenticate_wire(&mut reader, &mut writer, &db, peer_ip, &username, &throttle)
    {
        let _ = write_fatal_error_response(&mut writer, &auth_err);
        let _ = writer.flush();
        return Ok(());
    }

    // Validate requested database name (accepts omitted, "dappsql", "postgres", "default",
    // the user's own name as sent by `psql -U <user>`, or the persistent data directory name).
    let requested_db = startup_params
        .iter()
        .find(|(k, _)| k == "database")
        .map(|(_, v)| v.trim())
        .unwrap_or("");
    if !requested_db.is_empty() {
        let dir_name = db.data_dir_name();
        let valid = requested_db.eq_ignore_ascii_case("dappsql")
            || requested_db.eq_ignore_ascii_case("postgres")
            || requested_db.eq_ignore_ascii_case("default")
            || requested_db.eq_ignore_ascii_case(&username)
            || dir_name
                .as_deref()
                .is_some_and(|d| requested_db.eq_ignore_ascii_case(d));
        if !valid {
            let _ = write_raw_fatal_error(
                &mut writer,
                "3D000",
                &format!("database \"{}\" does not exist", requested_db),
            );
            let _ = writer.flush();
            return Ok(());
        }
    }

    // Open authenticated RBAC session.
    let mut session = match db.new_session_as(&username) {
        Ok(s) => s,
        Err(err) => {
            let _ = write_fatal_error_response(&mut writer, &err);
            let _ = writer.flush();
            return Ok(());
        }
    };
    let is_superuser = session
        .current_role()
        .is_ok_and(|r| r == RoleLevel::SuperAdmin);

    // Clear handshake timeouts once authenticated so idle pooled connections stay open.
    let _ = reader.get_ref().set_read_timeout(None);
    let _ = writer.get_ref().set_write_timeout(None);

    let mut secret_bytes = [0u8; 4];
    let backend_secret = if csprng_bytes(&mut secret_bytes).is_ok() {
        u32::from_be_bytes(secret_bytes)
    } else {
        backend_pid.wrapping_mul(0x9E37_79B9)
    };

    let cancel_flag = Arc::new(AtomicBool::new(false));
    session.set_cancel_flag(Arc::clone(&cancel_flag));
    if let Ok(mut map) = active_cancels.write() {
        map.insert((backend_pid, backend_secret), Arc::clone(&cancel_flag));
    }
    let _cancel_guard = CancelRegistrationGuard {
        map: Arc::clone(&active_cancels),
        key: (backend_pid, backend_secret),
    };

    // Send Server Parameters + BackendKeyData + ReadyForQuery
    write_param_status(
        &mut writer,
        "server_version",
        concat!("16.0 (DappsQL ", env!("CARGO_PKG_VERSION"), ")"),
    )?;
    write_param_status(&mut writer, "server_encoding", "UTF8")?;
    write_param_status(&mut writer, "client_encoding", "UTF8")?;
    write_param_status(&mut writer, "DateStyle", "ISO, MDY")?;
    write_param_status(&mut writer, "TimeZone", "UTC")?;
    write_param_status(&mut writer, "integer_datetimes", "on")?;
    write_param_status(&mut writer, "standard_conforming_strings", "on")?;
    write_param_status(&mut writer, "session_authorization", session.current_user())?;
    write_param_status(
        &mut writer,
        "is_superuser",
        if is_superuser { "on" } else { "off" },
    )?;
    write_backend_key_data(&mut writer, backend_pid, backend_secret)?;
    write_ready_for_query(&mut writer, b'I')?;
    writer
        .flush()
        .map_err(|e| dql_err!(ErrorCode::IoError, "pgwire::flush", "{}", e))?;

    // Phase 2: Query Loop (Simple Query + Full Extended Query Protocol v3: Text + Binary)
    let mut prepared: FxHashMap<String, PreparedStmt> = FxHashMap::default();
    let mut portals: FxHashMap<String, Portal> = FxHashMap::default();
    let mut skip_until_sync = false;

    loop {
        let mut tag = [0u8; 1];
        if reader.read_exact(&mut tag).is_err() {
            break;
        }
        let mut len_buf = [0u8; 4];
        if reader.read_exact(&mut len_buf).is_err() {
            break;
        }
        let len = u32::from_be_bytes(len_buf) as usize;
        if !(4..=64 * 1024 * 1024).contains(&len) {
            break;
        }
        let mut payload = vec![0u8; len - 4];
        if reader.read_exact(&mut payload).is_err() {
            break;
        }

        match tag[0] {
            // 'Q' Simple Query
            b'Q' => {
                skip_until_sync = false;
                let sql = read_cstr(&payload, 0).0;
                if sql.trim().is_empty() {
                    write_empty_query(&mut writer)?;
                } else {
                    cancel_flag.store(false, Ordering::Release);
                    match session.execute(&sql) {
                        Ok(results) => {
                            if results.is_empty() {
                                write_empty_query(&mut writer)?;
                            } else {
                                for res in results {
                                    write_query_result(&mut writer, &res, true, &[])?;
                                }
                            }
                        }
                        Err(err) => {
                            write_error_response(&mut writer, &err)?;
                        }
                    }
                }
                write_ready_for_query(&mut writer, txn_status_byte(&session))?;
                writer
                    .flush()
                    .map_err(|e| dql_err!(ErrorCode::IoError, "pgwire::flush", "{}", e))?;
            }
            // 'P' Parse (Extended Query)
            b'P' => {
                if skip_until_sync {
                    continue;
                }
                match parse_parse_payload(&payload) {
                    Ok((name, sql, client_oids)) => {
                        if sql.trim().is_empty() {
                            prepared.insert(
                                name,
                                PreparedStmt {
                                    sql,
                                    param_types: Vec::new(),
                                    output_cols: None,
                                },
                            );
                            write_msg(&mut writer, b'1', &[])?; // ParseComplete
                        } else {
                            match session.describe_statement(&sql, &client_oids) {
                                Ok(desc) => {
                                    prepared.insert(
                                        name,
                                        PreparedStmt {
                                            sql,
                                            param_types: desc.param_types,
                                            output_cols: desc.output_columns,
                                        },
                                    );
                                    write_msg(&mut writer, b'1', &[])?; // ParseComplete
                                }
                                Err(err) => {
                                    write_error_response(&mut writer, &err)?;
                                    skip_until_sync = true;
                                }
                            }
                        }
                    }
                    Err(err) => {
                        write_error_response(&mut writer, &err)?;
                        skip_until_sync = true;
                    }
                }
            }
            // 'B' Bind (Extended Query)
            b'B' => {
                if skip_until_sync {
                    continue;
                }
                let (_, pos_after_portal) = read_cstr(&payload, 0);
                let (stmt_name_peek, _) = read_cstr(&payload, pos_after_portal);
                if let Some(stmt) = prepared.get(&stmt_name_peek) {
                    match parse_bind_payload(&payload, &stmt.param_types) {
                        Ok((portal_name, _, params, result_formats)) => {
                            portals.insert(
                                portal_name,
                                Portal {
                                    sql: stmt.sql.clone(),
                                    params,
                                    result_formats,
                                    output_cols: stmt.output_cols.clone(),
                                },
                            );
                            write_msg(&mut writer, b'2', &[])?; // BindComplete
                        }
                        Err(err) => {
                            write_error_response(&mut writer, &err)?;
                            skip_until_sync = true;
                        }
                    }
                } else {
                    write_error_response(
                        &mut writer,
                        &dql_err!(
                            ErrorCode::NotFound,
                            "pgwire::bind",
                            "prepared statement '{}' not found",
                            stmt_name_peek
                        ),
                    )?;
                    skip_until_sync = true;
                }
            }
            // 'D' Describe ('S' = Statement, 'P' = Portal)
            b'D' => {
                if skip_until_sync {
                    continue;
                }
                let kind = payload.first().copied().unwrap_or(b'P');
                let (name, _) = read_cstr(&payload, 1);
                if kind == b'S' {
                    if let Some(stmt) = prepared.get(&name) {
                        // ParameterDescription ('t') with real inferred/client OIDs
                        let mut pbody = Vec::with_capacity(2 + stmt.param_types.len() * 4);
                        pbody.extend_from_slice(&(stmt.param_types.len() as u16).to_be_bytes());
                        for pt in &stmt.param_types {
                            let oid = pt.as_ref().map_or(25_u32, DataType::pg_oid);
                            pbody.extend_from_slice(&oid.to_be_bytes());
                        }
                        write_msg(&mut writer, b't', &pbody)?;
                        match &stmt.output_cols {
                            Some(cols) => write_row_description(&mut writer, cols, &[])?,
                            None => write_msg(&mut writer, b'n', &[])?,
                        }
                    } else {
                        write_error_response(
                            &mut writer,
                            &dql_err!(
                                ErrorCode::NotFound,
                                "pgwire::describe",
                                "prepared statement '{}' not found",
                                name
                            ),
                        )?;
                        skip_until_sync = true;
                    }
                } else if let Some(portal) = portals.get(&name) {
                    match &portal.output_cols {
                        Some(cols) => {
                            write_row_description(&mut writer, cols, &portal.result_formats)?;
                        }
                        None => write_msg(&mut writer, b'n', &[])?,
                    }
                } else {
                    write_error_response(
                        &mut writer,
                        &dql_err!(
                            ErrorCode::NotFound,
                            "pgwire::describe",
                            "portal '{}' not found",
                            name
                        ),
                    )?;
                    skip_until_sync = true;
                }
            }
            // 'E' Execute (Extended Query — RowDescription is only sent on Describe, never on Execute)
            b'E' => {
                if skip_until_sync {
                    continue;
                }
                let (portal_name, _) = read_cstr(&payload, 0);
                if let Some(portal) = portals.get(&portal_name) {
                    if portal.sql.trim().is_empty() {
                        write_empty_query(&mut writer)?;
                    } else {
                        cancel_flag.store(false, Ordering::Release);
                        match session.execute_params(&portal.sql, &portal.params) {
                            Ok(results) => {
                                if results.is_empty() {
                                    write_empty_query(&mut writer)?;
                                } else {
                                    for res in results {
                                        write_query_result(
                                            &mut writer,
                                            &res,
                                            false,
                                            &portal.result_formats,
                                        )?;
                                    }
                                }
                            }
                            Err(err) => {
                                write_error_response(&mut writer, &err)?;
                                skip_until_sync = true;
                            }
                        }
                    }
                } else {
                    write_error_response(
                        &mut writer,
                        &dql_err!(
                            ErrorCode::NotFound,
                            "pgwire::execute",
                            "portal '{}' not found",
                            portal_name
                        ),
                    )?;
                    skip_until_sync = true;
                }
            }
            // 'H' Flush
            b'H' => {
                writer
                    .flush()
                    .map_err(|e| dql_err!(ErrorCode::IoError, "pgwire::flush", "{}", e))?;
            }
            // 'C' Close
            b'C' => {
                if skip_until_sync {
                    continue;
                }
                if !payload.is_empty() {
                    let kind = payload[0];
                    let (name, _) = read_cstr(&payload, 1);
                    if kind == b'S' {
                        prepared.remove(&name);
                    } else if kind == b'P' {
                        portals.remove(&name);
                    }
                }
                write_msg(&mut writer, b'3', &[])?; // CloseComplete
            }
            // 'S' Sync
            b'S' => {
                skip_until_sync = false;
                write_ready_for_query(&mut writer, txn_status_byte(&session))?;
                writer
                    .flush()
                    .map_err(|e| dql_err!(ErrorCode::IoError, "pgwire::flush", "{}", e))?;
            }
            // 'X' Terminate
            b'X' => break,
            _ => {}
        }
    }
    Ok(())
}

/// Authenticate a wire client using either loopback-only empty password or full RFC 7677
/// SCRAM-SHA-256 challenge-response (including constant-time dummy round for unknown/locked users).
fn authenticate_wire<R: Read, W: Write>(
    reader: &mut R,
    writer: &mut W,
    db: &Database,
    peer_ip: IpAddr,
    username: &str,
    throttle: &AuthThrottle,
) -> DqlResult<()> {
    let user_opt = db.lookup_user(username)?;

    // Fast path: unlocked user with empty password (e.g. default `root` on localhost).
    if let Some(user) = &user_opt
        && !user.is_locked
        && matches!(user.password, PasswordAuth::Empty)
    {
        if is_loopback_peer(peer_ip) {
            throttle.record_success(peer_ip, username);
            write_auth_ok(writer)?;
            return Ok(());
        }
        throttle.record_failure(peer_ip, username);
        return Err(dql_err!(
            ErrorCode::AuthDenied,
            "pgwire::auth",
            "empty password login for user '{}' is restricted to localhost; set a password via ALTER USER {} WITH PASSWORD '...'",
            username,
            username
        ));
    }

    // All passworded, locked, and unknown users go through SASL SCRAM-SHA-256.
    write_auth_sasl(writer)?;
    writer
        .flush()
        .map_err(|e| dql_err!(ErrorCode::IoError, "pgwire::sasl_flush", "{}", e))?;

    let init_payload = read_sasl_message(reader)?;
    let (mech, mut pos) = read_cstr(&init_payload, 0);
    if mech != SASL_MECHANISM_SCRAM_SHA256 {
        throttle.record_failure(peer_ip, username);
        return Err(dql_err!(
            ErrorCode::AuthFailed,
            "pgwire::sasl",
            "unsupported SASL mechanism '{}' (expected SCRAM-SHA-256)",
            mech
        ));
    }
    if pos + 4 > init_payload.len() {
        throttle.record_failure(peer_ip, username);
        return Err(dql_err!(
            ErrorCode::ProtocolError,
            "pgwire::sasl",
            "truncated SASLInitialResponse"
        ));
    }
    let init_len = read_i32_be(&init_payload, &mut pos);
    if init_len <= 0 {
        throttle.record_failure(peer_ip, username);
        return Err(dql_err!(
            ErrorCode::AuthFailed,
            "pgwire::sasl",
            "missing SCRAM client-first-message"
        ));
    }
    let end = pos.checked_add(init_len as usize).ok_or_else(|| {
        dql_err!(
            ErrorCode::ProtocolError,
            "pgwire::sasl",
            "invalid SASLInitialResponse length"
        )
    })?;
    let Some(client_first_bytes) = init_payload.get(pos..end) else {
        throttle.record_failure(peer_ip, username);
        return Err(dql_err!(
            ErrorCode::ProtocolError,
            "pgwire::sasl",
            "truncated SCRAM client-first-message"
        ));
    };
    let client_first = std::str::from_utf8(client_first_bytes).map_err(|_| {
        throttle.record_failure(peer_ip, username);
        dql_err!(
            ErrorCode::AuthFailed,
            "pgwire::sasl",
            "non-UTF8 SCRAM client-first-message"
        )
    })?;

    let is_locked = user_opt.as_ref().is_some_and(|u| u.is_locked);
    let (challenge, server_first) = match &user_opt {
        Some(user) if !user.is_locked => match &user.password {
            PasswordAuth::ScramSha256 {
                iterations,
                salt,
                stored_key,
                server_key,
            } => ScramServerChallenge::start(
                client_first,
                salt,
                *iterations,
                *stored_key,
                *server_key,
            )?,
            PasswordAuth::Empty => ScramServerChallenge::start_dummy(client_first, username)?,
        },
        _ => ScramServerChallenge::start_dummy(client_first, username)?,
    };

    write_auth_sasl_continue(writer, &server_first)?;
    writer
        .flush()
        .map_err(|e| dql_err!(ErrorCode::IoError, "pgwire::sasl_flush", "{}", e))?;

    let final_payload = read_sasl_message(reader)?;
    let client_final = std::str::from_utf8(&final_payload).map_err(|_| {
        throttle.record_failure(peer_ip, username);
        dql_err!(
            ErrorCode::AuthFailed,
            "pgwire::sasl",
            "non-UTF8 SCRAM client-final-message"
        )
    })?;

    match challenge.verify_client_final(client_final) {
        Ok(server_final) => {
            throttle.record_success(peer_ip, username);
            write_auth_sasl_final(writer, &server_final)?;
            write_auth_ok(writer)?;
            Ok(())
        }
        Err(_) => {
            throttle.record_failure(peer_ip, username);
            if is_locked {
                Err(dql_err!(
                    ErrorCode::AuthDenied,
                    "pgwire::auth",
                    "account '{}' is locked",
                    username
                ))
            } else {
                Err(dql_err!(
                    ErrorCode::AuthFailed,
                    "pgwire::auth",
                    "password authentication failed for user '{}'",
                    username
                ))
            }
        }
    }
}

fn read_sasl_message<R: Read>(reader: &mut R) -> DqlResult<Vec<u8>> {
    let mut tag = [0u8; 1];
    reader.read_exact(&mut tag).map_err(|e| {
        dql_err!(
            ErrorCode::AuthFailed,
            "pgwire::sasl",
            "connection closed during authentication: {}",
            e
        )
    })?;
    if tag[0] != b'p' {
        return Err(dql_err!(
            ErrorCode::ProtocolError,
            "pgwire::sasl",
            "expected SASL password message ('p'), got 0x{:02x}",
            tag[0]
        ));
    }
    let mut len_buf = [0u8; 4];
    reader.read_exact(&mut len_buf).map_err(|e| {
        dql_err!(
            ErrorCode::AuthFailed,
            "pgwire::sasl",
            "connection closed during authentication: {}",
            e
        )
    })?;
    let len = u32::from_be_bytes(len_buf) as usize;
    if !(4..=16_384).contains(&len) {
        return Err(dql_err!(
            ErrorCode::ProtocolError,
            "pgwire::sasl",
            "invalid SASL message length {}",
            len
        ));
    }
    let mut payload = vec![0u8; len - 4];
    reader.read_exact(&mut payload).map_err(|e| {
        dql_err!(
            ErrorCode::AuthFailed,
            "pgwire::sasl",
            "connection closed during authentication: {}",
            e
        )
    })?;
    Ok(payload)
}

fn parse_startup_params(buf: &[u8]) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut pos = 0;
    while pos < buf.len() {
        let (k, next) = read_cstr(buf, pos);
        if k.is_empty() {
            break;
        }
        let (v, after) = read_cstr(buf, next);
        out.push((k, v));
        pos = after;
    }
    out
}

#[inline]
fn resolve_format_code(formats: &[u16], idx: usize) -> u16 {
    if formats.is_empty() {
        0
    } else if formats.len() == 1 {
        formats[0]
    } else {
        formats.get(idx).copied().unwrap_or(0)
    }
}

fn parse_parse_payload(payload: &[u8]) -> DqlResult<(String, String, Vec<u32>)> {
    let (name, next) = read_cstr(payload, 0);
    let (sql, mut pos) = read_cstr(payload, next);
    if pos + 2 > payload.len() {
        return Ok((name, sql, Vec::new()));
    }
    let oid_count = read_u16_be(payload, &mut pos) as usize;
    let oid_bytes = oid_count.checked_mul(4).ok_or_else(|| {
        dql_err!(
            ErrorCode::ProtocolError,
            "pgwire::parse",
            "parameter OID count overflow"
        )
    })?;
    let end = pos.checked_add(oid_bytes).ok_or_else(|| {
        dql_err!(
            ErrorCode::ProtocolError,
            "pgwire::parse",
            "truncated parse parameter OIDs"
        )
    })?;
    if end > payload.len() {
        return Err(dql_err!(
            ErrorCode::ProtocolError,
            "pgwire::parse",
            "truncated parse parameter OIDs"
        ));
    }
    let mut oids = Vec::with_capacity(oid_count);
    for _ in 0..oid_count {
        let oid = u32::from_be_bytes([
            payload[pos],
            payload[pos + 1],
            payload[pos + 2],
            payload[pos + 3],
        ]);
        pos += 4;
        oids.push(oid);
    }
    Ok((name, sql, oids))
}

fn parse_bind_payload(
    payload: &[u8],
    expected_types: &[Option<DataType>],
) -> DqlResult<(String, String, Vec<ScalarValue>, Vec<u16>)> {
    let (portal_name, pos) = read_cstr(payload, 0);
    let (stmt_name, mut pos) = read_cstr(payload, pos);
    if pos + 2 > payload.len() {
        return Err(dql_err!(
            ErrorCode::ProtocolError,
            "pgwire::bind",
            "truncated bind format code count"
        ));
    }
    let fmt_count = read_u16_be(payload, &mut pos) as usize;
    let fmt_bytes = fmt_count.checked_mul(2).ok_or_else(|| {
        dql_err!(
            ErrorCode::ProtocolError,
            "pgwire::bind",
            "format count overflow"
        )
    })?;
    if pos.checked_add(fmt_bytes).is_none_or(|e| e > payload.len()) {
        return Err(dql_err!(
            ErrorCode::ProtocolError,
            "pgwire::bind",
            "truncated bind format codes"
        ));
    }
    let mut param_formats = Vec::with_capacity(fmt_count);
    for _ in 0..fmt_count {
        let code = read_u16_be(payload, &mut pos);
        if code > 1 {
            return Err(dql_err!(
                ErrorCode::ProtocolError,
                "pgwire::bind",
                "unsupported parameter format code {}",
                code
            ));
        }
        param_formats.push(code);
    }

    if pos + 2 > payload.len() {
        return Err(dql_err!(
            ErrorCode::ProtocolError,
            "pgwire::bind",
            "truncated bind parameter count"
        ));
    }
    let param_count = read_u16_be(payload, &mut pos) as usize;
    let mut params = Vec::with_capacity(param_count.min(1024));
    for i in 0..param_count {
        if pos + 4 > payload.len() {
            return Err(dql_err!(
                ErrorCode::ProtocolError,
                "pgwire::bind",
                "truncated bind parameter length"
            ));
        }
        let plen = read_i32_be(payload, &mut pos);
        if plen < 0 {
            params.push(ScalarValue::Null);
        } else {
            let plen = plen as usize;
            let end = pos.checked_add(plen).ok_or_else(|| {
                dql_err!(
                    ErrorCode::ProtocolError,
                    "pgwire::bind",
                    "bind parameter length overflow"
                )
            })?;
            let Some(slice) = payload.get(pos..end) else {
                return Err(dql_err!(
                    ErrorCode::ProtocolError,
                    "pgwire::bind",
                    "truncated bind parameter value"
                ));
            };
            pos = end;
            let fmt = resolve_format_code(&param_formats, i);
            let expected = expected_types.get(i).and_then(|t| t.as_ref());
            params.push(decode_pg_param(slice, fmt, expected)?);
        }
    }

    // Read result-column format codes
    let mut result_formats = Vec::new();
    if pos + 2 <= payload.len() {
        let rfmt_count = read_u16_be(payload, &mut pos) as usize;
        let rfmt_bytes = rfmt_count.checked_mul(2).ok_or_else(|| {
            dql_err!(
                ErrorCode::ProtocolError,
                "pgwire::bind",
                "result format count overflow"
            )
        })?;
        if pos
            .checked_add(rfmt_bytes)
            .is_none_or(|e| e > payload.len())
        {
            return Err(dql_err!(
                ErrorCode::ProtocolError,
                "pgwire::bind",
                "truncated bind result format codes"
            ));
        }
        result_formats.reserve(rfmt_count);
        for _ in 0..rfmt_count {
            let code = read_u16_be(payload, &mut pos);
            if code > 1 {
                return Err(dql_err!(
                    ErrorCode::ProtocolError,
                    "pgwire::bind",
                    "unsupported result format code {}",
                    code
                ));
            }
            result_formats.push(code);
        }
    }

    Ok((portal_name, stmt_name, params, result_formats))
}

fn decode_pg_param(slice: &[u8], fmt: u16, expected: Option<&DataType>) -> DqlResult<ScalarValue> {
    if fmt == 0 {
        let s = std::str::from_utf8(slice)
            .map_err(|_| {
                dql_err!(
                    ErrorCode::ProtocolError,
                    "pgwire::bind",
                    "invalid UTF-8 in text parameter"
                )
            })?
            .to_string();
        return match expected {
            None | Some(DataType::Text) => Ok(ScalarValue::Text(s)),
            Some(dt) => ScalarValue::Text(s).cast_to(dt),
        };
    }

    // Binary format (fmt == 1)
    match expected {
        Some(DataType::Bool) => {
            if slice.len() != 1 {
                return Err(dql_err!(
                    ErrorCode::ProtocolError,
                    "pgwire::bind",
                    "invalid binary bool length {}",
                    slice.len()
                ));
            }
            Ok(ScalarValue::Bool(slice[0] != 0))
        }
        Some(DataType::Int8) => match slice.len() {
            1 => Ok(ScalarValue::Int8(slice[0] as i8)),
            2 => {
                let v = i16::from_be_bytes([slice[0], slice[1]]);
                i8::try_from(v).map(ScalarValue::Int8).map_err(|_| {
                    dql_err!(
                        ErrorCode::NumericOverflow,
                        "pgwire::bind",
                        "binary int8 out of range"
                    )
                })
            }
            n => Err(dql_err!(
                ErrorCode::ProtocolError,
                "pgwire::bind",
                "invalid binary int8 length {}",
                n
            )),
        },
        Some(DataType::Int16) => {
            if slice.len() != 2 {
                return Err(dql_err!(
                    ErrorCode::ProtocolError,
                    "pgwire::bind",
                    "invalid binary int16 length {}",
                    slice.len()
                ));
            }
            Ok(ScalarValue::Int16(i16::from_be_bytes([slice[0], slice[1]])))
        }
        Some(DataType::Int32) => match slice.len() {
            4 => Ok(ScalarValue::Int32(i32::from_be_bytes([
                slice[0], slice[1], slice[2], slice[3],
            ]))),
            2 => Ok(ScalarValue::Int32(
                i16::from_be_bytes([slice[0], slice[1]]) as i32
            )),
            n => Err(dql_err!(
                ErrorCode::ProtocolError,
                "pgwire::bind",
                "invalid binary int32 length {}",
                n
            )),
        },
        Some(DataType::Int64) => match slice.len() {
            8 => Ok(ScalarValue::Int64(i64::from_be_bytes([
                slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
            ]))),
            4 => Ok(ScalarValue::Int64(
                i32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]]) as i64,
            )),
            2 => Ok(ScalarValue::Int64(
                i16::from_be_bytes([slice[0], slice[1]]) as i64
            )),
            n => Err(dql_err!(
                ErrorCode::ProtocolError,
                "pgwire::bind",
                "invalid binary int64 length {}",
                n
            )),
        },
        Some(DataType::Float32) => {
            if slice.len() != 4 {
                return Err(dql_err!(
                    ErrorCode::ProtocolError,
                    "pgwire::bind",
                    "invalid binary float32 length {}",
                    slice.len()
                ));
            }
            Ok(ScalarValue::Float32(f32::from_be_bytes([
                slice[0], slice[1], slice[2], slice[3],
            ])))
        }
        Some(DataType::Float64) => {
            match slice.len() {
                8 => Ok(ScalarValue::Float64(f64::from_be_bytes([
                    slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
                ]))),
                4 => Ok(ScalarValue::Float64(f32::from_be_bytes([
                    slice[0], slice[1], slice[2], slice[3],
                ]) as f64)),
                n => Err(dql_err!(
                    ErrorCode::ProtocolError,
                    "pgwire::bind",
                    "invalid binary float64 length {}",
                    n
                )),
            }
        }
        Some(DataType::Decimal(p, s)) => {
            let (m, sc) = decode_pg_numeric_binary(slice)?;
            let (fm, fs) = crate::types::decimal_fit_column(m, sc, *p, *s)?;
            Ok(ScalarValue::Decimal(fm, fs))
        }
        Some(DataType::Date) => {
            if slice.len() != 4 {
                return Err(dql_err!(
                    ErrorCode::ProtocolError,
                    "pgwire::bind",
                    "invalid binary date length {}",
                    slice.len()
                ));
            }
            let pg_days = i32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]]);
            let unix_days = pg_days.checked_add(PG_EPOCH_DAYS).ok_or_else(|| {
                dql_err!(
                    ErrorCode::NumericOverflow,
                    "pgwire::bind",
                    "date value out of range"
                )
            })?;
            Ok(ScalarValue::Date(unix_days))
        }
        Some(DataType::Timestamp) => {
            if slice.len() != 8 {
                return Err(dql_err!(
                    ErrorCode::ProtocolError,
                    "pgwire::bind",
                    "invalid binary timestamp length {}",
                    slice.len()
                ));
            }
            let pg_us = i64::from_be_bytes([
                slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
            ]);
            let unix_us = pg_us.checked_add(PG_EPOCH_MICROS).ok_or_else(|| {
                dql_err!(
                    ErrorCode::NumericOverflow,
                    "pgwire::bind",
                    "timestamp value out of range"
                )
            })?;
            Ok(ScalarValue::Timestamp(unix_us))
        }
        Some(DataType::Uuid) => {
            if slice.len() != 16 {
                return Err(dql_err!(
                    ErrorCode::ProtocolError,
                    "pgwire::bind",
                    "invalid binary uuid length {}",
                    slice.len()
                ));
            }
            let mut u = [0u8; 16];
            u.copy_from_slice(slice);
            Ok(ScalarValue::Uuid(u))
        }
        Some(DataType::Bytes) => Ok(ScalarValue::Bytes(slice.to_vec())),
        Some(DataType::Text) => {
            let s = std::str::from_utf8(slice).map_err(|_| {
                dql_err!(
                    ErrorCode::ProtocolError,
                    "pgwire::bind",
                    "invalid UTF-8 in binary text parameter"
                )
            })?;
            Ok(ScalarValue::Text(s.to_string()))
        }
        Some(DataType::Vector(dim)) => {
            let s = std::str::from_utf8(slice).map_err(|_| {
                dql_err!(
                    ErrorCode::ProtocolError,
                    "pgwire::bind",
                    "invalid UTF-8 in vector parameter"
                )
            })?;
            ScalarValue::Text(s.to_string()).cast_to(&DataType::Vector(*dim))
        }
        None => match std::str::from_utf8(slice) {
            Ok(s) => Ok(ScalarValue::Text(s.to_string())),
            Err(_) => Ok(ScalarValue::Bytes(slice.to_vec())),
        },
    }
}

/// Decode PostgreSQL binary `NUMERIC` (OID 1700) base-10000 representation into exact `(mantissa, scale)`.
pub(crate) fn decode_pg_numeric_binary(bytes: &[u8]) -> DqlResult<(i128, u8)> {
    if bytes.len() < 8 {
        return Err(dql_err!(
            ErrorCode::ProtocolError,
            "pgwire::numeric",
            "truncated binary NUMERIC header"
        ));
    }
    let ndigits = u16::from_be_bytes([bytes[0], bytes[1]]) as usize;
    let weight = i16::from_be_bytes([bytes[2], bytes[3]]);
    let sign = u16::from_be_bytes([bytes[4], bytes[5]]);
    let dscale = u16::from_be_bytes([bytes[6], bytes[7]]);
    if bytes.len() != 8 + ndigits * 2 {
        return Err(dql_err!(
            ErrorCode::ProtocolError,
            "pgwire::numeric",
            "invalid binary NUMERIC length {} for {} digits",
            bytes.len(),
            ndigits
        ));
    }
    if sign != 0x0000 && sign != 0x4000 {
        return Err(dql_err!(
            ErrorCode::TypeError,
            "pgwire::numeric",
            "NUMERIC NaN/Infinity is not supported"
        ));
    }
    if dscale as u8 > crate::types::MAX_DECIMAL_SCALE
        || dscale > crate::types::MAX_DECIMAL_SCALE as u16
    {
        return Err(dql_err!(
            ErrorCode::NumericOverflow,
            "pgwire::numeric",
            "NUMERIC scale {} exceeds maximum {}",
            dscale,
            crate::types::MAX_DECIMAL_SCALE
        ));
    }
    if ndigits == 0 {
        return Ok((0, dscale as u8));
    }
    let min_exp = 4 * (weight as i32 - (ndigits as i32 - 1));
    let work_scale_i32 = (dscale as i32).max((-min_exp).max(0));
    if work_scale_i32 > crate::types::MAX_DECIMAL_SCALE as i32 {
        return Err(dql_err!(
            ErrorCode::NumericOverflow,
            "pgwire::numeric",
            "binary NUMERIC scale overflow"
        ));
    }
    let mut acc: u128 = 0;
    for i in 0..ndigits {
        let off = 8 + i * 2;
        let d = u16::from_be_bytes([bytes[off], bytes[off + 1]]);
        if d >= 10_000 {
            return Err(dql_err!(
                ErrorCode::ProtocolError,
                "pgwire::numeric",
                "invalid base-10000 digit {} in binary NUMERIC",
                d
            ));
        }
        if d == 0 {
            continue;
        }
        let exp10 = 4 * (weight as i32 - i as i32) + work_scale_i32;
        if exp10 < 0 || exp10 > crate::types::MAX_DECIMAL_PRECISION as i32 {
            return Err(dql_err!(
                ErrorCode::NumericOverflow,
                "pgwire::numeric",
                "binary NUMERIC magnitude overflow"
            ));
        }
        let mult = crate::types::pow10_u128(exp10 as u8).ok_or_else(|| {
            dql_err!(
                ErrorCode::NumericOverflow,
                "pgwire::numeric",
                "binary NUMERIC magnitude overflow"
            )
        })?;
        let term = (d as u128).checked_mul(mult).ok_or_else(|| {
            dql_err!(
                ErrorCode::NumericOverflow,
                "pgwire::numeric",
                "binary NUMERIC overflow"
            )
        })?;
        acc = acc.checked_add(term).ok_or_else(|| {
            dql_err!(
                ErrorCode::NumericOverflow,
                "pgwire::numeric",
                "binary NUMERIC overflow"
            )
        })?;
    }
    let signed = if sign == 0x4000 {
        if acc == (i128::MAX as u128) + 1 {
            i128::MIN
        } else {
            -i128::try_from(acc).map_err(|_| {
                dql_err!(
                    ErrorCode::NumericOverflow,
                    "pgwire::numeric",
                    "binary NUMERIC overflow"
                )
            })?
        }
    } else {
        i128::try_from(acc).map_err(|_| {
            dql_err!(
                ErrorCode::NumericOverflow,
                "pgwire::numeric",
                "binary NUMERIC overflow"
            )
        })?
    };
    let final_scale = dscale as u8;
    let final_mantissa = if work_scale_i32 as u8 > final_scale {
        crate::types::decimal_rescale(signed, work_scale_i32 as u8, final_scale)?
    } else {
        signed
    };
    Ok((final_mantissa, final_scale))
}

/// Encode exact `(mantissa, scale)` into PostgreSQL binary `NUMERIC` (OID 1700) base-10000 wire format.
pub(crate) fn encode_pg_numeric_binary(mantissa: i128, scale: u8) -> Vec<u8> {
    let dscale = scale as u16;
    if mantissa == 0 {
        let mut out = Vec::with_capacity(8);
        out.extend_from_slice(&0_u16.to_be_bytes());
        out.extend_from_slice(&0_i16.to_be_bytes());
        out.extend_from_slice(&0x0000_u16.to_be_bytes());
        out.extend_from_slice(&dscale.to_be_bytes());
        return out;
    }
    let sign: u16 = if mantissa < 0 { 0x4000 } else { 0x0000 };
    let digits_str = mantissa.unsigned_abs().to_string();
    let s = scale as usize;
    let (int_str, frac_str): (String, String) = if s == 0 {
        (digits_str, String::new())
    } else if digits_str.len() <= s {
        let mut frac = "0".repeat(s - digits_str.len());
        frac.push_str(&digits_str);
        (String::new(), frac)
    } else {
        let split = digits_str.len() - s;
        (
            digits_str[..split].to_string(),
            digits_str[split..].to_string(),
        )
    };

    // Group integer digits from the right in base-10000 chunks.
    let mut int_groups: Vec<u16> = Vec::new();
    let int_trimmed = int_str.trim_start_matches('0');
    if !int_trimmed.is_empty() {
        let rem = int_trimmed.len() % 4;
        let mut idx = 0;
        if rem > 0 {
            int_groups.push(int_trimmed[..rem].parse::<u16>().unwrap_or(0));
            idx = rem;
        }
        while idx < int_trimmed.len() {
            int_groups.push(int_trimmed[idx..idx + 4].parse::<u16>().unwrap_or(0));
            idx += 4;
        }
    }

    // Pad fractional digits on the right to a multiple of 4 and group in base-10000 chunks.
    let mut frac_groups: Vec<u16> = Vec::new();
    if !frac_str.is_empty() {
        let mut padded = frac_str;
        let rem = padded.len() % 4;
        if rem > 0 {
            for _ in 0..(4 - rem) {
                padded.push('0');
            }
        }
        let mut idx = 0;
        while idx < padded.len() {
            frac_groups.push(padded[idx..idx + 4].parse::<u16>().unwrap_or(0));
            idx += 4;
        }
    }

    let (weight, mut pg_digits): (i16, Vec<u16>) = if !int_groups.is_empty() {
        let w = (int_groups.len() as i16) - 1;
        int_groups.extend(frac_groups);
        (w, int_groups)
    } else {
        let lz = frac_groups.iter().take_while(|&&d| d == 0).count();
        let w = -(lz as i16) - 1;
        (w, frac_groups[lz..].to_vec())
    };

    while pg_digits.last() == Some(&0) {
        pg_digits.pop();
    }

    let mut out = Vec::with_capacity(8 + pg_digits.len() * 2);
    out.extend_from_slice(&(pg_digits.len() as u16).to_be_bytes());
    out.extend_from_slice(&weight.to_be_bytes());
    out.extend_from_slice(&sign.to_be_bytes());
    out.extend_from_slice(&dscale.to_be_bytes());
    for d in pg_digits {
        out.extend_from_slice(&d.to_be_bytes());
    }
    out
}

fn encode_pg_binary(val: &ScalarValue) -> Vec<u8> {
    match val {
        ScalarValue::Bool(b) => vec![u8::from(*b)],
        ScalarValue::Int8(v) => (*v as i16).to_be_bytes().to_vec(),
        ScalarValue::Int16(v) => v.to_be_bytes().to_vec(),
        ScalarValue::Int32(v) => v.to_be_bytes().to_vec(),
        ScalarValue::Int64(v) => v.to_be_bytes().to_vec(),
        ScalarValue::Float32(v) => v.to_be_bytes().to_vec(),
        ScalarValue::Float64(v) => v.to_be_bytes().to_vec(),
        ScalarValue::Decimal(m, s) => encode_pg_numeric_binary(*m, *s),
        ScalarValue::Text(s) => s.as_bytes().to_vec(),
        ScalarValue::Bytes(b) => b.clone(),
        ScalarValue::Date(d) => d.saturating_sub(PG_EPOCH_DAYS).to_be_bytes().to_vec(),
        ScalarValue::Timestamp(t) => t.saturating_sub(PG_EPOCH_MICROS).to_be_bytes().to_vec(),
        ScalarValue::Uuid(u) => u.to_vec(),
        ScalarValue::Vector(_) => val.to_string().into_bytes(),
        ScalarValue::Null => Vec::new(),
    }
}

fn encode_pg_text(val: &ScalarValue) -> String {
    match val {
        ScalarValue::Bool(b) => if *b { "t" } else { "f" }.to_string(),
        ScalarValue::Bytes(bytes) => {
            let mut out = String::with_capacity(2 + bytes.len() * 2);
            out.push_str("\\x");
            for b in bytes {
                use std::fmt::Write as _;
                let _ = write!(out, "{:02x}", b);
            }
            out
        }
        other => other.to_string(),
    }
}

fn pg_type_size(dt: &DataType) -> i16 {
    match dt {
        DataType::Bool => 1,
        DataType::Int8 | DataType::Int16 => 2,
        DataType::Int32 | DataType::Float32 | DataType::Date => 4,
        DataType::Int64 | DataType::Float64 | DataType::Timestamp => 8,
        DataType::Uuid => 16,
        _ => -1,
    }
}

fn pg_type_modifier(dt: &DataType) -> i32 {
    match dt {
        DataType::Decimal(p, s) if *p > 0 => (((*p as i32) << 16) | (*s as i32)) + 4,
        _ => -1,
    }
}

fn txn_status_byte(session: &Session) -> u8 {
    if session.in_aborted_transaction() {
        b'E'
    } else if session.in_transaction() {
        b'T'
    } else {
        b'I'
    }
}

fn write_query_result<W: Write>(
    w: &mut W,
    result: &QueryResult,
    send_row_desc: bool,
    result_formats: &[u16],
) -> DqlResult<()> {
    match result {
        QueryResult::Rows { columns, rows } => {
            if send_row_desc {
                write_row_description(w, columns, result_formats)?;
            }
            for row in rows {
                write_data_row(w, row, result_formats)?;
            }
            write_command_complete(w, &format!("SELECT {}", rows.len()))?;
        }
        QueryResult::Explain(plan) => {
            if send_row_desc {
                let cols = vec![OutputColumn {
                    table_alias: None,
                    name: "QUERY PLAN".to_string(),
                    data_type: DataType::Text,
                    nullable: false,
                }];
                write_row_description(w, &cols, result_formats)?;
            }
            let lines: Vec<&str> = plan.lines().collect();
            for line in &lines {
                write_data_row(w, &[ScalarValue::Text((*line).to_string())], result_formats)?;
            }
            write_command_complete(w, &format!("EXPLAIN {}", lines.len()))?;
        }
        QueryResult::Affected {
            command_tag,
            rows_affected,
        } => {
            let tag = if command_tag == "INSERT" {
                format!("INSERT 0 {}", rows_affected)
            } else if matches!(command_tag.as_str(), "UPDATE" | "DELETE") {
                format!("{} {}", command_tag, rows_affected)
            } else {
                command_tag.clone()
            };
            write_command_complete(w, &tag)?;
        }
    }
    Ok(())
}

fn write_msg<W: Write>(w: &mut W, tag: u8, body: &[u8]) -> DqlResult<()> {
    let len = (body.len() + 4) as u32;
    w.write_all(&[tag])
        .and_then(|_| w.write_all(&len.to_be_bytes()))
        .and_then(|_| w.write_all(body))
        .map_err(|e| dql_err!(ErrorCode::IoError, "pgwire::write", "{}", e))
}

fn write_auth_ok<W: Write>(w: &mut W) -> DqlResult<()> {
    write_msg(w, b'R', &AUTH_OK.to_be_bytes())
}

fn write_auth_sasl<W: Write>(w: &mut W) -> DqlResult<()> {
    let mut body = Vec::with_capacity(4 + SASL_MECHANISM_SCRAM_SHA256.len() + 2);
    body.extend_from_slice(&AUTH_SASL.to_be_bytes());
    body.extend_from_slice(SASL_MECHANISM_SCRAM_SHA256.as_bytes());
    body.push(0);
    body.push(0); // end of SASL mechanism list
    write_msg(w, b'R', &body)
}

fn write_auth_sasl_continue<W: Write>(w: &mut W, server_first: &str) -> DqlResult<()> {
    let mut body = Vec::with_capacity(4 + server_first.len());
    body.extend_from_slice(&AUTH_SASL_CONTINUE.to_be_bytes());
    body.extend_from_slice(server_first.as_bytes());
    write_msg(w, b'R', &body)
}

fn write_auth_sasl_final<W: Write>(w: &mut W, server_final: &str) -> DqlResult<()> {
    let mut body = Vec::with_capacity(4 + server_final.len());
    body.extend_from_slice(&AUTH_SASL_FINAL.to_be_bytes());
    body.extend_from_slice(server_final.as_bytes());
    write_msg(w, b'R', &body)
}

fn write_param_status<W: Write>(w: &mut W, key: &str, val: &str) -> DqlResult<()> {
    let mut body = Vec::with_capacity(key.len() + val.len() + 2);
    body.extend_from_slice(key.as_bytes());
    body.push(0);
    body.extend_from_slice(val.as_bytes());
    body.push(0);
    write_msg(w, b'S', &body)
}

fn write_backend_key_data<W: Write>(w: &mut W, pid: u32, secret: u32) -> DqlResult<()> {
    let mut body = [0u8; 8];
    body[0..4].copy_from_slice(&pid.to_be_bytes());
    body[4..8].copy_from_slice(&secret.to_be_bytes());
    write_msg(w, b'K', &body)
}

fn write_ready_for_query<W: Write>(w: &mut W, status: u8) -> DqlResult<()> {
    write_msg(w, b'Z', &[status])
}

fn write_empty_query<W: Write>(w: &mut W) -> DqlResult<()> {
    write_msg(w, b'I', &[])
}

fn write_command_complete<W: Write>(w: &mut W, tag: &str) -> DqlResult<()> {
    let mut body = Vec::with_capacity(tag.len() + 1);
    body.extend_from_slice(tag.as_bytes());
    body.push(0);
    write_msg(w, b'C', &body)
}

fn write_row_description<W: Write>(
    w: &mut W,
    cols: &[OutputColumn],
    result_formats: &[u16],
) -> DqlResult<()> {
    let mut body = Vec::with_capacity(2 + cols.len() * 32);
    body.extend_from_slice(&(cols.len() as u16).to_be_bytes());
    for (idx, col) in cols.iter().enumerate() {
        let fmt = resolve_format_code(result_formats, idx);
        body.extend_from_slice(col.name.as_bytes());
        body.push(0);
        body.extend_from_slice(&0_u32.to_be_bytes()); // table OID
        body.extend_from_slice(&0_u16.to_be_bytes()); // column attr num
        body.extend_from_slice(&col.data_type.pg_oid().to_be_bytes());
        body.extend_from_slice(&pg_type_size(&col.data_type).to_be_bytes());
        body.extend_from_slice(&pg_type_modifier(&col.data_type).to_be_bytes());
        body.extend_from_slice(&fmt.to_be_bytes());
    }
    write_msg(w, b'T', &body)
}

fn write_data_row<W: Write>(
    w: &mut W,
    row: &[ScalarValue],
    result_formats: &[u16],
) -> DqlResult<()> {
    let mut body = Vec::with_capacity(2 + row.len() * 12);
    body.extend_from_slice(&(row.len() as u16).to_be_bytes());
    for (idx, val) in row.iter().enumerate() {
        if val.is_null() {
            body.extend_from_slice(&(-1_i32).to_be_bytes());
        } else if resolve_format_code(result_formats, idx) == 1 {
            let bytes = encode_pg_binary(val);
            body.extend_from_slice(&(bytes.len() as i32).to_be_bytes());
            body.extend_from_slice(&bytes);
        } else {
            let text = encode_pg_text(val);
            let bytes = text.as_bytes();
            body.extend_from_slice(&(bytes.len() as i32).to_be_bytes());
            body.extend_from_slice(bytes);
        }
    }
    write_msg(w, b'D', &body)
}

fn write_error_response<W: Write>(w: &mut W, err: &DqlError) -> DqlResult<()> {
    write_error_with_severity(w, "ERROR", err.sqlstate(), &err.message)
}

fn write_fatal_error_response<W: Write>(w: &mut W, err: &DqlError) -> DqlResult<()> {
    write_error_with_severity(w, "FATAL", err.sqlstate(), &err.message)
}

fn write_raw_fatal_error<W: Write>(w: &mut W, sqlstate: &str, message: &str) -> DqlResult<()> {
    write_error_with_severity(w, "FATAL", sqlstate, message)
}

fn write_error_with_severity<W: Write>(
    w: &mut W,
    severity: &str,
    sqlstate: &str,
    message: &str,
) -> DqlResult<()> {
    let mut body = Vec::with_capacity(64 + message.len());
    body.push(b'S');
    body.extend_from_slice(severity.as_bytes());
    body.push(0);
    body.push(b'C');
    body.extend_from_slice(sqlstate.as_bytes());
    body.push(0);
    body.push(b'M');
    body.extend_from_slice(message.as_bytes());
    body.push(0);
    body.push(0); // terminator
    write_msg(w, b'E', &body)
}

fn read_cstr(buf: &[u8], start: usize) -> (String, usize) {
    if start >= buf.len() {
        return (String::new(), buf.len());
    }
    let mut end = start;
    while end < buf.len() && buf[end] != 0 {
        end += 1;
    }
    let s = String::from_utf8_lossy(&buf[start..end]).to_string();
    (s, (end + 1).min(buf.len()))
}

fn read_u16_be(buf: &[u8], pos: &mut usize) -> u16 {
    if *pos + 2 > buf.len() {
        return 0;
    }
    let v = u16::from_be_bytes([buf[*pos], buf[*pos + 1]]);
    *pos += 2;
    v
}

fn read_i32_be(buf: &[u8], pos: &mut usize) -> i32 {
    if *pos + 4 > buf.len() {
        return -1;
    }
    let v = i32::from_be_bytes([buf[*pos], buf[*pos + 1], buf[*pos + 2], buf[*pos + 3]]);
    *pos += 4;
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::{Ipv4Addr, Ipv6Addr};

    #[test]
    fn loopback_peer_classification_for_empty_password_policy() {
        assert!(is_loopback_peer(IpAddr::V4(Ipv4Addr::LOCALHOST)));
        assert!(is_loopback_peer(IpAddr::V4(Ipv4Addr::new(127, 0, 1, 1))));
        assert!(is_loopback_peer(IpAddr::V6(Ipv6Addr::LOCALHOST)));
        assert!(is_loopback_peer(IpAddr::V6(
            Ipv4Addr::LOCALHOST.to_ipv6_mapped()
        )));

        assert!(!is_loopback_peer(IpAddr::V4(Ipv4Addr::new(
            192, 168, 1, 10
        ))));
        assert!(!is_loopback_peer(IpAddr::V4(Ipv4Addr::new(10, 0, 0, 5))));
        assert!(!is_loopback_peer(IpAddr::V4(Ipv4Addr::new(203, 0, 113, 9))));
        assert!(!is_loopback_peer(IpAddr::V6(
            Ipv4Addr::new(192, 168, 1, 10).to_ipv6_mapped()
        )));
    }

    #[test]
    fn non_loopback_empty_password_is_rejected_with_28000() {
        let db = Database::open_in_memory().unwrap();
        let throttle = AuthThrottle::new();
        let mut reader: &[u8] = &[];
        let mut writer: Vec<u8> = Vec::new();
        let err = authenticate_wire(
            &mut reader,
            &mut writer,
            &db,
            IpAddr::V4(Ipv4Addr::new(192, 168, 1, 50)),
            "root",
            &throttle,
        )
        .unwrap_err();
        assert_eq!(err.error_code, ErrorCode::AuthDenied);
        assert_eq!(err.sqlstate(), "28000");
    }

    #[test]
    fn malformed_bind_payload_returns_protocol_error_without_panic() {
        // Portal "", Stmt "", 0 format codes, 1 param with bogus length 999999
        let mut bad = Vec::new();
        bad.push(0);
        bad.push(0);
        bad.extend_from_slice(&0u16.to_be_bytes());
        bad.extend_from_slice(&1u16.to_be_bytes());
        bad.extend_from_slice(&999_999i32.to_be_bytes());
        let err = parse_bind_payload(&bad, &[]).unwrap_err();
        assert_eq!(err.error_code, ErrorCode::ProtocolError);
    }

    #[test]
    fn pg_numeric_binary_codec_round_trip() {
        let cases = [
            "0",
            "0.00",
            "0.1",
            "0.3",
            "0.005",
            "0.00005",
            "-0.00005",
            "12345.67",
            "-98765432101234567890.12345678",
            "10000",
            "10000.0001",
        ];
        for s in cases {
            let (m, sc) = crate::types::parse_decimal(s).unwrap();
            let bin = encode_pg_numeric_binary(m, sc);
            let (dm, dsc) = decode_pg_numeric_binary(&bin).unwrap();
            assert_eq!((dm, dsc), (m, sc), "round-trip failed for {s}");
        }
    }
}
