use std::{
    io::{BufReader, BufWriter, Read, Write},
    net::{SocketAddr, TcpListener, TcpStream},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU32, Ordering},
    },
    thread,
};

use crate::{
    checksum::FxHashMap,
    dql_err,
    engine::{Database, QueryResult, Session},
    error::{DqlError, DqlResult, ErrorCode},
    planner::OutputColumn,
    types::ScalarValue,
};

const SSL_REQUEST_CODE: u32 = 80_877_103;
const PROTOCOL_V3: u32 = 196_608; // (3 << 16) | 0

/// Multi-client PostgreSQL Wire Protocol v3.0 Server.
/// Compatible with `psql`, `psycopg`, Node `pg`, Go `pgx`, and Rust `tokio-postgres`.
pub struct PgWireServer {
    db: Database,
    listener: TcpListener,
    local_addr: SocketAddr,
    shutdown: Arc<AtomicBool>,
    active_conns: Arc<AtomicU32>,
    max_conns: u32,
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
                Ok((stream, _peer)) => {
                    let cur = self.active_conns.fetch_add(1, Ordering::AcqRel) + 1;
                    if cur > self.max_conns {
                        self.active_conns.fetch_sub(1, Ordering::AcqRel);
                        let _ = stream.shutdown(std::net::Shutdown::Both);
                        continue;
                    }
                    let _ = stream.set_nonblocking(false);
                    let _ = stream.set_nodelay(true);
                    let db = self.db.clone();
                    let active = Arc::clone(&self.active_conns);
                    let pid = next_pid;
                    next_pid = next_pid.wrapping_add(1);
                    thread::spawn(move || {
                        let _ = handle_connection(stream, db, pid);
                        active.fetch_sub(1, Ordering::AcqRel);
                    });
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(std::time::Duration::from_millis(2));
                }
                Err(_) => break,
            }
        }
        Ok(())
    }

    /// Handle a single connection synchronously (useful for deterministic tests).
    pub fn accept_one(&self) -> DqlResult<()> {
        let _ = self.listener.set_nonblocking(false);
        let (stream, _) = self
            .listener
            .accept()
            .map_err(|e| dql_err!(ErrorCode::IoError, "pgwire::accept_one", "{}", e))?;
        let _ = stream.set_nodelay(true);
        handle_connection(stream, self.db.clone(), 1000)
    }
}

struct PreparedStmt {
    sql: String,
    param_count: usize,
}

struct Portal {
    sql: String,
    params: Vec<ScalarValue>,
    described: bool,
}

fn handle_connection(stream: TcpStream, db: Database, backend_pid: u32) -> DqlResult<()> {
    let reader_stream = stream
        .try_clone()
        .map_err(|e| dql_err!(ErrorCode::IoError, "pgwire::clone", "{}", e))?;
    let mut reader = BufReader::new(reader_stream);
    let mut writer = BufWriter::new(stream);

    // Phase 1: Startup / optional SSL negotiation
    loop {
        let mut len_buf = [0u8; 4];
        if reader.read_exact(&mut len_buf).is_err() {
            return Ok(());
        }
        let len = u32::from_be_bytes(len_buf) as usize;
        if !(8..=1024 * 1024).contains(&len) {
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
        if code != PROTOCOL_V3 {
            return Err(dql_err!(
                ErrorCode::ProtocolError,
                "pgwire::startup",
                "unsupported protocol version {}",
                code
            ));
        }
        break;
    }

    // Send AuthenticationOk + Server Parameters + BackendKeyData + ReadyForQuery
    write_auth_ok(&mut writer)?;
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
    write_backend_key_data(&mut writer, backend_pid, 0x1234_5678)?;
    write_ready_for_query(&mut writer, b'I')?;
    writer
        .flush()
        .map_err(|e| dql_err!(ErrorCode::IoError, "pgwire::flush", "{}", e))?;

    // Phase 2: Query Loop (Simple Query + Extended Query Protocol)
    let mut session = db.new_session();
    let mut prepared: FxHashMap<String, PreparedStmt> = FxHashMap::default();
    let mut portals: FxHashMap<String, Portal> = FxHashMap::default();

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
                let sql = read_cstr(&payload, 0).0;
                if sql.trim().is_empty() {
                    write_empty_query(&mut writer)?;
                } else {
                    match session.execute(&sql) {
                        Ok(results) => {
                            if results.is_empty() {
                                write_empty_query(&mut writer)?;
                            } else {
                                for res in results {
                                    write_query_result(&mut writer, &res, true)?;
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
                let (name, next) = read_cstr(&payload, 0);
                let (sql, mut pos) = read_cstr(&payload, next);
                let param_count = read_u16_be(&payload, &mut pos) as usize;
                prepared.insert(name, PreparedStmt { sql, param_count });
                write_msg(&mut writer, b'1', &[])?; // ParseComplete
            }
            // 'B' Bind (Extended Query)
            b'B' => {
                let (portal_name, pos) = read_cstr(&payload, 0);
                let (stmt_name, mut pos) = read_cstr(&payload, pos);
                // Skip param format codes
                let fmt_count = read_u16_be(&payload, &mut pos) as usize;
                pos += fmt_count * 2;
                // Read parameter values
                let param_count = read_u16_be(&payload, &mut pos) as usize;
                let mut params = Vec::with_capacity(param_count);
                for _ in 0..param_count {
                    let plen = read_i32_be(&payload, &mut pos);
                    if plen < 0 {
                        params.push(ScalarValue::Null);
                    } else {
                        let plen = plen as usize;
                        let s = String::from_utf8_lossy(&payload[pos..pos + plen]).to_string();
                        pos += plen;
                        // Smart literal inference for text-format parameters
                        if let Ok(i) = s.parse::<i64>() {
                            params.push(ScalarValue::Int64(i));
                        } else if let Ok(f) = s.parse::<f64>() {
                            params.push(ScalarValue::Float64(f));
                        } else {
                            params.push(ScalarValue::Text(s));
                        }
                    }
                }
                if let Some(stmt) = prepared.get(&stmt_name) {
                    portals.insert(
                        portal_name,
                        Portal {
                            sql: stmt.sql.clone(),
                            params,
                            described: false,
                        },
                    );
                    write_msg(&mut writer, b'2', &[])?; // BindComplete
                } else {
                    write_error_response(
                        &mut writer,
                        &dql_err!(
                            ErrorCode::NotFound,
                            "pgwire::bind",
                            "prepared statement '{}' not found",
                            stmt_name
                        ),
                    )?;
                }
            }
            // 'D' Describe ('S' = Statement, 'P' = Portal)
            b'D' => {
                let kind = payload.first().copied().unwrap_or(b'P');
                let (name, _) = read_cstr(&payload, 1);
                if kind == b'S' {
                    if let Some(stmt) = prepared.get(&name) {
                        // Send ParameterDescription ('t')
                        let mut pbody = Vec::with_capacity(2 + stmt.param_count * 4);
                        pbody.extend_from_slice(&(stmt.param_count as u16).to_be_bytes());
                        for _ in 0..stmt.param_count {
                            pbody.extend_from_slice(&25_u32.to_be_bytes()); // TEXT OID fallback
                        }
                        write_msg(&mut writer, b't', &pbody)?;
                        match session.describe_query(&stmt.sql) {
                            Ok(Some(cols)) => write_row_description(&mut writer, &cols)?,
                            _ => write_msg(&mut writer, b'n', &[])?,
                        }
                    } else {
                        write_msg(&mut writer, b'n', &[])?;
                    }
                } else if let Some(portal) = portals.get_mut(&name) {
                    match session.describe_query(&portal.sql) {
                        Ok(Some(cols)) => {
                            portal.described = true;
                            write_row_description(&mut writer, &cols)?;
                        }
                        _ => write_msg(&mut writer, b'n', &[])?,
                    }
                } else {
                    write_msg(&mut writer, b'n', &[])?;
                }
            }
            // 'E' Execute
            b'E' => {
                let (portal_name, _) = read_cstr(&payload, 0);
                if let Some(portal) = portals.get(&portal_name) {
                    let send_row_desc = !portal.described;
                    match session.execute_params(&portal.sql, &portal.params) {
                        Ok(results) => {
                            for res in results {
                                write_query_result(&mut writer, &res, send_row_desc)?;
                            }
                        }
                        Err(err) => {
                            write_error_response(&mut writer, &err)?;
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
                }
            }
            // 'C' Close
            b'C' => {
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

fn txn_status_byte(session: &Session) -> u8 {
    if session.in_transaction() { b'T' } else { b'I' }
}

fn write_query_result<W: Write>(
    w: &mut W,
    result: &QueryResult,
    send_row_desc: bool,
) -> DqlResult<()> {
    match result {
        QueryResult::Rows { columns, rows } => {
            if send_row_desc {
                write_row_description(w, columns)?;
            }
            for row in rows {
                write_data_row(w, row)?;
            }
            write_command_complete(w, &format!("SELECT {}", rows.len()))?;
        }
        QueryResult::Explain(plan) => {
            if send_row_desc {
                let cols = vec![OutputColumn {
                    table_alias: None,
                    name: "QUERY PLAN".to_string(),
                    data_type: crate::types::DataType::Text,
                    nullable: false,
                }];
                write_row_description(w, &cols)?;
            }
            let lines: Vec<&str> = plan.lines().collect();
            for line in &lines {
                write_data_row(w, &[ScalarValue::Text((*line).to_string())])?;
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
    write_msg(w, b'R', &0_u32.to_be_bytes())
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

fn write_row_description<W: Write>(w: &mut W, cols: &[OutputColumn]) -> DqlResult<()> {
    let mut body = Vec::with_capacity(2 + cols.len() * 32);
    body.extend_from_slice(&(cols.len() as u16).to_be_bytes());
    for col in cols {
        body.extend_from_slice(col.name.as_bytes());
        body.push(0);
        body.extend_from_slice(&0_u32.to_be_bytes()); // table OID
        body.extend_from_slice(&0_u16.to_be_bytes()); // column attr num
        body.extend_from_slice(&col.data_type.pg_oid().to_be_bytes());
        body.extend_from_slice(&(-1_i16).to_be_bytes()); // type size
        body.extend_from_slice(&(-1_i32).to_be_bytes()); // type modifier
        body.extend_from_slice(&0_u16.to_be_bytes()); // text format code
    }
    write_msg(w, b'T', &body)
}

fn write_data_row<W: Write>(w: &mut W, row: &[ScalarValue]) -> DqlResult<()> {
    let mut body = Vec::with_capacity(2 + row.len() * 12);
    body.extend_from_slice(&(row.len() as u16).to_be_bytes());
    for val in row {
        if val.is_null() {
            body.extend_from_slice(&(-1_i32).to_be_bytes());
        } else {
            let text = val.to_string();
            let bytes = text.as_bytes();
            body.extend_from_slice(&(bytes.len() as i32).to_be_bytes());
            body.extend_from_slice(bytes);
        }
    }
    write_msg(w, b'D', &body)
}

fn write_error_response<W: Write>(w: &mut W, err: &DqlError) -> DqlResult<()> {
    let mut body = Vec::with_capacity(64 + err.message.len());
    body.push(b'S');
    body.extend_from_slice(b"ERROR\0");
    body.push(b'C');
    body.extend_from_slice(err.sqlstate().as_bytes());
    body.push(0);
    body.push(b'M');
    body.extend_from_slice(err.message.as_bytes());
    body.push(0);
    body.push(0); // terminator
    write_msg(w, b'E', &body)
}

fn read_cstr(buf: &[u8], start: usize) -> (String, usize) {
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
