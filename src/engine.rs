use std::{
    ops::Bound,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, RwLock,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
    time::Instant,
};

use crate::{
    auth::{DEFAULT_ROOT_USER, PasswordAuth, RoleLevel, UserSchema},
    catalog::{
        Catalog, ColumnSchema, ColumnStats, ForeignKeySchema, SequenceSchema, TableSchema,
        TableStats,
    },
    checksum::{FxHashMap, FxHashSet},
    config::DatabaseConfig,
    dql_err,
    error::{DqlResult, ErrorCode},
    execution::{
        ColumnVector, DataBatch, ExecOptions, TableDataSource, eval_bool, eval_scalar_expr,
        execute_plan_with_options, flatten_batches,
    },
    index::{BPlusTree, ConcurrentBPlusTree, load_btree_index, save_btree_index},
    mvcc::{
        ActiveTransaction, IsolationLevel, Snapshot, TransactionManager, TupleId, TxnUndoAction,
    },
    planner::{BoundExpr, IndexBounds, OutputColumn, PhysicalPlan, QueryPlanner, TypedExpr},
    sql::{ast::*, parser::parse_sql},
    storage::{
        AnyPageStore, DiskPageStore, FreeSpaceMap, MemoryPageStore, PageStore, PageType,
        RecordSchema, RecordVersion, ShardedBufferPool, SlottedPage, VisibilityMap,
    },
    types::{CompositeKey, DataType, Row, ScalarValue, SqlKey},
    wal::{WalManager, WalRecord, WalRecordType},
};

const PARALLEL_SCAN_MIN_PAGES: usize = 32;
const MORSEL_PAGES: usize = 16;

#[derive(Debug, Clone, PartialEq)]
pub enum QueryResult {
    Rows {
        columns: Vec<OutputColumn>,
        rows: Vec<Row>,
    },
    Affected {
        command_tag: String,
        rows_affected: u64,
    },
    Explain(String),
}

/// Prepared statement metadata returned by [`Session::describe_statement`].
#[derive(Debug, Clone)]
pub struct StatementDescription {
    pub param_types: Vec<Option<DataType>>,
    pub output_columns: Option<Vec<OutputColumn>>,
}

impl QueryResult {
    pub fn into_rows(self) -> DqlResult<Vec<Row>> {
        match self {
            Self::Rows { rows, .. } => Ok(rows),
            other => Err(dql_err!(
                ErrorCode::ExecutionError,
                "result::into_rows",
                "expected row result, got {:?}",
                other
            )),
        }
    }

    /// Format result like PostgreSQL `psql` ASCII table.
    pub fn format_table(&self) -> String {
        match self {
            Self::Explain(text) => text.clone(),
            Self::Affected {
                command_tag,
                rows_affected,
            } => {
                if command_tag == "INSERT" {
                    format!("INSERT 0 {}", rows_affected)
                } else if matches!(command_tag.as_str(), "UPDATE" | "DELETE") {
                    format!("{} {}", command_tag, rows_affected)
                } else {
                    command_tag.clone()
                }
            }
            Self::Rows { columns, rows } => {
                if columns.is_empty() {
                    return "(0 columns)".to_string();
                }
                let mut widths: Vec<usize> = columns.iter().map(|c| c.name.len()).collect();
                let formatted_rows: Vec<Vec<String>> = rows
                    .iter()
                    .map(|row| {
                        row.iter()
                            .enumerate()
                            .map(|(i, v)| {
                                let s = if v.is_null() {
                                    "NULL".to_string()
                                } else {
                                    v.to_string()
                                };
                                if i < widths.len() {
                                    widths[i] = widths[i].max(s.len());
                                }
                                s
                            })
                            .collect()
                    })
                    .collect();

                let mut out = String::new();
                for (i, col) in columns.iter().enumerate() {
                    if i > 0 {
                        out.push_str(" | ");
                    }
                    out.push_str(&format!(" {:width$}", col.name, width = widths[i]));
                }
                out.push('\n');
                for (i, &w) in widths.iter().enumerate() {
                    if i > 0 {
                        out.push_str("-+-");
                    }
                    out.push_str(&"-".repeat(w + 1));
                }
                out.push('\n');
                for r in &formatted_rows {
                    for (i, cell) in r.iter().enumerate() {
                        if i > 0 {
                            out.push_str(" | ");
                        }
                        let right_align = columns[i].data_type.is_numeric();
                        if right_align {
                            out.push_str(&format!(" {:>width$}", cell, width = widths[i]));
                        } else {
                            out.push_str(&format!(" {:<width$}", cell, width = widths[i]));
                        }
                    }
                    out.push('\n');
                }
                out.push_str(&format!(
                    "({} {})\n",
                    rows.len(),
                    if rows.len() == 1 { "row" } else { "rows" }
                ));
                out
            }
        }
    }

    /// Format result as RFC 4180 CSV with header row.
    pub fn format_csv(&self) -> String {
        match self {
            Self::Explain(text) => text.clone(),
            Self::Affected {
                command_tag,
                rows_affected,
            } => format!(
                "command,rows_affected\n{},{}\n",
                csv_escape(command_tag),
                rows_affected
            ),
            Self::Rows { columns, rows } => {
                let mut out = String::new();
                for (i, col) in columns.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push_str(&csv_escape(&col.name));
                }
                out.push('\n');
                for row in rows {
                    for (i, val) in row.iter().enumerate() {
                        if i > 0 {
                            out.push(',');
                        }
                        if !val.is_null() {
                            out.push_str(&csv_escape(&val.to_string()));
                        }
                    }
                    out.push('\n');
                }
                out
            }
        }
    }

    /// Format result as JSON (array of row objects for `Rows`, object for `Affected`/`Explain`).
    pub fn format_json(&self) -> String {
        match self {
            Self::Explain(text) => format!("{{\"plan\":{}}}\n", json_string(text)),
            Self::Affected {
                command_tag,
                rows_affected,
            } => format!(
                "{{\"command\":{},\"rows_affected\":{}}}\n",
                json_string(command_tag),
                rows_affected
            ),
            Self::Rows { columns, rows } => {
                let mut out = String::from("[\n");
                for (ri, row) in rows.iter().enumerate() {
                    out.push_str("  {");
                    for (ci, col) in columns.iter().enumerate() {
                        if ci > 0 {
                            out.push_str(", ");
                        }
                        out.push_str(&json_string(&col.name));
                        out.push_str(": ");
                        let val = row.get(ci).unwrap_or(&ScalarValue::Null);
                        out.push_str(&scalar_to_json(val));
                    }
                    out.push('}');
                    if ri + 1 < rows.len() {
                        out.push(',');
                    }
                    out.push('\n');
                }
                out.push_str("]\n");
                out
            }
        }
    }
}

fn csv_escape(s: &str) -> String {
    if s.contains([',', '"', '\n', '\r']) {
        let mut out = String::with_capacity(s.len() + 2);
        out.push('"');
        for ch in s.chars() {
            if ch == '"' {
                out.push_str("\"\"");
            } else {
                out.push(ch);
            }
        }
        out.push('"');
        out
    } else {
        s.to_string()
    }
}

fn json_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn scalar_to_json(v: &ScalarValue) -> String {
    match v {
        ScalarValue::Null => "null".to_string(),
        ScalarValue::Bool(b) => if *b { "true" } else { "false" }.to_string(),
        ScalarValue::Int8(n) => n.to_string(),
        ScalarValue::Int16(n) => n.to_string(),
        ScalarValue::Int32(n) => n.to_string(),
        ScalarValue::Int64(n) => n.to_string(),
        ScalarValue::Float32(f) => {
            if f.is_finite() {
                f.to_string()
            } else {
                "null".to_string()
            }
        }
        ScalarValue::Float64(f) => {
            if f.is_finite() {
                f.to_string()
            } else {
                "null".to_string()
            }
        }
        ScalarValue::Decimal(m, s) => crate::types::format_decimal(*m, *s),
        ScalarValue::Vector(vals) => {
            let mut s = String::from("[");
            for (i, x) in vals.iter().enumerate() {
                if i > 0 {
                    s.push(',');
                }
                if x.is_finite() {
                    s.push_str(&x.to_string());
                } else {
                    s.push_str("null");
                }
            }
            s.push(']');
            s
        }
        other => json_string(&other.to_string()),
    }
}

/// Bounded SQL query plan cache invalidated automatically whenever catalog DDL or ANALYZE bumps `catalog_version`.
struct QueryPlanCache {
    capacity: usize,
    catalog_version: u64,
    entries: FxHashMap<String, Arc<PhysicalPlan>>,
}

impl QueryPlanCache {
    fn new(capacity: usize) -> Self {
        Self {
            capacity,
            catalog_version: 0,
            entries: FxHashMap::default(),
        }
    }

    fn get(&self, version: u64, sql: &str) -> Option<Arc<PhysicalPlan>> {
        if self.capacity == 0 || self.catalog_version != version {
            return None;
        }
        self.entries.get(sql).cloned()
    }

    fn insert(&mut self, version: u64, sql: String, plan: Arc<PhysicalPlan>) {
        if self.capacity == 0 {
            return;
        }
        if self.catalog_version != version {
            self.entries.clear();
            self.catalog_version = version;
        } else if self.entries.len() >= self.capacity {
            self.entries.clear();
        }
        self.entries.insert(sql, plan);
    }
}

/// Fine-grained concurrent engine core.
///
/// Lock hierarchy (readers NEVER acquire `write_gate` and NEVER block other readers):
/// 1. `write_gate` (Mutex — writers, DDL, VACUUM, CHECKPOINT only)
/// 2. `catalog` (RwLock)
/// 3. `tx_mgr` (RwLock)
/// 4. `indexes` (RwLock map -> per-index `ConcurrentBPlusTree` RwLock)
/// 5. `fsm` (Mutex) / `vm` (RwLock)
/// 6. `buffer_pool` (32-shard RwLock with atomic LRU-2 on cache hits!)
/// 7. `plan_cache` (independent RwLock)
struct EngineInner {
    config: DatabaseConfig,
    data_dir: Option<PathBuf>,
    write_gate: Mutex<()>,
    catalog: RwLock<Catalog>,
    catalog_version: AtomicU64,
    buffer_pool: ShardedBufferPool<AnyPageStore>,
    fsm: Mutex<FxHashMap<u32, FreeSpaceMap>>,
    vm: RwLock<VisibilityMap>,
    wal: Option<Arc<WalManager>>,
    tx_mgr: RwLock<TransactionManager>,
    indexes: RwLock<FxHashMap<String, Arc<ConcurrentBPlusTree<CompositeKey, TupleId>>>>,
    plan_cache: RwLock<QueryPlanCache>,
}

/// High-concurrency, persistent (or in-memory), ACID Relational Database Engine.
#[derive(Clone)]
pub struct Database {
    inner: Arc<EngineInner>,
}

/// Per-connection SQL session supporting multi-statement transactions, isolation levels, savepoints,
/// and catalog-version-cached RBAC authorization.
pub struct Session {
    db: Database,
    active_txn: Option<ActiveTransaction>,
    default_isolation: IsolationLevel,
    current_user: String,
    cached_catalog_ver: u64,
    cached_role: RoleLevel,
    cached_locked: bool,
}

impl Database {
    /// Open or create a persistent on-disk database at `dir`, running full 3-phase ARIES crash
    /// recovery and fast-reloading checkpointed B+Tree indexes when up to date.
    pub fn open(dir: impl AsRef<Path>, config: DatabaseConfig) -> DqlResult<Self> {
        config.validate()?;
        let dir = dir.as_ref().to_path_buf();
        std::fs::create_dir_all(&dir).map_err(|e| {
            dql_err!(
                ErrorCode::IoError,
                "database::open",
                "failed to create data dir {}: {}",
                dir.display(),
                e
            )
        })?;

        let catalog_path = dir.join("catalog.bin");
        let pages_path = dir.join("pages.db");
        let wal_path = dir.join("dappsql.wal");

        let mut catalog = Catalog::load_from_file(&catalog_path)?;
        let disk_store = DiskPageStore::open(&pages_path, config.page_size as usize)?;
        let buffer_pool = ShardedBufferPool::new(
            config.buffer_pool_frames(),
            config.buffer_pool_shards,
            AnyPageStore::Disk(disk_store),
        );
        let wal = Arc::new(WalManager::open_with_options(
            &wal_path,
            config.wal_sync_on_commit,
        )?);

        // Run full 3-phase ARIES crash recovery directly into the sharded buffer pool.
        let recovery = wal.recover_into_sharded_pool(&buffer_pool, config.page_size as usize)?;

        // Enforce WAL-before-data whenever a dirty page is evicted or flushed.
        let wal_for_pool = Arc::clone(&wal);
        buffer_pool.set_wal_flush_hook(Arc::new(move |page_lsn| {
            if page_lsn > wal_for_pool.flushed_lsn() {
                wal_for_pool.flush()?;
            }
            Ok(())
        }));

        let mut tx_mgr = TransactionManager::default();
        tx_mgr.restore_from_recovery(
            recovery.max_txn_id,
            recovery.committed_txns.iter().copied(),
            recovery.aborted_txns.iter().copied(),
        );

        // Reconcile any newly created heap pages from WAL recovery with catalog page lists.
        let all_disk_pages = buffer_pool.store().all_page_ids();
        for pid in all_disk_pages {
            if let Ok(Some(table_id)) = buffer_pool.with_page(pid, |p| Ok(p.table_id()))
                && table_id != 0
            {
                catalog.register_table_page(table_id, pid);
            }
        }

        let plan_cap = config.plan_cache_capacity;
        let inner = EngineInner {
            config,
            data_dir: Some(dir),
            write_gate: Mutex::new(()),
            catalog: RwLock::new(catalog),
            catalog_version: AtomicU64::new(1),
            buffer_pool,
            fsm: Mutex::new(FxHashMap::default()),
            vm: RwLock::new(VisibilityMap::default()),
            wal: Some(wal),
            tx_mgr: RwLock::new(tx_mgr),
            indexes: RwLock::new(FxHashMap::default()),
            plan_cache: RwLock::new(QueryPlanCache::new(plan_cap)),
        };

        // Load persistent B+Tree indexes when up to date (LSN >= recovery.max_lsn), else rebuild!
        let min_valid_lsn = recovery.max_lsn;
        let clean_recovery = recovery.redo_applied == 0 && recovery.undo_applied == 0;
        inner.rebuild_runtime_structures(clean_recovery, min_valid_lsn)?;

        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    /// Create an ultra-fast in-memory ACID database (with sharded buffer pool, MVCC, B+Tree indexes,
    /// parallel morsel-driven scans, and Vectorized Execution).
    pub fn open_in_memory() -> DqlResult<Self> {
        Self::open_in_memory_with_config(DatabaseConfig::default())
    }

    pub fn open_in_memory_with_config(config: DatabaseConfig) -> DqlResult<Self> {
        config.validate()?;
        let store = MemoryPageStore::default();
        let buffer_pool = ShardedBufferPool::new(
            config.buffer_pool_frames(),
            config.buffer_pool_shards,
            AnyPageStore::Memory(store),
        );
        let plan_cap = config.plan_cache_capacity;
        let inner = EngineInner {
            config,
            data_dir: None,
            write_gate: Mutex::new(()),
            catalog: RwLock::new(Catalog::bootstrap()),
            catalog_version: AtomicU64::new(1),
            buffer_pool,
            fsm: Mutex::new(FxHashMap::default()),
            vm: RwLock::new(VisibilityMap::default()),
            wal: None,
            tx_mgr: RwLock::new(TransactionManager::default()),
            indexes: RwLock::new(FxHashMap::default()),
            plan_cache: RwLock::new(QueryPlanCache::new(plan_cap)),
        };
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    /// Open an embedded session logged in as the default `root` account.
    pub fn new_session(&self) -> Session {
        let ver = self.inner.catalog_version.load(Ordering::Acquire);
        let (role, locked) = self
            .inner
            .read_catalog()
            .ok()
            .and_then(|c| {
                c.lookup_user(DEFAULT_ROOT_USER)
                    .map(|u| (u.role, u.is_locked))
            })
            .unwrap_or((RoleLevel::SuperAdmin, false));
        Session {
            db: self.clone(),
            active_txn: None,
            default_isolation: IsolationLevel::ReadCommitted,
            current_user: DEFAULT_ROOT_USER.to_string(),
            cached_catalog_ver: ver,
            cached_role: role,
            cached_locked: locked,
        }
    }

    /// Open a session authenticated as `username` (used after wire-level SCRAM-SHA-256 verification).
    pub fn new_session_as(&self, username: &str) -> DqlResult<Session> {
        let ver = self.inner.catalog_version.load(Ordering::Acquire);
        let cat = self.inner.read_catalog()?;
        let user = cat.lookup_user(username).ok_or_else(|| {
            dql_err!(
                ErrorCode::AuthFailed,
                "database::new_session_as",
                "authentication failed for user '{}'",
                username
            )
        })?;
        if user.is_locked {
            return Err(dql_err!(
                ErrorCode::AuthDenied,
                "database::new_session_as",
                "account '{}' is locked",
                user.username
            ));
        }
        Ok(Session {
            db: self.clone(),
            active_txn: None,
            default_isolation: IsolationLevel::ReadCommitted,
            current_user: user.username.clone(),
            cached_catalog_ver: ver,
            cached_role: user.role,
            cached_locked: false,
        })
    }

    /// Authenticate a user with a plaintext password (for local CLI / embedded APIs) and open a session.
    pub fn authenticate_password(&self, username: &str, password: &str) -> DqlResult<Session> {
        let ver = self.inner.catalog_version.load(Ordering::Acquire);
        let cat = self.inner.read_catalog()?;
        let Some(user) = cat.lookup_user(username) else {
            return Err(dql_err!(
                ErrorCode::AuthFailed,
                "database::authenticate",
                "password authentication failed for user '{}'",
                username
            ));
        };
        if user.is_locked {
            return Err(dql_err!(
                ErrorCode::AuthDenied,
                "database::authenticate",
                "account '{}' is locked",
                user.username
            ));
        }
        if !user.password.verify_plaintext(password) {
            return Err(dql_err!(
                ErrorCode::AuthFailed,
                "database::authenticate",
                "password authentication failed for user '{}'",
                user.username
            ));
        }
        Ok(Session {
            db: self.clone(),
            active_txn: None,
            default_isolation: IsolationLevel::ReadCommitted,
            current_user: user.username.clone(),
            cached_catalog_ver: ver,
            cached_role: user.role,
            cached_locked: false,
        })
    }

    /// Look up a user record for wire-protocol authentication (`SCRAM-SHA-256`).
    pub fn lookup_user(&self, username: &str) -> DqlResult<Option<UserSchema>> {
        Ok(self.inner.read_catalog()?.lookup_user(username).cloned())
    }

    /// Set the default `root` password if and only if `root` currently has an empty password.
    /// Returns `true` if updated, `false` if `root` already had a password configured.
    pub fn set_root_password_if_empty(&self, password: &str) -> DqlResult<bool> {
        if password.is_empty() {
            return Ok(false);
        }
        let auth = PasswordAuth::from_password(password)?;
        let _gate = self.inner.lock_write_gate()?;
        let needs_set = self
            .inner
            .read_catalog()?
            .lookup_user(DEFAULT_ROOT_USER)
            .is_some_and(|u| !u.password.has_password());
        if !needs_set {
            return Ok(false);
        }
        self.inner
            .write_catalog()?
            .alter_user(DEFAULT_ROOT_USER, Some(auth), None, None)?;
        self.inner.bump_catalog_version();
        self.inner.persist_catalog()?;
        Ok(true)
    }

    /// Returns the basename of the persistent data directory, if opened from disk.
    pub fn data_dir_name(&self) -> Option<String> {
        self.inner
            .data_dir
            .as_ref()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .map(ToString::to_string)
    }

    /// Convenience one-shot SQL execution (auto-commits each statement or runs multi-statement script).
    pub fn execute(&self, sql: &str) -> DqlResult<Vec<QueryResult>> {
        let mut session = self.new_session();
        session.execute(sql)
    }

    /// Execute a single SQL statement and return its result directly.
    pub fn execute_one(&self, sql: &str) -> DqlResult<QueryResult> {
        let mut results = self.execute(sql)?;
        results.pop().ok_or_else(|| {
            dql_err!(
                ErrorCode::ExecutionError,
                "database::execute_one",
                "SQL input contained no statements"
            )
        })
    }

    /// Execute a parameterized query (`$1`, `$2`, or `?`).
    pub fn execute_params(&self, sql: &str, params: &[ScalarValue]) -> DqlResult<Vec<QueryResult>> {
        let mut session = self.new_session();
        session.execute_params(sql, params)
    }

    /// Force a clean checkpoint (flush WAL + flush BufferPool + persist B+Tree indexes + save Catalog).
    pub fn checkpoint(&self) -> DqlResult<()> {
        let _gate = self.inner.lock_write_gate()?;
        self.inner.do_checkpoint()
    }

    /// Return the configured `DatabaseConfig`.
    pub fn config(&self) -> &DatabaseConfig {
        &self.inner.config
    }
}

impl Session {
    pub fn in_transaction(&self) -> bool {
        self.active_txn.is_some()
    }

    pub fn current_user(&self) -> &str {
        &self.current_user
    }

    /// Return this session's current `RoleLevel`, refreshing from the catalog only when
    /// `catalog_version` changes (1 atomic load + 1 compare on steady-state queries, with
    /// instant live-session enforcement if the user is locked, demoted, or dropped).
    pub fn current_role(&mut self) -> DqlResult<RoleLevel> {
        let ver = self.db.inner.catalog_version.load(Ordering::Acquire);
        if self.cached_catalog_ver != ver {
            let cat = self.db.inner.read_catalog()?;
            match cat.lookup_user(&self.current_user) {
                Some(u) => {
                    self.cached_role = u.role;
                    self.cached_locked = u.is_locked;
                    self.cached_catalog_ver = ver;
                }
                None => {
                    return Err(dql_err!(
                        ErrorCode::AuthDenied,
                        "session::authorize",
                        "user '{}' no longer exists",
                        self.current_user
                    ));
                }
            }
        }
        if self.cached_locked {
            return Err(dql_err!(
                ErrorCode::AuthDenied,
                "session::authorize",
                "account '{}' is locked",
                self.current_user
            ));
        }
        Ok(self.cached_role)
    }

    fn require_role(&mut self, min_role: RoleLevel, action: &str) -> DqlResult<RoleLevel> {
        let role = self.current_role()?;
        if role < min_role {
            return Err(dql_err!(
                ErrorCode::PermissionDenied,
                "session::authorize",
                "permission denied for {} (user '{}' has role {}, requires {})",
                action,
                self.current_user,
                role.as_str(),
                min_role.as_str()
            ));
        }
        Ok(role)
    }

    fn authorize_statement(&mut self, stmt: &Statement) -> DqlResult<RoleLevel> {
        match stmt {
            Statement::Begin(_)
            | Statement::Commit(_)
            | Statement::Rollback(_)
            | Statement::Savepoint(_)
            | Statement::ReleaseSavepoint(_)
            | Statement::Select(_)
            | Statement::ShowTables
            | Statement::ShowParam(_)
            | Statement::DescribeTable(_)
            | Statement::SetSession { .. }
            | Statement::DiscardAll => self.current_role(),
            Statement::Explain(ex) => self.authorize_statement(&ex.statement),
            Statement::Insert(_) => self.require_role(RoleLevel::ReadWrite, "INSERT"),
            Statement::Update(_) => self.require_role(RoleLevel::ReadWrite, "UPDATE"),
            Statement::Delete(_) => self.require_role(RoleLevel::ReadWrite, "DELETE"),
            Statement::CreateTable(_) => self.require_role(RoleLevel::Admin, "CREATE TABLE"),
            Statement::DropTable(_) => self.require_role(RoleLevel::Admin, "DROP TABLE"),
            Statement::AlterTable(_) => self.require_role(RoleLevel::Admin, "ALTER TABLE"),
            Statement::TruncateTable(_) => self.require_role(RoleLevel::Admin, "TRUNCATE TABLE"),
            Statement::CreateIndex(_) => self.require_role(RoleLevel::Admin, "CREATE INDEX"),
            Statement::DropIndex(_) => self.require_role(RoleLevel::Admin, "DROP INDEX"),
            Statement::Analyze(_) => self.require_role(RoleLevel::Admin, "ANALYZE"),
            Statement::Vacuum(_) => self.require_role(RoleLevel::Admin, "VACUUM"),
            Statement::Checkpoint => self.require_role(RoleLevel::Admin, "CHECKPOINT"),
            Statement::ShowUsers => self.require_role(RoleLevel::Admin, "SHOW USERS"),
            Statement::CreateUser(cu) => {
                if cu.role >= RoleLevel::Admin {
                    self.require_role(
                        RoleLevel::SuperAdmin,
                        "CREATE USER with ADMIN/SUPERADMIN role",
                    )
                } else {
                    self.require_role(RoleLevel::Admin, "CREATE USER")
                }
            }
            Statement::AlterUser(au) => {
                let is_self_pw_only = au.username.eq_ignore_ascii_case(&self.current_user)
                    && au.role.is_none()
                    && au.locked.is_none();
                if is_self_pw_only {
                    self.current_role()
                } else {
                    let caller = self.require_role(RoleLevel::Admin, "ALTER USER")?;
                    if caller < RoleLevel::SuperAdmin {
                        if au.username.eq_ignore_ascii_case(DEFAULT_ROOT_USER) {
                            return Err(dql_err!(
                                ErrorCode::PermissionDenied,
                                "session::authorize",
                                "only SUPERADMIN can modify user '{}'",
                                DEFAULT_ROOT_USER
                            ));
                        }
                        if let Some(target_role) = au.role
                            && target_role >= RoleLevel::Admin
                        {
                            return Err(dql_err!(
                                ErrorCode::PermissionDenied,
                                "session::authorize",
                                "only SUPERADMIN can assign role {}",
                                target_role.as_str()
                            ));
                        }
                        if let Some(existing) =
                            self.db.inner.read_catalog()?.lookup_user(&au.username)
                            && existing.role >= RoleLevel::Admin
                        {
                            return Err(dql_err!(
                                ErrorCode::PermissionDenied,
                                "session::authorize",
                                "only SUPERADMIN can modify {} user '{}'",
                                existing.role.as_str(),
                                existing.username
                            ));
                        }
                    }
                    Ok(caller)
                }
            }
            Statement::DropUser(du) => {
                let caller = self.require_role(RoleLevel::Admin, "DROP USER")?;
                if caller < RoleLevel::SuperAdmin
                    && let Some(existing) = self.db.inner.read_catalog()?.lookup_user(&du.username)
                    && existing.role >= RoleLevel::Admin
                {
                    return Err(dql_err!(
                        ErrorCode::PermissionDenied,
                        "session::authorize",
                        "only SUPERADMIN can drop {} user '{}'",
                        existing.role.as_str(),
                        existing.username
                    ));
                }
                Ok(caller)
            }
            Statement::GrantRole { role, username } => {
                let caller = self.require_role(RoleLevel::Admin, "GRANT")?;
                if caller < RoleLevel::SuperAdmin {
                    if *role >= RoleLevel::Admin {
                        return Err(dql_err!(
                            ErrorCode::PermissionDenied,
                            "session::authorize",
                            "only SUPERADMIN can grant role {}",
                            role.as_str()
                        ));
                    }
                    if username.eq_ignore_ascii_case(DEFAULT_ROOT_USER) {
                        return Err(dql_err!(
                            ErrorCode::PermissionDenied,
                            "session::authorize",
                            "only SUPERADMIN can modify user '{}'",
                            DEFAULT_ROOT_USER
                        ));
                    }
                    if let Some(existing) = self.db.inner.read_catalog()?.lookup_user(username)
                        && existing.role >= RoleLevel::Admin
                    {
                        return Err(dql_err!(
                            ErrorCode::PermissionDenied,
                            "session::authorize",
                            "only SUPERADMIN can modify {} user '{}'",
                            existing.role.as_str(),
                            existing.username
                        ));
                    }
                }
                Ok(caller)
            }
            Statement::RevokeRole { role, username } => {
                let caller = self.require_role(RoleLevel::Admin, "REVOKE")?;
                if caller < RoleLevel::SuperAdmin {
                    if *role >= RoleLevel::Admin {
                        return Err(dql_err!(
                            ErrorCode::PermissionDenied,
                            "session::authorize",
                            "only SUPERADMIN can revoke role {}",
                            role.as_str()
                        ));
                    }
                    if username.eq_ignore_ascii_case(DEFAULT_ROOT_USER) {
                        return Err(dql_err!(
                            ErrorCode::PermissionDenied,
                            "session::authorize",
                            "only SUPERADMIN can modify user '{}'",
                            DEFAULT_ROOT_USER
                        ));
                    }
                    if let Some(existing) = self.db.inner.read_catalog()?.lookup_user(username)
                        && existing.role >= RoleLevel::Admin
                    {
                        return Err(dql_err!(
                            ErrorCode::PermissionDenied,
                            "session::authorize",
                            "only SUPERADMIN can modify {} user '{}'",
                            existing.role.as_str(),
                            existing.username
                        ));
                    }
                }
                Ok(caller)
            }
        }
    }

    pub fn execute(&mut self, sql: &str) -> DqlResult<Vec<QueryResult>> {
        self.execute_params(sql, &[])
    }

    pub fn execute_one(&mut self, sql: &str) -> DqlResult<QueryResult> {
        let mut results = self.execute(sql)?;
        results.pop().ok_or_else(|| {
            dql_err!(
                ErrorCode::ExecutionError,
                "session::execute_one",
                "SQL input contained no statements"
            )
        })
    }

    pub fn execute_params(
        &mut self,
        sql: &str,
        params: &[ScalarValue],
    ) -> DqlResult<Vec<QueryResult>> {
        // Ultra-fast Plan Cache hit path for parameterless single-statement SELECT queries:
        // skips lexing, parsing, binding, and optimization completely and takes ONLY shared locks!
        let trimmed = sql.trim().trim_end_matches(';').trim();
        let cacheable = params.is_empty() && !trimmed.is_empty() && !trimmed.contains(';');
        if cacheable {
            let ver = self.db.inner.catalog_version.load(Ordering::Acquire);
            let cached_plan = self
                .db
                .inner
                .plan_cache
                .read()
                .ok()
                .and_then(|c| c.get(ver, trimmed));
            if let Some(plan) = cached_plan {
                let role = self.current_role()?;
                let snapshot = self.snapshot_for_read()?;
                let res =
                    self.db
                        .inner
                        .exec_physical_plan(&plan, &snapshot, &self.current_user, role)?;
                if let Some(txn) = &mut self.active_txn {
                    txn.cmd_id += 1;
                }
                return Ok(vec![res]);
            }
        }

        let statements = parse_sql(sql)?;
        if cacheable
            && statements.len() == 1
            && let Statement::Select(select) = &statements[0]
        {
            let role = self.current_role()?;
            let ver = self.db.inner.catalog_version.load(Ordering::Acquire);
            let plan = {
                let catalog = self.db.inner.read_catalog()?;
                let mut planner = QueryPlanner::new(&catalog);
                Arc::new(planner.plan_select(select)?)
            };
            if let Ok(mut cache) = self.db.inner.plan_cache.write() {
                cache.insert(ver, trimmed.to_string(), Arc::clone(&plan));
            }
            let snapshot = self.snapshot_for_read()?;
            let res =
                self.db
                    .inner
                    .exec_physical_plan(&plan, &snapshot, &self.current_user, role)?;
            if let Some(txn) = &mut self.active_txn {
                txn.cmd_id += 1;
            }
            return Ok(vec![res]);
        }

        let mut results = Vec::with_capacity(statements.len());
        for stmt in statements {
            results.push(self.execute_statement(&stmt, params)?);
        }
        Ok(results)
    }

    /// Inspect output columns of a single SQL statement without executing it (for PG Extended Query `Describe`).
    pub fn describe_query(&self, sql: &str) -> DqlResult<Option<Vec<OutputColumn>>> {
        Ok(self.describe_statement(sql, &[])?.output_columns)
    }

    /// Inspect both inferred `$1..$N` parameter types (merged with any client-supplied PG OIDs)
    /// and output column descriptors for PostgreSQL Extended Query Protocol (`Parse` / `Describe` / `Bind`).
    pub fn describe_statement(
        &self,
        sql: &str,
        client_oids: &[u32],
    ) -> DqlResult<StatementDescription> {
        let statements = parse_sql(sql)?;
        let Some(stmt) = statements.first() else {
            return Ok(StatementDescription {
                param_types: Vec::new(),
                output_columns: None,
            });
        };
        let catalog = self.db.inner.read_catalog()?;
        let mut param_types = crate::planner::infer_param_types(stmt, &catalog);
        if client_oids.len() > param_types.len() {
            param_types.resize(client_oids.len(), None);
        }
        for (i, &oid) in client_oids.iter().enumerate() {
            if oid != 0
                && let Some(dt) = DataType::from_pg_oid(oid)
            {
                param_types[i] = Some(dt);
            }
        }
        let dummy_len = param_types.len().max(32);
        let mut dummy_params = Vec::with_capacity(dummy_len);
        for i in 0..dummy_len {
            let val = match param_types.get(i).and_then(|t| t.as_ref()) {
                Some(dt) => dummy_scalar_for_type(dt),
                None => ScalarValue::Null,
            };
            dummy_params.push(val);
        }
        let output_columns = match stmt {
            Statement::Select(select) => {
                let mut planner = QueryPlanner::with_params(&catalog, &dummy_params);
                let plan = planner.plan_select(select)?;
                Some(plan.schema().to_vec())
            }
            Statement::Insert(ins) if !ins.returning.is_empty() => {
                describe_returning(&catalog, &ins.table, &ins.returning, &dummy_params)?
            }
            Statement::Update(upd) if !upd.returning.is_empty() => {
                describe_returning(&catalog, &upd.table, &upd.returning, &dummy_params)?
            }
            Statement::Delete(del) if !del.returning.is_empty() => {
                describe_returning(&catalog, &del.table, &del.returning, &dummy_params)?
            }
            Statement::Explain(_) => Some(vec![OutputColumn {
                table_alias: None,
                name: "QUERY PLAN".to_string(),
                data_type: DataType::Text,
                nullable: false,
            }]),
            Statement::ShowParam(p) => Some(vec![OutputColumn {
                table_alias: None,
                name: p.clone(),
                data_type: DataType::Text,
                nullable: false,
            }]),
            Statement::ShowUsers => Some(vec![
                OutputColumn {
                    table_alias: None,
                    name: "username".to_string(),
                    data_type: DataType::Text,
                    nullable: false,
                },
                OutputColumn {
                    table_alias: None,
                    name: "role".to_string(),
                    data_type: DataType::Text,
                    nullable: false,
                },
                OutputColumn {
                    table_alias: None,
                    name: "has_password".to_string(),
                    data_type: DataType::Bool,
                    nullable: false,
                },
                OutputColumn {
                    table_alias: None,
                    name: "is_locked".to_string(),
                    data_type: DataType::Bool,
                    nullable: false,
                },
            ]),
            _ => None,
        };
        Ok(StatementDescription {
            param_types,
            output_columns,
        })
    }

    fn execute_statement(
        &mut self,
        stmt: &Statement,
        params: &[ScalarValue],
    ) -> DqlResult<QueryResult> {
        let caller_role = self.authorize_statement(stmt)?;
        match stmt {
            Statement::Begin(b) => {
                if self.active_txn.is_some() {
                    return Err(dql_err!(
                        ErrorCode::TransactionError,
                        "session::begin",
                        "a transaction is already active"
                    ));
                }
                let iso = b.isolation.unwrap_or(self.default_isolation);
                let mut txn = self.db.inner.write_tx_mgr()?.begin(iso);
                if let Some(wal) = &self.db.inner.wal {
                    let lsn = wal.append(WalRecord {
                        lsn: 0,
                        prev_lsn: 0,
                        txn_id: txn.txn_id,
                        record_type: WalRecordType::Begin,
                        table_id: 0,
                        page_id: 0,
                        slot_id: 0,
                        redo_data: Vec::new(),
                        undo_data: Vec::new(),
                        checksum: 0,
                    })?;
                    txn.last_lsn = lsn;
                }
                self.active_txn = Some(txn);
                Ok(QueryResult::Affected {
                    command_tag: "BEGIN".to_string(),
                    rows_affected: 0,
                })
            }

            Statement::Commit(_) => {
                let mut txn = self.active_txn.take().ok_or_else(|| {
                    dql_err!(
                        ErrorCode::TransactionError,
                        "session::commit",
                        "no active transaction to commit"
                    )
                })?;
                self.db.inner.commit_txn(&mut txn)?;
                Ok(QueryResult::Affected {
                    command_tag: "COMMIT".to_string(),
                    rows_affected: 0,
                })
            }

            Statement::Rollback(rb) => {
                if let Some(sp_name) = &rb.to_savepoint {
                    let txn = self.active_txn.as_mut().ok_or_else(|| {
                        dql_err!(
                            ErrorCode::TransactionError,
                            "session::rollback_to",
                            "no active transaction"
                        )
                    })?;
                    let _gate = self.db.inner.lock_write_gate()?;
                    self.db.inner.rollback_to_savepoint(txn, sp_name)?;
                    return Ok(QueryResult::Affected {
                        command_tag: "ROLLBACK".to_string(),
                        rows_affected: 0,
                    });
                }
                let mut txn = self.active_txn.take().ok_or_else(|| {
                    dql_err!(
                        ErrorCode::TransactionError,
                        "session::rollback",
                        "no active transaction to rollback"
                    )
                })?;
                let _gate = self.db.inner.lock_write_gate()?;
                self.db.inner.abort_txn(&mut txn)?;
                Ok(QueryResult::Affected {
                    command_tag: "ROLLBACK".to_string(),
                    rows_affected: 0,
                })
            }

            Statement::Savepoint(sp) => {
                let txn = self.active_txn.as_mut().ok_or_else(|| {
                    dql_err!(
                        ErrorCode::TransactionError,
                        "session::savepoint",
                        "SAVEPOINT requires an active transaction"
                    )
                })?;
                txn.savepoints.push(crate::mvcc::Savepoint {
                    name: sp.name.to_ascii_lowercase(),
                    cmd_id: txn.cmd_id,
                    undo_len: txn.undo_log.len(),
                });
                Ok(QueryResult::Affected {
                    command_tag: "SAVEPOINT".to_string(),
                    rows_affected: 0,
                })
            }

            Statement::ReleaseSavepoint(rel) => {
                let txn = self.active_txn.as_mut().ok_or_else(|| {
                    dql_err!(
                        ErrorCode::TransactionError,
                        "session::release",
                        "RELEASE SAVEPOINT requires an active transaction"
                    )
                })?;
                let lower = rel.name.to_ascii_lowercase();
                let pos = txn
                    .savepoints
                    .iter()
                    .rposition(|s| s.name == lower)
                    .ok_or_else(|| {
                        dql_err!(
                            ErrorCode::NotFound,
                            "session::release",
                            "savepoint '{}' does not exist",
                            rel.name
                        )
                    })?;
                txn.savepoints.truncate(pos);
                Ok(QueryResult::Affected {
                    command_tag: "RELEASE".to_string(),
                    rows_affected: 0,
                })
            }

            Statement::Select(select) => {
                let snapshot = self.snapshot_for_read()?;
                let res = self.db.inner.exec_select(
                    select,
                    params,
                    &snapshot,
                    &self.current_user,
                    caller_role,
                )?;
                if let Some(txn) = &mut self.active_txn {
                    txn.cmd_id += 1;
                }
                Ok(res)
            }

            Statement::Explain(ex) => {
                let snapshot = self.snapshot_for_read()?;
                self.db
                    .inner
                    .exec_explain(ex, params, &snapshot, &self.current_user, caller_role)
            }

            Statement::CreateTable(ct) => {
                let _gate = self.db.inner.lock_write_gate()?;
                self.db.inner.exec_create_table(ct)
            }

            Statement::DropTable(dt) => {
                let _gate = self.db.inner.lock_write_gate()?;
                self.db.inner.exec_drop_table(dt)
            }

            Statement::AlterTable(at) => {
                let _gate = self.db.inner.lock_write_gate()?;
                self.db.inner.exec_alter_table(at)
            }

            Statement::TruncateTable(tt) => {
                let _gate = self.db.inner.lock_write_gate()?;
                self.db.inner.exec_truncate_table(tt)
            }

            Statement::CreateIndex(ci) => {
                let _gate = self.db.inner.lock_write_gate()?;
                let snap = self.snapshot_for_read()?;
                self.db.inner.exec_create_index(ci, &snap)
            }

            Statement::DropIndex(di) => {
                let _gate = self.db.inner.lock_write_gate()?;
                self.db.inner.exec_drop_index(di)
            }

            Statement::Insert(ins) => self.with_write_txn(|inner, txn, user| {
                inner.exec_insert(ins, params, txn, user, caller_role)
            }),

            Statement::Update(upd) => self.with_write_txn(|inner, txn, user| {
                inner.exec_update(upd, params, txn, user, caller_role)
            }),

            Statement::Delete(del) => self.with_write_txn(|inner, txn, user| {
                inner.exec_delete(del, params, txn, user, caller_role)
            }),

            Statement::Analyze(an) => {
                let _gate = self.db.inner.lock_write_gate()?;
                let snap = self.snapshot_for_read()?;
                self.db.inner.exec_analyze(an, &snap)
            }

            Statement::Vacuum(vac) => {
                let _gate = self.db.inner.lock_write_gate()?;
                self.db.inner.exec_vacuum(vac)
            }

            Statement::Checkpoint => {
                let _gate = self.db.inner.lock_write_gate()?;
                self.db.inner.do_checkpoint()?;
                Ok(QueryResult::Affected {
                    command_tag: "CHECKPOINT".to_string(),
                    rows_affected: 0,
                })
            }

            Statement::SetSession { name, value } => {
                if name == "default_transaction_isolation" || name == "transaction" {
                    let lower = value.to_ascii_lowercase();
                    if lower.contains("repeatable") {
                        self.default_isolation = IsolationLevel::RepeatableRead;
                    } else if lower.contains("committed") {
                        self.default_isolation = IsolationLevel::ReadCommitted;
                    }
                }
                Ok(QueryResult::Affected {
                    command_tag: "SET".to_string(),
                    rows_affected: 0,
                })
            }

            Statement::ShowParam(param) => {
                let val = match param.as_str() {
                    "transaction isolation level" | "default_transaction_isolation" => {
                        match self.default_isolation {
                            IsolationLevel::ReadCommitted => "read committed".to_string(),
                            IsolationLevel::RepeatableRead => "repeatable read".to_string(),
                        }
                    }
                    "server_version" => {
                        concat!("16.0 (DappsQL ", env!("CARGO_PKG_VERSION"), ")").to_string()
                    }
                    "server_encoding" | "client_encoding" => "UTF8".to_string(),
                    "standard_conforming_strings" => "on".to_string(),
                    "timezone" | "time zone" => "UTC".to_string(),
                    "datestyle" => "ISO, MDY".to_string(),
                    "work_mem" => format!("{}kB", self.db.inner.config.work_mem / 1024),
                    "max_parallel_workers" => self.db.inner.config.effective_workers().to_string(),
                    "session_authorization" | "current_user" => self.current_user.clone(),
                    "is_superuser" => {
                        if caller_role == RoleLevel::SuperAdmin {
                            "on".to_string()
                        } else {
                            "off".to_string()
                        }
                    }
                    _ => String::new(),
                };
                Ok(QueryResult::Rows {
                    columns: vec![OutputColumn {
                        table_alias: None,
                        name: param.clone(),
                        data_type: DataType::Text,
                        nullable: false,
                    }],
                    rows: vec![vec![ScalarValue::Text(val)]],
                })
            }

            Statement::DiscardAll => Ok(QueryResult::Affected {
                command_tag: "DISCARD ALL".to_string(),
                rows_affected: 0,
            }),

            Statement::ShowTables => {
                let catalog = self.db.inner.read_catalog()?;
                let columns = vec![
                    OutputColumn {
                        table_alias: None,
                        name: "schema".to_string(),
                        data_type: DataType::Text,
                        nullable: false,
                    },
                    OutputColumn {
                        table_alias: None,
                        name: "table_name".to_string(),
                        data_type: DataType::Text,
                        nullable: false,
                    },
                    OutputColumn {
                        table_alias: None,
                        name: "estimated_rows".to_string(),
                        data_type: DataType::Int64,
                        nullable: false,
                    },
                ];
                let rows: Vec<Row> = catalog
                    .user_tables()
                    .map(|t| {
                        vec![
                            ScalarValue::Text(t.schema_name.clone()),
                            ScalarValue::Text(t.name.clone()),
                            ScalarValue::Int64(t.row_count_estimate as i64),
                        ]
                    })
                    .collect();
                Ok(QueryResult::Rows { columns, rows })
            }

            Statement::ShowUsers => {
                let catalog = self.db.inner.read_catalog()?;
                let columns = vec![
                    OutputColumn {
                        table_alias: None,
                        name: "username".to_string(),
                        data_type: DataType::Text,
                        nullable: false,
                    },
                    OutputColumn {
                        table_alias: None,
                        name: "role".to_string(),
                        data_type: DataType::Text,
                        nullable: false,
                    },
                    OutputColumn {
                        table_alias: None,
                        name: "has_password".to_string(),
                        data_type: DataType::Bool,
                        nullable: false,
                    },
                    OutputColumn {
                        table_alias: None,
                        name: "is_locked".to_string(),
                        data_type: DataType::Bool,
                        nullable: false,
                    },
                ];
                let rows: Vec<Row> = catalog
                    .all_users()
                    .map(|u| {
                        vec![
                            ScalarValue::Text(u.username.clone()),
                            ScalarValue::Text(u.role.as_str().to_string()),
                            ScalarValue::Bool(u.password.has_password()),
                            ScalarValue::Bool(u.is_locked),
                        ]
                    })
                    .collect();
                Ok(QueryResult::Rows { columns, rows })
            }

            Statement::CreateUser(cu) => self.db.inner.exec_create_user(cu),

            Statement::AlterUser(au) => {
                self.db
                    .inner
                    .exec_alter_user(au, &self.current_user, caller_role)
            }

            Statement::DropUser(du) => self.db.inner.exec_drop_user(du, caller_role),

            Statement::GrantRole { role, username } => {
                self.db.inner.exec_grant_role(*role, username, caller_role)
            }

            Statement::RevokeRole { role, username } => {
                self.db.inner.exec_revoke_role(*role, username, caller_role)
            }

            Statement::DescribeTable(name) => {
                let catalog = self.db.inner.read_catalog()?;
                let (schema_name, table_name) = name.schema_and_name();
                let table = catalog
                    .lookup_table(&schema_name, &table_name)
                    .ok_or_else(|| {
                        dql_err!(
                            ErrorCode::NotFound,
                            "session::describe",
                            "table {}.{} not found",
                            schema_name,
                            table_name
                        )
                    })?;
                let columns = vec![
                    OutputColumn {
                        table_alias: None,
                        name: "column".to_string(),
                        data_type: DataType::Text,
                        nullable: false,
                    },
                    OutputColumn {
                        table_alias: None,
                        name: "type".to_string(),
                        data_type: DataType::Text,
                        nullable: false,
                    },
                    OutputColumn {
                        table_alias: None,
                        name: "nullable".to_string(),
                        data_type: DataType::Bool,
                        nullable: false,
                    },
                    OutputColumn {
                        table_alias: None,
                        name: "primary_key".to_string(),
                        data_type: DataType::Bool,
                        nullable: false,
                    },
                    OutputColumn {
                        table_alias: None,
                        name: "unique".to_string(),
                        data_type: DataType::Bool,
                        nullable: false,
                    },
                ];
                let rows = table
                    .columns
                    .iter()
                    .map(|c| {
                        vec![
                            ScalarValue::Text(c.name.clone()),
                            ScalarValue::Text(c.data_type.type_name()),
                            ScalarValue::Bool(c.nullable),
                            ScalarValue::Bool(c.is_primary_key),
                            ScalarValue::Bool(c.is_unique),
                        ]
                    })
                    .collect();
                Ok(QueryResult::Rows { columns, rows })
            }
        }
    }

    fn snapshot_for_read(&self) -> DqlResult<Snapshot> {
        let tx_mgr = self.db.inner.read_tx_mgr()?;
        if let Some(txn) = &self.active_txn {
            match txn.isolation {
                IsolationLevel::RepeatableRead => {
                    let mut snap = txn.snapshot.clone();
                    snap.current_cmd = txn.cmd_id;
                    Ok(snap)
                }
                IsolationLevel::ReadCommitted => Ok(tx_mgr.take_snapshot(txn.txn_id, txn.cmd_id)),
            }
        } else {
            Ok(tx_mgr.take_snapshot(0, 1))
        }
    }

    fn with_write_txn<F>(&mut self, op: F) -> DqlResult<QueryResult>
    where
        F: FnOnce(&EngineInner, &mut ActiveTransaction, &str) -> DqlResult<QueryResult>,
    {
        let _gate = self.db.inner.lock_write_gate()?;
        let current_user = self.current_user.as_str();
        if let Some(txn) = &mut self.active_txn {
            let undo_checkpoint = txn.undo_log.len();
            if txn.isolation == IsolationLevel::ReadCommitted {
                txn.snapshot = self
                    .db
                    .inner
                    .read_tx_mgr()?
                    .take_snapshot(txn.txn_id, txn.cmd_id);
            } else {
                txn.snapshot.current_cmd = txn.cmd_id;
            }
            match op(&self.db.inner, txn, current_user) {
                Ok(res) => {
                    txn.cmd_id += 1;
                    Ok(res)
                }
                Err(err) => {
                    let _ = self.db.inner.undo_to_len(txn, undo_checkpoint);
                    Err(err)
                }
            }
        } else {
            let mut txn = self.db.inner.write_tx_mgr()?.begin(self.default_isolation);
            if let Some(wal) = &self.db.inner.wal {
                let lsn = wal.append(WalRecord {
                    lsn: 0,
                    prev_lsn: 0,
                    txn_id: txn.txn_id,
                    record_type: WalRecordType::Begin,
                    table_id: 0,
                    page_id: 0,
                    slot_id: 0,
                    redo_data: Vec::new(),
                    undo_data: Vec::new(),
                    checksum: 0,
                })?;
                txn.last_lsn = lsn;
            }
            match op(&self.db.inner, &mut txn, current_user) {
                Ok(res) => {
                    self.db.inner.commit_txn(&mut txn)?;
                    Ok(res)
                }
                Err(err) => {
                    let _ = self.db.inner.abort_txn(&mut txn);
                    Err(err)
                }
            }
        }
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        if let Some(mut txn) = self.active_txn.take()
            && let Ok(_gate) = self.db.inner.write_gate.lock()
        {
            let _ = self.db.inner.abort_txn(&mut txn);
        }
    }
}

impl EngineInner {
    fn lock_write_gate(&self) -> DqlResult<std::sync::MutexGuard<'_, ()>> {
        self.write_gate
            .lock()
            .map_err(|_| dql_err!(ErrorCode::Internal, "engine::write_gate", "lock poisoned"))
    }

    fn read_catalog(&self) -> DqlResult<std::sync::RwLockReadGuard<'_, Catalog>> {
        self.catalog
            .read()
            .map_err(|_| dql_err!(ErrorCode::Internal, "engine::catalog", "lock poisoned"))
    }

    fn write_catalog(&self) -> DqlResult<std::sync::RwLockWriteGuard<'_, Catalog>> {
        self.catalog
            .write()
            .map_err(|_| dql_err!(ErrorCode::Internal, "engine::catalog", "lock poisoned"))
    }

    fn read_tx_mgr(&self) -> DqlResult<std::sync::RwLockReadGuard<'_, TransactionManager>> {
        self.tx_mgr
            .read()
            .map_err(|_| dql_err!(ErrorCode::Internal, "engine::tx_mgr", "lock poisoned"))
    }

    fn write_tx_mgr(&self) -> DqlResult<std::sync::RwLockWriteGuard<'_, TransactionManager>> {
        self.tx_mgr
            .write()
            .map_err(|_| dql_err!(ErrorCode::Internal, "engine::tx_mgr", "lock poisoned"))
    }

    fn get_index(&self, name: &str) -> Option<Arc<ConcurrentBPlusTree<CompositeKey, TupleId>>> {
        self.indexes.read().ok().and_then(|m| m.get(name).cloned())
    }

    fn bump_catalog_version(&self) {
        self.catalog_version.fetch_add(1, Ordering::Release);
    }

    fn index_file_path(&self, index_name: &str) -> Option<PathBuf> {
        self.data_dir
            .as_ref()
            .map(|dir| dir.join("indexes").join(format!("{}.idx", index_name)))
    }

    fn persist_catalog(&self) -> DqlResult<()> {
        if let Some(dir) = &self.data_dir {
            self.read_catalog()?.save_to_file(dir.join("catalog.bin"))?;
        }
        Ok(())
    }

    fn do_checkpoint(&self) -> DqlResult<()> {
        if let Some(wal) = &self.wal {
            wal.flush()?;
        }
        self.buffer_pool.flush_all()?;
        let checkpoint_lsn = if let Some(wal) = &self.wal {
            let att = std::collections::BTreeMap::new();
            let dpt = self.buffer_pool.dirty_page_table();
            wal.write_checkpoint(&att, &dpt)?
        } else {
            0
        };
        // Persist all B+Tree indexes atomically with the checkpoint WAL LSN watermark!
        if self.data_dir.is_some() {
            let idx_snapshot: Vec<(String, Arc<ConcurrentBPlusTree<CompositeKey, TupleId>>)> = {
                let guard = self.indexes.read().map_err(|_| {
                    dql_err!(
                        ErrorCode::Internal,
                        "engine::checkpoint",
                        "index lock poisoned"
                    )
                })?;
                guard
                    .iter()
                    .map(|(k, v)| (k.clone(), Arc::clone(v)))
                    .collect()
            };
            for (name, tree) in idx_snapshot {
                if let Some(path) = self.index_file_path(&name) {
                    tree.read_with(|inner| {
                        save_btree_index(&path, checkpoint_lsn, self.config.btree_order, inner)
                    })??;
                }
            }
        }
        self.persist_catalog()?;
        Ok(())
    }

    fn rebuild_runtime_structures(
        &self,
        clean_recovery: bool,
        min_valid_lsn: u64,
    ) -> DqlResult<()> {
        let snap = self.read_tx_mgr()?.take_snapshot(0, 1);
        let (tables, all_indexes): (Vec<TableSchema>, Vec<crate::catalog::IndexSchema>) = {
            let cat = self.read_catalog()?;
            (
                cat.user_tables().cloned().collect(),
                cat.all_indexes().cloned().collect(),
            )
        };

        // 1. Rebuild FreeSpaceMaps, live row counts, and SERIAL sequence high-water marks.
        for table in &tables {
            let mut fsm = FreeSpaceMap::default();
            let mut live_rows = 0u64;
            let serial_cols: Vec<(usize, u32)> = table
                .columns
                .iter()
                .enumerate()
                .filter(|(_, c)| c.is_serial)
                .map(|(ord, c)| (ord, c.column_id))
                .collect();
            let serial_ords: Vec<usize> = serial_cols.iter().map(|(o, _)| *o).collect();
            let rec_schema = if !serial_cols.is_empty() {
                Some(RecordSchema::new(table.columns.clone()))
            } else {
                None
            };
            let mut serial_max: Vec<Option<i64>> = vec![None; serial_cols.len()];
            let tx_mgr = self.read_tx_mgr()?;
            for &pid in &table.pages {
                if let Some((free, count, page_max)) = self.buffer_pool.with_page(pid, |page| {
                    let free = page.free_space()?;
                    let mut c = 0u64;
                    let mut local_max: Vec<Option<i64>> = vec![None; serial_cols.len()];
                    for slot in 0..page.slot_count() {
                        if let Some(raw) = page.read_record_slice(slot)? {
                            let hdr = RecordSchema::decode_header(raw)?;
                            if tx_mgr.is_visible(hdr, &snap) {
                                c += 1;
                                if let Some(rs) = &rec_schema
                                    && let Ok(vals) = rs.decode_projected(raw, &serial_ords)
                                {
                                    for (slot_i, val) in vals.iter().enumerate() {
                                        if let Some(v) = val.as_i64() {
                                            local_max[slot_i] = Some(
                                                local_max[slot_i].map_or(v, |prev| prev.max(v)),
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                    Ok((free, c, local_max))
                })? {
                    fsm.update(pid, free);
                    live_rows += count;
                    for (slot_i, m) in page_max.into_iter().enumerate() {
                        if let Some(v) = m {
                            serial_max[slot_i] =
                                Some(serial_max[slot_i].map_or(v, |prev| prev.max(v)));
                        }
                    }
                }
            }
            drop(tx_mgr);
            self.fsm
                .lock()
                .map_err(|_| dql_err!(ErrorCode::Internal, "engine::fsm", "lock poisoned"))?
                .insert(table.table_id, fsm);
            let mut cat = self.write_catalog()?;
            if let Some(t) = cat.lookup_table_mut(table.table_id) {
                t.row_count_estimate = live_rows;
                t.stats.live_rows = live_rows;
                t.stats.page_count = t.pages.len() as u64;
            }
            for ((_, col_id), max_opt) in serial_cols.into_iter().zip(serial_max) {
                if let Some(max_val) = max_opt {
                    cat.advance_sequence_to_at_least(table.table_id, col_id, max_val);
                }
            }
        }

        // 2. Fast-load persisted B+Tree indexes on clean checkpointed restart; fallback to heap bulk_load!
        for idx_schema in all_indexes {
            if clean_recovery
                && let Some(path) = self.index_file_path(&idx_schema.name)
                && let Ok(Some((_, tree))) =
                    load_btree_index(&path, min_valid_lsn, self.config.btree_order)
            {
                self.indexes
                    .write()
                    .map_err(|_| dql_err!(ErrorCode::Internal, "engine::indexes", "lock poisoned"))?
                    .insert(
                        idx_schema.name.clone(),
                        Arc::new(ConcurrentBPlusTree::from_tree(tree)),
                    );
                continue;
            }
            let Some(table) = self
                .read_catalog()?
                .lookup_table_by_id(idx_schema.table_id)
                .cloned()
            else {
                continue;
            };
            self.build_btree_index(&table, &idx_schema, &snap)?;
        }
        Ok(())
    }

    fn build_btree_index(
        &self,
        table: &TableSchema,
        idx_schema: &crate::catalog::IndexSchema,
        snap: &Snapshot,
    ) -> DqlResult<()> {
        let col_ordinals: Vec<usize> = idx_schema
            .column_ids
            .iter()
            .filter_map(|&cid| table.column_by_id(cid).map(|(ord, _)| ord))
            .collect();
        let rec_schema = RecordSchema::new(table.columns.clone());
        let mut pairs: Vec<(CompositeKey, TupleId)> = Vec::new();
        let tx_mgr = self.read_tx_mgr()?;

        for &pid in &table.pages {
            if let Some(entries) = self.buffer_pool.with_page(pid, |page| {
                let mut local = Vec::new();
                for slot in 0..page.slot_count() {
                    if let Some(raw) = page.read_record_slice(slot)? {
                        let hdr = RecordSchema::decode_header(raw)?;
                        if tx_mgr.is_visible(hdr, snap) {
                            let vals = rec_schema.decode_projected(raw, &col_ordinals)?;
                            let key = CompositeKey(vals.iter().map(ScalarValue::to_key).collect());
                            local.push((
                                key,
                                TupleId {
                                    page_id: pid,
                                    slot_id: slot,
                                },
                            ));
                        }
                    }
                }
                Ok(local)
            })? {
                pairs.extend(entries);
            }
        }
        drop(tx_mgr);

        pairs.sort_by(|a, b| a.0.cmp(&b.0));

        if idx_schema.is_unique {
            for win in pairs.windows(2) {
                if !win[0].0.has_null() && win[0].0 == win[1].0 {
                    return Err(dql_err!(
                        ErrorCode::UniqueViolation,
                        "index::build",
                        "duplicate key violation while building unique index '{}'",
                        idx_schema.name
                    ));
                }
            }
        }

        let mut tree = BPlusTree::new(self.config.btree_order)?;
        tree.bulk_load(&pairs);
        self.indexes
            .write()
            .map_err(|_| dql_err!(ErrorCode::Internal, "engine::indexes", "lock poisoned"))?
            .insert(
                idx_schema.name.clone(),
                Arc::new(ConcurrentBPlusTree::from_tree(tree)),
            );
        Ok(())
    }

    fn commit_txn(&self, txn: &mut ActiveTransaction) -> DqlResult<()> {
        if let Some(wal) = &self.wal {
            let lsn = wal.append_and_flush(WalRecord {
                lsn: 0,
                prev_lsn: txn.last_lsn,
                txn_id: txn.txn_id,
                record_type: WalRecordType::Commit,
                table_id: 0,
                page_id: 0,
                slot_id: 0,
                redo_data: Vec::new(),
                undo_data: Vec::new(),
                checksum: 0,
            })?;
            txn.last_lsn = lsn;
        }
        self.write_tx_mgr()?.commit(txn);
        Ok(())
    }

    fn abort_txn(&self, txn: &mut ActiveTransaction) -> DqlResult<()> {
        self.undo_to_len(txn, 0)?;
        if let Some(wal) = &self.wal {
            let lsn = wal.append_and_flush(WalRecord {
                lsn: 0,
                prev_lsn: txn.last_lsn,
                txn_id: txn.txn_id,
                record_type: WalRecordType::Rollback,
                table_id: 0,
                page_id: 0,
                slot_id: 0,
                redo_data: Vec::new(),
                undo_data: Vec::new(),
                checksum: 0,
            })?;
            txn.last_lsn = lsn;
        }
        self.write_tx_mgr()?.abort(txn);
        Ok(())
    }

    fn rollback_to_savepoint(&self, txn: &mut ActiveTransaction, name: &str) -> DqlResult<()> {
        let lower = name.to_ascii_lowercase();
        let pos = txn
            .savepoints
            .iter()
            .rposition(|s| s.name == lower)
            .ok_or_else(|| {
                dql_err!(
                    ErrorCode::NotFound,
                    "txn::rollback_to_savepoint",
                    "savepoint '{}' does not exist",
                    name
                )
            })?;
        let target_undo_len = txn.savepoints[pos].undo_len;
        txn.savepoints.truncate(pos + 1);
        self.undo_to_len(txn, target_undo_len)?;
        txn.cmd_id += 1;
        Ok(())
    }

    fn undo_to_len(&self, txn: &mut ActiveTransaction, target_len: usize) -> DqlResult<()> {
        while txn.undo_log.len() > target_len {
            let action = txn.undo_log.pop().unwrap();
            match action {
                TxnUndoAction::UndoInsert { table_id, tuple_id } => {
                    let table_opt = self.read_catalog()?.lookup_table_by_id(table_id).cloned();
                    let raw_opt = self
                        .buffer_pool
                        .with_page(tuple_id.page_id, |p| {
                            Ok(p.read_record_slice(tuple_id.slot_id)?.map(|s| s.to_vec()))
                        })?
                        .flatten();

                    if let (Some(table), Some(raw)) = (table_opt, raw_opt) {
                        let rec_schema = RecordSchema::new(table.columns.clone());
                        if let Ok(ver) = rec_schema.decode(&raw) {
                            self.remove_from_table_indexes(&table, &ver.values, tuple_id)?;
                        }
                    }

                    let clr_lsn = if let Some(wal) = &self.wal {
                        let lsn = wal.append(WalRecord {
                            lsn: 0,
                            prev_lsn: txn.last_lsn,
                            txn_id: txn.txn_id,
                            record_type: WalRecordType::Clr,
                            table_id,
                            page_id: tuple_id.page_id,
                            slot_id: tuple_id.slot_id,
                            redo_data: Vec::new(),
                            undo_data: Vec::new(),
                            checksum: 0,
                        })?;
                        txn.last_lsn = lsn;
                        lsn
                    } else {
                        0
                    };

                    let _ = self.buffer_pool.with_page_mut(tuple_id.page_id, |p| {
                        if p.get_slot(tuple_id.slot_id)?.is_some() {
                            p.delete_record(tuple_id.slot_id)?;
                        }
                        if clr_lsn > 0 {
                            p.set_lsn(clr_lsn)?;
                        }
                        Ok(())
                    });
                    self.write_catalog()?.adjust_row_count(table_id, -1);
                }
                TxnUndoAction::UndoDelete {
                    table_id,
                    tuple_id,
                    prev_xmax,
                    prev_cmax,
                } => {
                    let restored_bytes = self.buffer_pool.with_page_mut(tuple_id.page_id, |p| {
                        if let Some(slice) = p.read_record_slice_mut(tuple_id.slot_id)? {
                            RecordSchema::patch_xmax(slice, prev_xmax, prev_cmax)?;
                            Ok(Some(slice.to_vec()))
                        } else {
                            Ok(None)
                        }
                    })?;

                    if let (Some(wal), Some(bytes)) = (&self.wal, restored_bytes) {
                        let lsn = wal.append(WalRecord {
                            lsn: 0,
                            prev_lsn: txn.last_lsn,
                            txn_id: txn.txn_id,
                            record_type: WalRecordType::Clr,
                            table_id,
                            page_id: tuple_id.page_id,
                            slot_id: tuple_id.slot_id,
                            redo_data: bytes,
                            undo_data: Vec::new(),
                            checksum: 0,
                        })?;
                        txn.last_lsn = lsn;
                        let _ = self
                            .buffer_pool
                            .with_page_mut(tuple_id.page_id, |p| p.set_lsn(lsn));
                    }
                    self.write_catalog()?.adjust_row_count(table_id, 1);
                }
            }
        }
        Ok(())
    }

    // -------------------------------------------------------------------------
    // User & Role Management DDL (SCRAM-SHA-256 + RBAC)
    // -------------------------------------------------------------------------

    fn exec_create_user(&self, stmt: &CreateUserStmt) -> DqlResult<QueryResult> {
        let username = stmt.username.trim().to_ascii_lowercase();
        if username.is_empty()
            || username.len() > 64
            || !username
                .bytes()
                .all(|b| (0x21..=0x7E).contains(&b) && b != b',' && b != b'=')
        {
            return Err(dql_err!(
                ErrorCode::ParseError,
                "engine::create_user",
                "invalid username '{}' (must be 1..64 printable ASCII characters without spaces, ',' or '=')",
                stmt.username
            ));
        }
        // Compute PBKDF2-HMAC-SHA-256 verifier BEFORE acquiring write_gate so concurrent writers
        // and readers are never stalled during key stretching.
        let password = match &stmt.password {
            Some(pw) => PasswordAuth::from_password(pw)?,
            None => PasswordAuth::Empty,
        };
        let created_at = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_micros() as u64)
            .unwrap_or(0);
        let user = UserSchema {
            username,
            role: stmt.role,
            password,
            is_locked: false,
            created_at,
        };
        let _gate = self.lock_write_gate()?;
        let created = self
            .write_catalog()?
            .create_user(user, stmt.if_not_exists)?;
        if created {
            self.bump_catalog_version();
            self.persist_catalog()?;
        }
        Ok(QueryResult::Affected {
            command_tag: "CREATE USER".to_string(),
            rows_affected: u64::from(created),
        })
    }

    fn exec_alter_user(
        &self,
        stmt: &AlterUserStmt,
        caller_user: &str,
        caller_role: RoleLevel,
    ) -> DqlResult<QueryResult> {
        let password = stmt
            .password
            .as_deref()
            .map(PasswordAuth::from_password)
            .transpose()?;
        let _gate = self.lock_write_gate()?;
        let is_self_pw_only = stmt.username.eq_ignore_ascii_case(caller_user)
            && stmt.role.is_none()
            && stmt.locked.is_none();
        if !is_self_pw_only && caller_role < RoleLevel::SuperAdmin {
            let cat = self.read_catalog()?;
            if let Some(existing) = cat.lookup_user(&stmt.username)
                && existing.role >= RoleLevel::Admin
            {
                return Err(dql_err!(
                    ErrorCode::PermissionDenied,
                    "engine::alter_user",
                    "only SUPERADMIN can modify {} user '{}'",
                    existing.role.as_str(),
                    existing.username
                ));
            }
        }
        self.write_catalog()?
            .alter_user(&stmt.username, password, stmt.role, stmt.locked)?;
        self.bump_catalog_version();
        self.persist_catalog()?;
        Ok(QueryResult::Affected {
            command_tag: "ALTER USER".to_string(),
            rows_affected: 1,
        })
    }

    fn exec_drop_user(
        &self,
        stmt: &DropUserStmt,
        caller_role: RoleLevel,
    ) -> DqlResult<QueryResult> {
        let _gate = self.lock_write_gate()?;
        if caller_role < RoleLevel::SuperAdmin {
            let cat = self.read_catalog()?;
            if let Some(existing) = cat.lookup_user(&stmt.username)
                && existing.role >= RoleLevel::Admin
            {
                return Err(dql_err!(
                    ErrorCode::PermissionDenied,
                    "engine::drop_user",
                    "only SUPERADMIN can drop {} user '{}'",
                    existing.role.as_str(),
                    existing.username
                ));
            }
        }
        let dropped = self
            .write_catalog()?
            .drop_user(&stmt.username, stmt.if_exists)?;
        if dropped {
            self.bump_catalog_version();
            self.persist_catalog()?;
        }
        Ok(QueryResult::Affected {
            command_tag: "DROP USER".to_string(),
            rows_affected: u64::from(dropped),
        })
    }

    fn exec_grant_role(
        &self,
        role: RoleLevel,
        username: &str,
        caller_role: RoleLevel,
    ) -> DqlResult<QueryResult> {
        let _gate = self.lock_write_gate()?;
        let next_role = {
            let cat = self.read_catalog()?;
            let existing = cat.lookup_user(username).ok_or_else(|| {
                dql_err!(
                    ErrorCode::NotFound,
                    "engine::grant",
                    "user '{}' does not exist",
                    username
                )
            })?;
            if caller_role < RoleLevel::SuperAdmin
                && (role >= RoleLevel::Admin
                    || existing.role >= RoleLevel::Admin
                    || existing.username == DEFAULT_ROOT_USER)
            {
                return Err(dql_err!(
                    ErrorCode::PermissionDenied,
                    "engine::grant",
                    "only SUPERADMIN can grant {} or modify {} user '{}'",
                    role.as_str(),
                    existing.role.as_str(),
                    existing.username
                ));
            }
            existing.role.max(role)
        };
        self.write_catalog()?
            .alter_user(username, None, Some(next_role), None)?;
        self.bump_catalog_version();
        self.persist_catalog()?;
        Ok(QueryResult::Affected {
            command_tag: "GRANT".to_string(),
            rows_affected: 1,
        })
    }

    fn exec_revoke_role(
        &self,
        role: RoleLevel,
        username: &str,
        caller_role: RoleLevel,
    ) -> DqlResult<QueryResult> {
        let _gate = self.lock_write_gate()?;
        let next_role = {
            let cat = self.read_catalog()?;
            let existing = cat.lookup_user(username).ok_or_else(|| {
                dql_err!(
                    ErrorCode::NotFound,
                    "engine::revoke",
                    "user '{}' does not exist",
                    username
                )
            })?;
            if caller_role < RoleLevel::SuperAdmin
                && (role >= RoleLevel::Admin
                    || existing.role >= RoleLevel::Admin
                    || existing.username == DEFAULT_ROOT_USER)
            {
                return Err(dql_err!(
                    ErrorCode::PermissionDenied,
                    "engine::revoke",
                    "only SUPERADMIN can revoke {} or modify {} user '{}'",
                    role.as_str(),
                    existing.role.as_str(),
                    existing.username
                ));
            }
            if existing.role >= role {
                match role {
                    RoleLevel::SuperAdmin => RoleLevel::Admin,
                    RoleLevel::Admin => RoleLevel::ReadWrite,
                    RoleLevel::ReadWrite | RoleLevel::ReadOnly => RoleLevel::ReadOnly,
                }
            } else {
                existing.role
            }
        };
        self.write_catalog()?
            .alter_user(username, None, Some(next_role), None)?;
        self.bump_catalog_version();
        self.persist_catalog()?;
        Ok(QueryResult::Affected {
            command_tag: "REVOKE".to_string(),
            rows_affected: 1,
        })
    }

    // -------------------------------------------------------------------------
    // SELECT & EXPLAIN (100% Shared-Lock Multi-Core Concurrent Execution!)
    // -------------------------------------------------------------------------

    fn exec_select(
        &self,
        select: &SelectStmt,
        params: &[ScalarValue],
        snapshot: &Snapshot,
        current_user: &str,
        current_role: RoleLevel,
    ) -> DqlResult<QueryResult> {
        let plan = {
            let catalog = self.read_catalog()?;
            let mut planner = QueryPlanner::with_params(&catalog, params);
            planner.plan_select(select)?
        };
        self.exec_physical_plan(&plan, snapshot, current_user, current_role)
    }

    fn exec_physical_plan(
        &self,
        plan: &PhysicalPlan,
        snapshot: &Snapshot,
        current_user: &str,
        current_role: RoleLevel,
    ) -> DqlResult<QueryResult> {
        let columns = plan.schema().to_vec();
        let opts = ExecOptions {
            batch_size: self.config.vector_batch_size,
            work_mem: self.config.work_mem,
        };
        let ds = StorageDataSource {
            inner: self,
            snapshot,
            current_user,
            current_role,
        };
        let batches = execute_plan_with_options(plan, &ds, opts)?;
        let rows = flatten_batches(&batches);
        Ok(QueryResult::Rows { columns, rows })
    }

    fn exec_explain(
        &self,
        ex: &ExplainStmt,
        params: &[ScalarValue],
        snapshot: &Snapshot,
        current_user: &str,
        current_role: RoleLevel,
    ) -> DqlResult<QueryResult> {
        let Statement::Select(select) = ex.statement.as_ref() else {
            return Err(dql_err!(
                ErrorCode::Unsupported,
                "engine::explain",
                "EXPLAIN currently supports SELECT statements"
            ));
        };
        let (plan, mut text) = {
            let catalog = self.read_catalog()?;
            let mut planner = QueryPlanner::with_params(&catalog, params);
            let plan = planner.plan_select(select)?;
            let text = planner.explain(&plan);
            (plan, text)
        };
        if ex.analyze {
            let start = Instant::now();
            let opts = ExecOptions {
                batch_size: self.config.vector_batch_size,
                work_mem: self.config.work_mem,
            };
            let ds = StorageDataSource {
                inner: self,
                snapshot,
                current_user,
                current_role,
            };
            let batches = execute_plan_with_options(&plan, &ds, opts)?;
            let elapsed = start.elapsed();
            let actual_rows: usize = batches.iter().map(DataBatch::active_len).sum();
            text.push_str(&format!(
                "Execution Time: {:.3} ms (actual_rows={})\n",
                elapsed.as_secs_f64() * 1000.0,
                actual_rows
            ));
        }
        Ok(QueryResult::Explain(text))
    }

    // -------------------------------------------------------------------------
    // DDL: CREATE TABLE / DROP TABLE / ALTER TABLE / TRUNCATE / INDEX
    // -------------------------------------------------------------------------

    fn exec_create_table(&self, stmt: &CreateTableStmt) -> DqlResult<QueryResult> {
        let (schema_name, table_name) = stmt.name.schema_and_name();
        {
            let cat = self.read_catalog()?;
            if cat.lookup_table(&schema_name, &table_name).is_some() {
                if stmt.if_not_exists {
                    return Ok(QueryResult::Affected {
                        command_tag: "CREATE TABLE".to_string(),
                        rows_affected: 0,
                    });
                }
                return Err(dql_err!(
                    ErrorCode::DuplicateObject,
                    "engine::create_table",
                    "table {}.{} already exists",
                    schema_name,
                    table_name
                ));
            }
        }

        let mut serial_specs: Vec<(u32, String, DataType)> = Vec::new();
        let mut columns: Vec<ColumnSchema> = stmt
            .columns
            .iter()
            .enumerate()
            .map(|(i, def)| {
                let column_id = i as u32 + 1;
                let default_value = if def.is_serial && def.default_value.is_none() {
                    let seq_name = format!(
                        "{}_{}_seq",
                        table_name.to_ascii_lowercase(),
                        def.name.to_ascii_lowercase()
                    );
                    serial_specs.push((column_id, seq_name.clone(), def.data_type.clone()));
                    Some(Expr::FuncCall(FuncCallExpr {
                        node_type: AstNodeType::FuncCall,
                        location: def.location,
                        name: "nextval".to_string(),
                        distinct: false,
                        args: vec![Expr::Literal(LiteralExpr {
                            node_type: AstNodeType::Literal,
                            location: def.location,
                            value: ScalarValue::Text(seq_name),
                        })],
                    }))
                } else {
                    def.default_value.clone()
                };
                ColumnSchema {
                    column_id,
                    name: def.name.clone(),
                    data_type: def.data_type.clone(),
                    nullable: def.nullable,
                    default_value,
                    ordinal_pos: i as u16 + 1,
                    is_primary_key: def.is_primary_key,
                    is_unique: def.is_unique,
                    is_serial: def.is_serial,
                    check_expr: def.check_expr.clone(),
                }
            })
            .collect();

        let mut pk_col_names: Vec<String> = columns
            .iter()
            .filter(|c| c.is_primary_key)
            .map(|c| c.name.clone())
            .collect();
        let mut unique_sets: Vec<Vec<String>> = columns
            .iter()
            .filter(|c| c.is_unique && !c.is_primary_key)
            .map(|c| vec![c.name.clone()])
            .collect();
        let mut foreign_keys: Vec<ForeignKeySchema> = Vec::new();
        let mut check_constraints: Vec<Expr> = Vec::new();

        {
            let cat = self.read_catalog()?;
            for constraint in &stmt.constraints {
                match constraint {
                    TableConstraint::PrimaryKey(cols) => {
                        pk_col_names = cols.clone();
                        for name in cols {
                            if let Some(c) = columns
                                .iter_mut()
                                .find(|c| c.name.eq_ignore_ascii_case(name))
                            {
                                c.is_primary_key = true;
                                c.nullable = false;
                                if cols.len() == 1 {
                                    c.is_unique = true;
                                }
                            }
                        }
                    }
                    TableConstraint::Unique(cols) => {
                        unique_sets.push(cols.clone());
                    }
                    TableConstraint::ForeignKey {
                        columns: fk_cols,
                        ref_table,
                        ref_columns,
                        on_delete,
                        on_update,
                    } => {
                        let (rs, rt) = ref_table.schema_and_name();
                        let target = cat.lookup_table(&rs, &rt).ok_or_else(|| {
                            dql_err!(
                                ErrorCode::NotFound,
                                "engine::create_table",
                                "referenced table {}.{} not found",
                                rs,
                                rt
                            )
                        })?;
                        let col_ids: Vec<u32> = fk_cols
                            .iter()
                            .map(|name| {
                                columns
                                    .iter()
                                    .find(|c| c.name.eq_ignore_ascii_case(name))
                                    .map(|c| c.column_id)
                                    .ok_or_else(|| {
                                        dql_err!(
                                            ErrorCode::NotFound,
                                            "engine::create_table",
                                            "foreign key column {} not found",
                                            name
                                        )
                                    })
                            })
                            .collect::<DqlResult<Vec<_>>>()?;
                        let ref_col_ids: Vec<u32> = if ref_columns.is_empty() {
                            target.primary_key_columns.clone()
                        } else {
                            ref_columns
                                .iter()
                                .map(|name| {
                                    target
                                        .columns
                                        .iter()
                                        .find(|c| c.name.eq_ignore_ascii_case(name))
                                        .map(|c| c.column_id)
                                        .ok_or_else(|| {
                                            dql_err!(
                                                ErrorCode::NotFound,
                                                "engine::create_table",
                                                "referenced column {} not found",
                                                name
                                            )
                                        })
                                })
                                .collect::<DqlResult<Vec<_>>>()?
                        };
                        foreign_keys.push(ForeignKeySchema {
                            column_ids: col_ids,
                            ref_table_id: target.table_id,
                            ref_column_ids: ref_col_ids,
                            on_delete: *on_delete,
                            on_update: *on_update,
                        });
                    }
                    TableConstraint::Check(expr) => {
                        check_constraints.push(expr.clone());
                    }
                }
            }
        }

        let pk_col_ids: Vec<u32> = pk_col_names
            .iter()
            .filter_map(|name| {
                columns
                    .iter()
                    .find(|c| c.name.eq_ignore_ascii_case(name))
                    .map(|c| c.column_id)
            })
            .collect();

        let (table_id, created_index_names) = {
            let mut cat = self.write_catalog()?;
            let mut txn = cat.begin();
            let table_id = txn.create_table_with_constraints(
                &cat,
                &schema_name,
                &table_name,
                columns,
                pk_col_ids,
                foreign_keys,
                check_constraints,
            )?;
            for (col_id, seq_name, data_type) in serial_specs {
                txn.create_sequence(SequenceSchema::for_serial_column(
                    seq_name, table_id, col_id, &data_type,
                ));
            }

            let mut created_index_names = Vec::new();
            if !pk_col_names.is_empty() {
                let pk_name = format!("{}_pkey", table_name.to_ascii_lowercase());
                txn.create_index(&cat, &pk_name, table_id, &pk_col_names, true, true)?;
                created_index_names.push(pk_name);
            }
            for (i, ucols) in unique_sets.iter().enumerate() {
                let u_name = format!("{}_uniq_{}", table_name.to_ascii_lowercase(), i + 1);
                txn.create_index(&cat, &u_name, table_id, ucols, true, false)?;
                created_index_names.push(u_name);
            }
            cat.commit(txn)?;
            (table_id, created_index_names)
        };

        self.fsm
            .lock()
            .map_err(|_| dql_err!(ErrorCode::Internal, "engine::fsm", "lock poisoned"))?
            .insert(table_id, FreeSpaceMap::default());
        {
            let mut idxs = self
                .indexes
                .write()
                .map_err(|_| dql_err!(ErrorCode::Internal, "engine::indexes", "lock poisoned"))?;
            for name in created_index_names {
                idxs.insert(
                    name,
                    Arc::new(ConcurrentBPlusTree::new(self.config.btree_order)?),
                );
            }
        }
        self.bump_catalog_version();
        self.persist_catalog()?;

        Ok(QueryResult::Affected {
            command_tag: "CREATE TABLE".to_string(),
            rows_affected: 0,
        })
    }

    fn exec_drop_table(&self, stmt: &DropTableStmt) -> DqlResult<QueryResult> {
        let (schema_name, table_name) = stmt.name.schema_and_name();
        let (table, index_names) = {
            let cat = self.read_catalog()?;
            let Some(table) = cat.lookup_table(&schema_name, &table_name).cloned() else {
                if stmt.if_exists {
                    return Ok(QueryResult::Affected {
                        command_tag: "DROP TABLE".to_string(),
                        rows_affected: 0,
                    });
                }
                return Err(dql_err!(
                    ErrorCode::NotFound,
                    "engine::drop_table",
                    "table {}.{} does not exist",
                    schema_name,
                    table_name
                ));
            };
            let index_names: Vec<String> = cat
                .indexes_for_table(table.table_id)
                .into_iter()
                .map(|i| i.name.clone())
                .collect();
            (table, index_names)
        };
        {
            let mut cat = self.write_catalog()?;
            let mut txn = cat.begin();
            txn.drop_table(&schema_name, &table_name);
            cat.commit(txn)?;
        }
        self.fsm
            .lock()
            .map_err(|_| dql_err!(ErrorCode::Internal, "engine::fsm", "lock poisoned"))?
            .remove(&table.table_id);
        {
            let mut idxs = self
                .indexes
                .write()
                .map_err(|_| dql_err!(ErrorCode::Internal, "engine::indexes", "lock poisoned"))?;
            for iname in &index_names {
                idxs.remove(iname);
                if let Some(p) = self.index_file_path(iname) {
                    let _ = std::fs::remove_file(p);
                }
            }
        }
        self.bump_catalog_version();
        self.persist_catalog()?;
        Ok(QueryResult::Affected {
            command_tag: "DROP TABLE".to_string(),
            rows_affected: 0,
        })
    }

    fn exec_alter_table(&self, stmt: &AlterTableStmt) -> DqlResult<QueryResult> {
        let (schema_name, table_name) = stmt.name.schema_and_name();
        {
            let mut cat = self.write_catalog()?;
            let mut txn = cat.begin();
            txn.alter_table(&schema_name, &table_name, stmt.action.clone());
            cat.commit(txn)?;
        }
        self.bump_catalog_version();
        self.persist_catalog()?;
        Ok(QueryResult::Affected {
            command_tag: "ALTER TABLE".to_string(),
            rows_affected: 0,
        })
    }

    fn exec_truncate_table(&self, stmt: &TruncateTableStmt) -> DqlResult<QueryResult> {
        let (schema_name, table_name) = stmt.name.schema_and_name();
        let (table_id, index_names) = {
            let mut cat = self.write_catalog()?;
            let table = cat
                .lookup_table(&schema_name, &table_name)
                .cloned()
                .ok_or_else(|| {
                    dql_err!(
                        ErrorCode::NotFound,
                        "engine::truncate",
                        "table {}.{} not found",
                        schema_name,
                        table_name
                    )
                })?;
            cat.clear_table_pages(table.table_id);
            let names: Vec<String> = cat
                .indexes_for_table(table.table_id)
                .into_iter()
                .map(|i| i.name.clone())
                .collect();
            (table.table_id, names)
        };
        self.fsm
            .lock()
            .map_err(|_| dql_err!(ErrorCode::Internal, "engine::fsm", "lock poisoned"))?
            .insert(table_id, FreeSpaceMap::default());
        {
            let mut idxs = self
                .indexes
                .write()
                .map_err(|_| dql_err!(ErrorCode::Internal, "engine::indexes", "lock poisoned"))?;
            for idx in index_names {
                idxs.insert(
                    idx,
                    Arc::new(ConcurrentBPlusTree::new(self.config.btree_order)?),
                );
            }
        }
        self.bump_catalog_version();
        self.persist_catalog()?;
        Ok(QueryResult::Affected {
            command_tag: "TRUNCATE TABLE".to_string(),
            rows_affected: 0,
        })
    }

    fn exec_create_index(&self, stmt: &CreateIndexStmt, snap: &Snapshot) -> DqlResult<QueryResult> {
        let lower_name = stmt.name.to_ascii_lowercase();
        let (schema_name, table_name) = stmt.table.schema_and_name();
        let (table, idx_schema) = {
            let mut cat = self.write_catalog()?;
            if cat.lookup_index(&lower_name).is_some() {
                if stmt.if_not_exists {
                    return Ok(QueryResult::Affected {
                        command_tag: "CREATE INDEX".to_string(),
                        rows_affected: 0,
                    });
                }
                return Err(dql_err!(
                    ErrorCode::DuplicateObject,
                    "engine::create_index",
                    "index '{}' already exists",
                    stmt.name
                ));
            }
            let table = cat
                .lookup_table(&schema_name, &table_name)
                .cloned()
                .ok_or_else(|| {
                    dql_err!(
                        ErrorCode::NotFound,
                        "engine::create_index",
                        "table {}.{} not found",
                        schema_name,
                        table_name
                    )
                })?;
            let mut txn = cat.begin();
            txn.create_index(
                &cat,
                &lower_name,
                table.table_id,
                &stmt.columns,
                stmt.is_unique,
                false,
            )?;
            cat.commit(txn)?;
            let idx_schema = cat.lookup_index(&lower_name).unwrap().clone();
            (table, idx_schema)
        };

        if let Err(err) = self.build_btree_index(&table, &idx_schema, snap) {
            let mut cat = self.write_catalog()?;
            let mut rb = cat.begin();
            rb.drop_index(&lower_name);
            let _ = cat.commit(rb);
            return Err(err);
        }
        self.bump_catalog_version();
        self.persist_catalog()?;
        Ok(QueryResult::Affected {
            command_tag: "CREATE INDEX".to_string(),
            rows_affected: 0,
        })
    }

    fn exec_drop_index(&self, stmt: &DropIndexStmt) -> DqlResult<QueryResult> {
        let lower_name = stmt.name.to_ascii_lowercase();
        {
            let mut cat = self.write_catalog()?;
            if cat.lookup_index(&lower_name).is_none() {
                if stmt.if_exists {
                    return Ok(QueryResult::Affected {
                        command_tag: "DROP INDEX".to_string(),
                        rows_affected: 0,
                    });
                }
                return Err(dql_err!(
                    ErrorCode::NotFound,
                    "engine::drop_index",
                    "index '{}' not found",
                    stmt.name
                ));
            }
            let mut txn = cat.begin();
            txn.drop_index(&lower_name);
            cat.commit(txn)?;
        }
        self.indexes
            .write()
            .map_err(|_| dql_err!(ErrorCode::Internal, "engine::indexes", "lock poisoned"))?
            .remove(&lower_name);
        if let Some(p) = self.index_file_path(&lower_name) {
            let _ = std::fs::remove_file(p);
        }
        self.bump_catalog_version();
        self.persist_catalog()?;
        Ok(QueryResult::Affected {
            command_tag: "DROP INDEX".to_string(),
            rows_affected: 0,
        })
    }

    // -------------------------------------------------------------------------
    // DML: INSERT / UPDATE / DELETE (with O(log N) B+Tree Fast-Path for UPDATE/DELETE & FK!)
    // -------------------------------------------------------------------------

    fn exec_insert(
        &self,
        stmt: &InsertStmt,
        params: &[ScalarValue],
        txn: &mut ActiveTransaction,
        current_user: &str,
        current_role: RoleLevel,
    ) -> DqlResult<QueryResult> {
        let (schema_name, table_name) = stmt.table.schema_and_name();
        let (table, table_indexes) = {
            let cat = self.read_catalog()?;
            let table = cat
                .lookup_table(&schema_name, &table_name)
                .cloned()
                .ok_or_else(|| {
                    dql_err!(
                        ErrorCode::NotFound,
                        "engine::insert",
                        "table {}.{} not found",
                        schema_name,
                        table_name
                    )
                })?;
            let idxs: Vec<crate::catalog::IndexSchema> = cat
                .indexes_for_table(table.table_id)
                .into_iter()
                .cloned()
                .collect();
            (table, idxs)
        };

        let mut snap = txn.snapshot.clone();
        snap.current_cmd = txn.cmd_id;
        let data_source = StorageDataSource {
            inner: self,
            snapshot: &snap,
            current_user,
            current_role,
        };

        let raw_rows: Vec<Vec<Option<ScalarValue>>> = match &stmt.source {
            InsertSource::Values(expr_rows) => {
                // Bind all expressions first so the catalog read lock is released before
                // evaluation (which may invoke `nextval()` and acquire the catalog write lock).
                let bound_rows: Vec<Vec<Option<TypedExpr>>> = {
                    let cat = self.read_catalog()?;
                    let mut planner = QueryPlanner::with_params(&cat, params);
                    let mut rows = Vec::with_capacity(expr_rows.len());
                    for erow in expr_rows {
                        let mut exprs = Vec::with_capacity(erow.len());
                        for e in erow {
                            if matches!(e, Expr::Default) {
                                exprs.push(None);
                            } else {
                                exprs.push(Some(planner.bind_expr(e, &[])?));
                            }
                        }
                        rows.push(exprs);
                    }
                    rows
                };
                let dummy = DataBatch {
                    columns: Vec::new(),
                    num_rows: 1,
                    selection: None,
                };
                let mut rows = Vec::with_capacity(bound_rows.len());
                for brow in &bound_rows {
                    let mut vals = Vec::with_capacity(brow.len());
                    for expr_opt in brow {
                        match expr_opt {
                            None => vals.push(None),
                            Some(bound) => vals.push(Some(eval_scalar_expr(
                                &bound.expr,
                                &dummy,
                                0,
                                &data_source,
                                1,
                            )?)),
                        }
                    }
                    rows.push(vals);
                }
                rows
            }
            InsertSource::Select(sel) => self
                .exec_select(sel, params, &snap, current_user, current_role)?
                .into_rows()?
                .into_iter()
                .map(|r| r.into_iter().map(Some).collect())
                .collect(),
        };

        let col_mapping: Vec<usize> = if stmt.columns.is_empty() {
            (0..table.columns.len()).collect()
        } else {
            stmt.columns
                .iter()
                .map(|cname| {
                    table.column_index(cname).ok_or_else(|| {
                        dql_err!(
                            ErrorCode::NotFound,
                            "engine::insert",
                            "unknown column '{}' on table {}",
                            cname,
                            table.name
                        )
                    })
                })
                .collect::<DqlResult<Vec<_>>>()?
        };

        // Pre-bind column default expressions once outside the row loop (and drop catalog read lock!).
        let bound_defaults: Vec<Option<TypedExpr>> = {
            let cat = self.read_catalog()?;
            let mut planner = QueryPlanner::with_params(&cat, params);
            table
                .columns
                .iter()
                .map(|col| {
                    col.default_value
                        .as_ref()
                        .map(|def| planner.bind_expr(def, &[]))
                        .transpose()
                })
                .collect::<DqlResult<Vec<_>>>()?
        };
        let dummy = DataBatch {
            columns: Vec::new(),
            num_rows: 1,
            selection: None,
        };

        let mut inserted_count = 0u64;
        let mut net_row_delta: i64 = 0;
        let mut returning_rows: Vec<Row> = Vec::new();
        let rec_schema = RecordSchema::new(table.columns.clone());
        let mut encode_buf = Vec::with_capacity(128);

        let has_referencing_fks = if matches!(
            stmt.on_conflict,
            Some(OnConflictAction::Replace | OnConflictAction::DoUpdate(_))
        ) {
            !self
                .read_catalog()?
                .referencing_foreign_keys(table.table_id)
                .is_empty()
        } else {
            false
        };

        // Pre-bind `ON CONFLICT ... DO UPDATE SET` / `ON DUPLICATE KEY UPDATE` assignments once.
        let (upsert_schema, bound_upsert_assigns): (Vec<OutputColumn>, Vec<(usize, TypedExpr)>) =
            if let Some(OnConflictAction::DoUpdate(assignments)) = &stmt.on_conflict {
                let mut schema = Vec::with_capacity(table.columns.len() * 2);
                for c in &table.columns {
                    schema.push(OutputColumn {
                        table_alias: Some(table.name.clone()),
                        name: c.name.clone(),
                        data_type: c.data_type.clone(),
                        nullable: c.nullable,
                    });
                }
                for c in &table.columns {
                    schema.push(OutputColumn {
                        table_alias: Some("excluded".to_string()),
                        name: c.name.clone(),
                        data_type: c.data_type.clone(),
                        nullable: c.nullable,
                    });
                }
                let cat = self.read_catalog()?;
                let mut planner = QueryPlanner::with_params(&cat, params);
                let mut bound = Vec::with_capacity(assignments.len());
                for a in assignments {
                    let col_idx = table.column_index(&a.column).ok_or_else(|| {
                        dql_err!(
                            ErrorCode::NotFound,
                            "engine::insert",
                            "unknown column '{}' in ON CONFLICT DO UPDATE",
                            a.column
                        )
                    })?;
                    let qualified = qualify_unqualified_refs(&a.value, &table.name);
                    let expr = planner.bind_expr(&qualified, &schema)?;
                    bound.push((col_idx, expr));
                }
                (schema, bound)
            } else {
                (Vec::new(), Vec::new())
            };

        for raw in raw_rows {
            if raw.len() != col_mapping.len() {
                return Err(dql_err!(
                    ErrorCode::SchemaError,
                    "engine::insert",
                    "expected {} values, got {}",
                    col_mapping.len(),
                    raw.len()
                ));
            }
            let mut full_row = vec![ScalarValue::Null; table.columns.len()];
            let mut provided = vec![false; table.columns.len()];
            for (val_opt, &target_idx) in raw.into_iter().zip(&col_mapping) {
                if let Some(val) = val_opt {
                    full_row[target_idx] = val.cast_to(&table.columns[target_idx].data_type)?;
                    provided[target_idx] = true;
                }
            }
            for (idx, col) in table.columns.iter().enumerate() {
                if !provided[idx]
                    && let Some(bound_def) = &bound_defaults[idx]
                {
                    let val = eval_scalar_expr(&bound_def.expr, &dummy, 0, &data_source, 1)?;
                    full_row[idx] = val.cast_to(&col.data_type)?;
                }
            }

            match &stmt.on_conflict {
                None | Some(OnConflictAction::DoNothing) => {
                    match self.validate_row_constraints(&table, &table_indexes, &full_row, txn) {
                        Ok(()) => {}
                        Err(err)
                            if err.error_code == ErrorCode::UniqueViolation
                                && matches!(
                                    stmt.on_conflict,
                                    Some(OnConflictAction::DoNothing)
                                ) =>
                        {
                            continue;
                        }
                        Err(err) => return Err(err),
                    }
                    let version = RecordVersion::new(txn.txn_id, txn.cmd_id, full_row.clone());
                    rec_schema.encode_into(&version, &mut encode_buf)?;
                    let tuple_id = self.insert_encoded_tuple(table.table_id, &encode_buf, txn)?;
                    self.insert_into_table_indexes(&table, &table_indexes, &full_row, tuple_id)?;
                    txn.undo_log.push(TxnUndoAction::UndoInsert {
                        table_id: table.table_id,
                        tuple_id,
                    });
                    inserted_count += 1;
                    net_row_delta += 1;
                    if !stmt.returning.is_empty() {
                        returning_rows.push(full_row);
                    }
                }
                Some(OnConflictAction::Replace) => {
                    let conflicts = self.find_conflicting_unique_tuples(
                        &table,
                        &table_indexes,
                        &rec_schema,
                        &full_row,
                        txn,
                    )?;
                    let mut deleted_rows = Vec::with_capacity(conflicts.len());
                    for (old_tid, old_row) in conflicts {
                        self.write_tx_mgr()?.lock_tuple(txn, old_tid)?;
                        self.mark_tuple_deleted(table.table_id, old_tid, txn)?;
                        deleted_rows.push(old_row);
                    }
                    let mut check_txn = txn.clone();
                    if !deleted_rows.is_empty() {
                        check_txn.cmd_id = txn.cmd_id + 1;
                    }
                    self.validate_row_constraints(&table, &table_indexes, &full_row, &check_txn)?;
                    let version = RecordVersion::new(txn.txn_id, txn.cmd_id, full_row.clone());
                    rec_schema.encode_into(&version, &mut encode_buf)?;
                    let tuple_id = self.insert_encoded_tuple(table.table_id, &encode_buf, txn)?;
                    self.insert_into_table_indexes(&table, &table_indexes, &full_row, tuple_id)?;
                    txn.undo_log.push(TxnUndoAction::UndoInsert {
                        table_id: table.table_id,
                        tuple_id,
                    });
                    if has_referencing_fks && !deleted_rows.is_empty() {
                        self.enforce_parent_fk_delete(&table, &deleted_rows, txn, 0)?;
                    }
                    inserted_count += 1;
                    net_row_delta += 1 - deleted_rows.len() as i64;
                    if !stmt.returning.is_empty() {
                        returning_rows.push(full_row);
                    }
                }
                Some(OnConflictAction::DoUpdate(_)) => {
                    let conflicts = self.find_conflicting_unique_tuples(
                        &table,
                        &table_indexes,
                        &rec_schema,
                        &full_row,
                        txn,
                    )?;
                    if let Some((old_tid, old_row)) = conflicts.into_iter().next() {
                        let mut combined_row = Vec::with_capacity(table.columns.len() * 2);
                        combined_row.extend_from_slice(&old_row);
                        combined_row.extend_from_slice(&full_row);
                        let batch = DataBatch::from_rows(&upsert_schema, &[combined_row]);
                        let mut updated_row = old_row.clone();
                        for (col_idx, expr) in &bound_upsert_assigns {
                            let val = eval_scalar_expr(&expr.expr, &batch, 0, &data_source, 1)?;
                            updated_row[*col_idx] =
                                val.cast_to(&table.columns[*col_idx].data_type)?;
                        }
                        self.write_tx_mgr()?.lock_tuple(txn, old_tid)?;
                        self.mark_tuple_deleted(table.table_id, old_tid, txn)?;
                        let mut check_txn = txn.clone();
                        check_txn.cmd_id = txn.cmd_id + 1;
                        self.validate_row_constraints(
                            &table,
                            &table_indexes,
                            &updated_row,
                            &check_txn,
                        )?;
                        let version =
                            RecordVersion::new(txn.txn_id, txn.cmd_id, updated_row.clone());
                        rec_schema.encode_into(&version, &mut encode_buf)?;
                        let new_tid =
                            self.insert_encoded_tuple(table.table_id, &encode_buf, txn)?;
                        self.insert_into_table_indexes(
                            &table,
                            &table_indexes,
                            &updated_row,
                            new_tid,
                        )?;
                        txn.undo_log.push(TxnUndoAction::UndoInsert {
                            table_id: table.table_id,
                            tuple_id: new_tid,
                        });
                        if has_referencing_fks {
                            self.enforce_parent_fk_update(
                                &table,
                                &[(old_row, updated_row.clone())],
                                txn,
                                0,
                            )?;
                        }
                        inserted_count += 1;
                        if !stmt.returning.is_empty() {
                            returning_rows.push(updated_row);
                        }
                    } else {
                        self.validate_row_constraints(&table, &table_indexes, &full_row, txn)?;
                        let version = RecordVersion::new(txn.txn_id, txn.cmd_id, full_row.clone());
                        rec_schema.encode_into(&version, &mut encode_buf)?;
                        let tuple_id =
                            self.insert_encoded_tuple(table.table_id, &encode_buf, txn)?;
                        self.insert_into_table_indexes(
                            &table,
                            &table_indexes,
                            &full_row,
                            tuple_id,
                        )?;
                        txn.undo_log.push(TxnUndoAction::UndoInsert {
                            table_id: table.table_id,
                            tuple_id,
                        });
                        inserted_count += 1;
                        net_row_delta += 1;
                        if !stmt.returning.is_empty() {
                            returning_rows.push(full_row);
                        }
                    }
                }
            }
        }

        if net_row_delta != 0 {
            self.write_catalog()?
                .adjust_row_count(table.table_id, net_row_delta);
        }

        if !stmt.returning.is_empty() {
            return self.eval_returning(&table, &stmt.returning, returning_rows, params);
        }

        Ok(QueryResult::Affected {
            command_tag: "INSERT".to_string(),
            rows_affected: inserted_count,
        })
    }

    fn find_conflicting_unique_tuples(
        &self,
        table: &TableSchema,
        table_indexes: &[crate::catalog::IndexSchema],
        rec_schema: &RecordSchema,
        row: &Row,
        txn: &ActiveTransaction,
    ) -> DqlResult<Vec<(TupleId, Row)>> {
        let mut seen = FxHashSet::default();
        let mut conflicts = Vec::new();
        let mut lazy_snap: Option<Snapshot> = None;

        for idx in table_indexes {
            if !idx.is_unique {
                continue;
            }
            let key = extract_index_key(table, &idx.column_ids, row);
            if !idx.is_primary && key.has_null() {
                continue;
            }
            let existing_tids: Vec<TupleId> = match self.get_index(&idx.name) {
                Some(tree) => tree.read_with(|t| t.lookup_slice(&key).unwrap_or(&[]).to_vec())?,
                None => continue,
            };
            if existing_tids.is_empty() {
                continue;
            }
            let tx_mgr = self.read_tx_mgr()?;
            let check_snap = lazy_snap.get_or_insert_with(|| {
                let mut s = tx_mgr.take_snapshot(txn.txn_id, txn.cmd_id + 1);
                s.current_txn = txn.txn_id;
                s
            });
            for tid in existing_tids {
                if !seen.insert(tid) {
                    continue;
                }
                let decoded = self
                    .buffer_pool
                    .with_page(tid.page_id, |p| {
                        if let Some(raw) = p.read_record_slice(tid.slot_id)? {
                            let hdr = RecordSchema::decode_header(raw)?;
                            if tx_mgr.is_visible(hdr, check_snap) {
                                return Ok(Some(rec_schema.decode(raw)?.values));
                            }
                        }
                        Ok(None)
                    })?
                    .flatten();
                if let Some(existing_row) = decoded {
                    conflicts.push((tid, existing_row));
                }
            }
        }
        Ok(conflicts)
    }

    fn exec_update(
        &self,
        stmt: &UpdateStmt,
        params: &[ScalarValue],
        txn: &mut ActiveTransaction,
        current_user: &str,
        current_role: RoleLevel,
    ) -> DqlResult<QueryResult> {
        let (schema_name, table_name) = stmt.table.schema_and_name();
        let (table, table_indexes) = {
            let cat = self.read_catalog()?;
            let table = cat
                .lookup_table(&schema_name, &table_name)
                .cloned()
                .ok_or_else(|| {
                    dql_err!(
                        ErrorCode::NotFound,
                        "engine::update",
                        "table {}.{} not found",
                        schema_name,
                        table_name
                    )
                })?;
            let idxs: Vec<crate::catalog::IndexSchema> = cat
                .indexes_for_table(table.table_id)
                .into_iter()
                .cloned()
                .collect();
            (table, idxs)
        };
        let alias = stmt.alias.clone().unwrap_or_else(|| table.name.clone());
        let row_schema: Vec<OutputColumn> = table
            .columns
            .iter()
            .map(|c| OutputColumn {
                table_alias: Some(alias.clone()),
                name: c.name.clone(),
                data_type: c.data_type.clone(),
                nullable: c.nullable,
            })
            .collect();

        let (bound_where, bound_assigns) = {
            let cat = self.read_catalog()?;
            let mut planner = QueryPlanner::with_params(&cat, params);
            let bound_where = stmt
                .where_clause
                .as_ref()
                .map(|w| planner.bind_expr(&w.predicate, &row_schema))
                .transpose()?;
            let mut bound_assigns = Vec::with_capacity(stmt.assignments.len());
            for a in &stmt.assignments {
                let col_idx = table.column_index(&a.column).ok_or_else(|| {
                    dql_err!(
                        ErrorCode::NotFound,
                        "engine::update",
                        "unknown column '{}'",
                        a.column
                    )
                })?;
                let expr = planner.bind_expr(&a.value, &row_schema)?;
                bound_assigns.push((col_idx, expr));
            }
            (bound_where, bound_assigns)
        };

        let mut snap = txn.snapshot.clone();
        snap.current_cmd = txn.cmd_id;
        let data_source = StorageDataSource {
            inner: self,
            snapshot: &snap,
            current_user,
            current_role,
        };
        let matching = self.scan_matching_tuples(
            &table,
            &table_indexes,
            &row_schema,
            bound_where.as_ref(),
            &snap,
            current_user,
            current_role,
        )?;

        let rec_schema = RecordSchema::new(table.columns.clone());
        let mut encode_buf = Vec::with_capacity(128);
        let mut updated = 0u64;
        let mut returning_rows = Vec::new();
        let mut changed_pairs: Vec<(Row, Row)> = Vec::new();
        let has_referencing_fks = !self
            .read_catalog()?
            .referencing_foreign_keys(table.table_id)
            .is_empty();

        for (old_tid, old_row) in matching {
            self.write_tx_mgr()?.lock_tuple(txn, old_tid)?;

            let batch = DataBatch::from_rows(&row_schema, std::slice::from_ref(&old_row));
            let mut new_row = old_row.clone();
            for (col_idx, expr) in &bound_assigns {
                let val = eval_scalar_expr(&expr.expr, &batch, 0, &data_source, 1)?;
                new_row[*col_idx] = val.cast_to(&table.columns[*col_idx].data_type)?;
            }

            self.mark_tuple_deleted(table.table_id, old_tid, txn)?;

            let mut check_txn = txn.clone();
            check_txn.cmd_id = txn.cmd_id + 1;
            self.validate_row_constraints(&table, &table_indexes, &new_row, &check_txn)?;

            let version = RecordVersion::new(txn.txn_id, txn.cmd_id, new_row.clone());
            rec_schema.encode_into(&version, &mut encode_buf)?;
            let new_tid = self.insert_encoded_tuple(table.table_id, &encode_buf, txn)?;

            self.insert_into_table_indexes(&table, &table_indexes, &new_row, new_tid)?;
            txn.undo_log.push(TxnUndoAction::UndoInsert {
                table_id: table.table_id,
                tuple_id: new_tid,
            });
            updated += 1;

            if has_referencing_fks {
                changed_pairs.push((old_row, new_row.clone()));
            }
            if !stmt.returning.is_empty() {
                returning_rows.push(new_row);
            }
        }

        if has_referencing_fks && !changed_pairs.is_empty() {
            self.enforce_parent_fk_update(&table, &changed_pairs, txn, 0)?;
        }

        if !stmt.returning.is_empty() {
            return self.eval_returning(&table, &stmt.returning, returning_rows, params);
        }

        Ok(QueryResult::Affected {
            command_tag: "UPDATE".to_string(),
            rows_affected: updated,
        })
    }

    fn exec_delete(
        &self,
        stmt: &DeleteStmt,
        params: &[ScalarValue],
        txn: &mut ActiveTransaction,
        current_user: &str,
        current_role: RoleLevel,
    ) -> DqlResult<QueryResult> {
        let (schema_name, table_name) = stmt.table.schema_and_name();
        let (table, table_indexes) = {
            let cat = self.read_catalog()?;
            let table = cat
                .lookup_table(&schema_name, &table_name)
                .cloned()
                .ok_or_else(|| {
                    dql_err!(
                        ErrorCode::NotFound,
                        "engine::delete",
                        "table {}.{} not found",
                        schema_name,
                        table_name
                    )
                })?;
            let idxs: Vec<crate::catalog::IndexSchema> = cat
                .indexes_for_table(table.table_id)
                .into_iter()
                .cloned()
                .collect();
            (table, idxs)
        };
        let alias = stmt.alias.clone().unwrap_or_else(|| table.name.clone());
        let row_schema: Vec<OutputColumn> = table
            .columns
            .iter()
            .map(|c| OutputColumn {
                table_alias: Some(alias.clone()),
                name: c.name.clone(),
                data_type: c.data_type.clone(),
                nullable: c.nullable,
            })
            .collect();

        let bound_where = {
            let cat = self.read_catalog()?;
            let mut planner = QueryPlanner::with_params(&cat, params);
            stmt.where_clause
                .as_ref()
                .map(|w| planner.bind_expr(&w.predicate, &row_schema))
                .transpose()?
        };

        let mut snap = txn.snapshot.clone();
        snap.current_cmd = txn.cmd_id;
        let matching = self.scan_matching_tuples(
            &table,
            &table_indexes,
            &row_schema,
            bound_where.as_ref(),
            &snap,
            current_user,
            current_role,
        )?;

        let has_referencing_fks = !self
            .read_catalog()?
            .referencing_foreign_keys(table.table_id)
            .is_empty();
        let mut deleted = 0u64;
        let mut returning_rows = Vec::new();
        let mut deleted_rows = Vec::new();

        for (tid, row) in matching {
            self.write_tx_mgr()?.lock_tuple(txn, tid)?;
            self.mark_tuple_deleted(table.table_id, tid, txn)?;
            deleted += 1;
            if has_referencing_fks {
                deleted_rows.push(row.clone());
            }
            if !stmt.returning.is_empty() {
                returning_rows.push(row);
            }
        }

        if deleted > 0 {
            self.write_catalog()?
                .adjust_row_count(table.table_id, -(deleted as i64));
        }

        if has_referencing_fks && !deleted_rows.is_empty() {
            self.enforce_parent_fk_delete(&table, &deleted_rows, txn, 0)?;
        }

        if !stmt.returning.is_empty() {
            return self.eval_returning(&table, &stmt.returning, returning_rows, params);
        }

        Ok(QueryResult::Affected {
            command_tag: "DELETE".to_string(),
            rows_affected: deleted,
        })
    }

    // -------------------------------------------------------------------------
    // ANALYZE & VACUUM
    // -------------------------------------------------------------------------

    fn exec_analyze(&self, stmt: &AnalyzeStmt, snap: &Snapshot) -> DqlResult<QueryResult> {
        let targets: Vec<TableSchema> = {
            let cat = self.read_catalog()?;
            if let Some(obj) = &stmt.table {
                let (s, t) = obj.schema_and_name();
                vec![cat.lookup_table(&s, &t).cloned().ok_or_else(|| {
                    dql_err!(
                        ErrorCode::NotFound,
                        "engine::analyze",
                        "table {}.{} not found",
                        s,
                        t
                    )
                })?]
            } else {
                cat.user_tables().cloned().collect()
            }
        };

        for table in targets {
            let rec_schema = RecordSchema::new(table.columns.clone());
            let mut live_rows = 0u64;
            let mut dead_rows = 0u64;
            let mut col_sets: Vec<FxHashSet<SqlKey>> = (0..table.columns.len())
                .map(|_| FxHashSet::default())
                .collect();
            let mut null_counts = vec![0u64; table.columns.len()];
            let mut mins: Vec<Option<ScalarValue>> = vec![None; table.columns.len()];
            let mut maxs: Vec<Option<ScalarValue>> = vec![None; table.columns.len()];

            let tx_mgr = self.read_tx_mgr()?;
            for &pid in &table.pages {
                self.buffer_pool.with_page(pid, |page| {
                    for slot in 0..page.slot_count() {
                        if let Some(raw) = page.read_record_slice(slot)? {
                            let hdr = RecordSchema::decode_header(raw)?;
                            if tx_mgr.is_visible(hdr, snap) {
                                live_rows += 1;
                                let ver = rec_schema.decode(raw)?;
                                for (i, val) in ver.values.into_iter().enumerate() {
                                    if val.is_null() {
                                        null_counts[i] += 1;
                                    } else {
                                        col_sets[i].insert(val.to_key());
                                        if mins[i].as_ref().is_none_or(|m| {
                                            val.compare(m).ok() == Some(std::cmp::Ordering::Less)
                                        }) {
                                            mins[i] = Some(val.clone());
                                        }
                                        if maxs[i].as_ref().is_none_or(|m| {
                                            val.compare(m).ok() == Some(std::cmp::Ordering::Greater)
                                        }) {
                                            maxs[i] = Some(val);
                                        }
                                    }
                                }
                            } else {
                                dead_rows += 1;
                            }
                        }
                    }
                    Ok(())
                })?;
            }
            drop(tx_mgr);

            let column_stats = (0..table.columns.len())
                .map(|i| ColumnStats {
                    ndv: col_sets[i].len() as u64,
                    null_count: null_counts[i],
                    min_value: mins[i].clone(),
                    max_value: maxs[i].clone(),
                })
                .collect();

            self.write_catalog()?.update_table_stats(
                table.table_id,
                TableStats {
                    live_rows,
                    dead_rows,
                    page_count: table.pages.len() as u64,
                    column_stats,
                },
            );
        }

        self.bump_catalog_version();
        self.persist_catalog()?;
        Ok(QueryResult::Affected {
            command_tag: "ANALYZE".to_string(),
            rows_affected: 0,
        })
    }

    fn exec_vacuum(&self, stmt: &VacuumStmt) -> DqlResult<QueryResult> {
        let horizon = self.read_tx_mgr()?.vacuum_horizon();
        let targets: Vec<TableSchema> = {
            let cat = self.read_catalog()?;
            if let Some(obj) = &stmt.table {
                let (s, t) = obj.schema_and_name();
                vec![cat.lookup_table(&s, &t).cloned().ok_or_else(|| {
                    dql_err!(
                        ErrorCode::NotFound,
                        "engine::vacuum",
                        "table {}.{} not found",
                        s,
                        t
                    )
                })?]
            } else {
                cat.user_tables().cloned().collect()
            }
        };

        let mut reclaimed = 0u64;
        for table in targets {
            let rec_schema = RecordSchema::new(table.columns.clone());
            for &pid in &table.pages {
                let mut dead_slots: Vec<(u16, Row)> = Vec::new();
                let mut all_visible = true;

                {
                    let tx_mgr = self.read_tx_mgr()?;
                    self.buffer_pool.with_page(pid, |page| {
                        for slot in 0..page.slot_count() {
                            if let Some(raw) = page.read_record_slice(slot)? {
                                let hdr = RecordSchema::decode_header(raw)?;
                                if tx_mgr.is_dead_for_vacuum(hdr, horizon) {
                                    let row = rec_schema.decode(raw)?.values;
                                    dead_slots.push((slot, row));
                                } else if hdr.xmin >= horizon || hdr.xmax != 0 {
                                    all_visible = false;
                                }
                            }
                        }
                        Ok(())
                    })?;
                }

                if !dead_slots.is_empty() {
                    for (slot, row) in &dead_slots {
                        self.remove_from_table_indexes(
                            &table,
                            row,
                            TupleId {
                                page_id: pid,
                                slot_id: *slot,
                            },
                        )?;
                    }
                    let slot_ids: Vec<u16> = dead_slots.iter().map(|(s, _)| *s).collect();
                    let vacuum_lsn = if let Some(wal) = &self.wal {
                        wal.append(WalRecord {
                            lsn: 0,
                            prev_lsn: 0,
                            txn_id: 0,
                            record_type: WalRecordType::PageVacuum,
                            table_id: table.table_id,
                            page_id: pid,
                            slot_id: 0,
                            redo_data: WalRecord::encode_vacuum_slots(&slot_ids),
                            undo_data: Vec::new(),
                            checksum: 0,
                        })?
                    } else {
                        0
                    };
                    let new_free = self.buffer_pool.with_page_mut(pid, |page| {
                        for &slot in &slot_ids {
                            page.delete_record(slot)?;
                        }
                        page.compact()?;
                        if vacuum_lsn > 0 {
                            page.set_lsn(vacuum_lsn)?;
                        }
                        page.free_space()
                    })?;
                    self.fsm
                        .lock()
                        .map_err(|_| dql_err!(ErrorCode::Internal, "engine::fsm", "lock poisoned"))?
                        .entry(table.table_id)
                        .or_default()
                        .update(pid, new_free);
                    reclaimed += dead_slots.len() as u64;
                }

                let mut vm = self
                    .vm
                    .write()
                    .map_err(|_| dql_err!(ErrorCode::Internal, "engine::vm", "lock poisoned"))?;
                if all_visible {
                    vm.mark_all_visible(pid);
                } else {
                    vm.clear(pid);
                }
            }
        }

        if reclaimed > 0
            && let Some(wal) = &self.wal
        {
            wal.flush()?;
        }

        Ok(QueryResult::Affected {
            command_tag: "VACUUM".to_string(),
            rows_affected: reclaimed,
        })
    }

    // -------------------------------------------------------------------------
    // Storage & Index Helpers
    // -------------------------------------------------------------------------

    fn insert_encoded_tuple(
        &self,
        table_id: u32,
        encoded: &[u8],
        txn: &mut ActiveTransaction,
    ) -> DqlResult<TupleId> {
        let required = encoded.len() + crate::storage::SLOT_SIZE;
        let candidate_page = self
            .fsm
            .lock()
            .map_err(|_| dql_err!(ErrorCode::Internal, "engine::fsm", "lock poisoned"))?
            .entry(table_id)
            .or_default()
            .find_page_with_space(required);

        let page_id = if let Some(pid) = candidate_page {
            pid
        } else {
            let new_pid = self.buffer_pool.allocate_page_id();
            let mut page = SlottedPage::new(
                new_pid,
                PageType::Data,
                table_id,
                self.config.page_size as usize,
            )?;
            if let Some(wal) = &self.wal {
                let lsn = wal.append(WalRecord {
                    lsn: 0,
                    prev_lsn: txn.last_lsn,
                    txn_id: txn.txn_id,
                    record_type: WalRecordType::PageInit,
                    table_id,
                    page_id: new_pid,
                    slot_id: 0,
                    redo_data: Vec::new(),
                    undo_data: Vec::new(),
                    checksum: 0,
                })?;
                txn.last_lsn = lsn;
                page.set_lsn(lsn)?;
            }
            self.buffer_pool.insert_page(page)?;
            self.write_catalog()?.register_table_page(table_id, new_pid);
            new_pid
        };

        let (slot_id, free_after) = self.buffer_pool.with_page_mut(page_id, |page| {
            let slot = page.insert_record(encoded)?;
            let free = page.free_space()?;
            Ok((slot, free))
        })?;

        if let Some(wal) = &self.wal {
            let lsn = wal.append(WalRecord {
                lsn: 0,
                prev_lsn: txn.last_lsn,
                txn_id: txn.txn_id,
                record_type: WalRecordType::Insert,
                table_id,
                page_id,
                slot_id,
                redo_data: encoded.to_vec(),
                undo_data: Vec::new(),
                checksum: 0,
            })?;
            txn.last_lsn = lsn;
            self.buffer_pool
                .with_page_mut(page_id, |page| page.set_lsn(lsn))?;
        }

        self.fsm
            .lock()
            .map_err(|_| dql_err!(ErrorCode::Internal, "engine::fsm", "lock poisoned"))?
            .entry(table_id)
            .or_default()
            .update(page_id, free_after);
        self.vm
            .write()
            .map_err(|_| dql_err!(ErrorCode::Internal, "engine::vm", "lock poisoned"))?
            .clear(page_id);
        Ok(TupleId { page_id, slot_id })
    }

    fn mark_tuple_deleted(
        &self,
        table_id: u32,
        tid: TupleId,
        txn: &mut ActiveTransaction,
    ) -> DqlResult<()> {
        let (before_bytes, after_bytes, prev_xmax, prev_cmax) =
            self.buffer_pool.with_page_mut(tid.page_id, |page| {
                let slice = page.read_record_slice_mut(tid.slot_id)?.ok_or_else(|| {
                    dql_err!(
                        ErrorCode::NotFound,
                        "engine::delete_tuple",
                        "tuple ({},{}) missing",
                        tid.page_id,
                        tid.slot_id
                    )
                })?;
                let hdr = RecordSchema::decode_header(slice)?;
                let before = slice.to_vec();
                RecordSchema::patch_xmax(slice, txn.txn_id, txn.cmd_id)?;
                let after = slice.to_vec();
                Ok((before, after, hdr.xmax, hdr.cmax))
            })?;

        if let Some(wal) = &self.wal {
            let lsn = wal.append(WalRecord {
                lsn: 0,
                prev_lsn: txn.last_lsn,
                txn_id: txn.txn_id,
                record_type: WalRecordType::Delete,
                table_id,
                page_id: tid.page_id,
                slot_id: tid.slot_id,
                redo_data: after_bytes,
                undo_data: before_bytes,
                checksum: 0,
            })?;
            txn.last_lsn = lsn;
            self.buffer_pool
                .with_page_mut(tid.page_id, |page| page.set_lsn(lsn))?;
        }

        self.vm
            .write()
            .map_err(|_| dql_err!(ErrorCode::Internal, "engine::vm", "lock poisoned"))?
            .clear(tid.page_id);
        txn.undo_log.push(TxnUndoAction::UndoDelete {
            table_id,
            tuple_id: tid,
            prev_xmax,
            prev_cmax,
        });
        Ok(())
    }

    fn validate_row_constraints(
        &self,
        table: &TableSchema,
        table_indexes: &[crate::catalog::IndexSchema],
        row: &Row,
        txn: &ActiveTransaction,
    ) -> DqlResult<()> {
        let has_check = table.columns.iter().any(|c| c.check_expr.is_some())
            || !table.check_constraints.is_empty();
        let row_schema: Vec<OutputColumn> = if has_check {
            table
                .columns
                .iter()
                .map(|c| OutputColumn {
                    table_alias: Some(table.name.clone()),
                    name: c.name.clone(),
                    data_type: c.data_type.clone(),
                    nullable: c.nullable,
                })
                .collect()
        } else {
            Vec::new()
        };

        for (i, col) in table.columns.iter().enumerate() {
            if !col.nullable && row[i].is_null() {
                return Err(dql_err!(
                    ErrorCode::NotNullViolation,
                    "constraint::not_null",
                    "NULL value in column '{}' violates NOT NULL constraint",
                    col.name
                ));
            }
            if let Some(check) = &col.check_expr {
                let bound = {
                    let cat = self.read_catalog()?;
                    let mut planner = QueryPlanner::new(&cat);
                    planner.bind_expr(check, &row_schema)?
                };
                let batch = DataBatch::from_rows(&row_schema, std::slice::from_ref(row));
                let res = eval_scalar_expr(&bound.expr, &batch, 0, &EmptyDataSource, 1)?;
                if matches!(res, ScalarValue::Bool(false)) {
                    return Err(dql_err!(
                        ErrorCode::CheckViolation,
                        "constraint::check",
                        "row violates CHECK constraint on column '{}'",
                        col.name
                    ));
                }
            }
        }

        for check in &table.check_constraints {
            let bound = {
                let cat = self.read_catalog()?;
                let mut planner = QueryPlanner::new(&cat);
                planner.bind_expr(check, &row_schema)?
            };
            let batch = DataBatch::from_rows(&row_schema, std::slice::from_ref(row));
            let res = eval_scalar_expr(&bound.expr, &batch, 0, &EmptyDataSource, 1)?;
            if matches!(res, ScalarValue::Bool(false)) {
                return Err(dql_err!(
                    ErrorCode::CheckViolation,
                    "constraint::check",
                    "row violates CHECK constraint on table '{}'",
                    table.name
                ));
            }
        }

        // PRIMARY KEY & UNIQUE constraints via O(log N) B+Tree lookup + lazy MVCC snapshot.
        let mut lazy_snap: Option<Snapshot> = None;

        for idx in table_indexes {
            if !idx.is_unique {
                continue;
            }
            let key = extract_index_key(table, &idx.column_ids, row);
            if !idx.is_primary && key.has_null() {
                continue;
            }
            let existing_tids: Vec<TupleId> = match self.get_index(&idx.name) {
                Some(tree) => tree.read_with(|t| t.lookup_slice(&key).unwrap_or(&[]).to_vec())?,
                None => continue,
            };
            if existing_tids.is_empty() {
                continue;
            }

            let tx_mgr = self.read_tx_mgr()?;
            let check_snap = lazy_snap.get_or_insert_with(|| {
                let mut s = tx_mgr.take_snapshot(txn.txn_id, txn.cmd_id + 1);
                s.current_txn = txn.txn_id;
                s
            });

            for tid in existing_tids {
                let visible = self
                    .buffer_pool
                    .with_page(tid.page_id, |p| {
                        if let Some(raw) = p.read_record_slice(tid.slot_id)? {
                            let hdr = RecordSchema::decode_header(raw)?;
                            Ok(tx_mgr.is_visible(hdr, check_snap))
                        } else {
                            Ok(false)
                        }
                    })?
                    .unwrap_or(false);
                if visible {
                    return Err(dql_err!(
                        ErrorCode::UniqueViolation,
                        "constraint::unique",
                        "duplicate key value violates unique constraint '{}'",
                        idx.name
                    ));
                }
            }
        }

        // FOREIGN KEY constraints (O(log N) B+Tree fast-path when referenced columns are indexed!)
        if !table.foreign_keys.is_empty() {
            let tx_mgr = self.read_tx_mgr()?;
            let check_snap = lazy_snap.unwrap_or_else(|| {
                let mut s = tx_mgr.take_snapshot(txn.txn_id, txn.cmd_id + 1);
                s.current_txn = txn.txn_id;
                s
            });

            for fk in &table.foreign_keys {
                let fk_key = extract_index_key(table, &fk.column_ids, row);
                if fk_key.has_null() {
                    continue;
                }
                let (ref_table_opt, matching_idx_name) = {
                    let cat = self.read_catalog()?;
                    let rt = cat.lookup_table_by_id(fk.ref_table_id).cloned();
                    let idx_name = rt.as_ref().and_then(|t| {
                        cat.indexes_for_table(t.table_id)
                            .into_iter()
                            .find(|i| i.column_ids == fk.ref_column_ids)
                            .map(|i| i.name.clone())
                    });
                    (rt, idx_name)
                };
                if let Some(ref_table) = ref_table_opt {
                    let mut found = false;
                    if let Some(iname) = matching_idx_name {
                        if let Some(tree) = self.get_index(&iname) {
                            let tids = tree
                                .read_with(|t| t.lookup_slice(&fk_key).unwrap_or(&[]).to_vec())?;
                            for tid in tids {
                                let vis = self
                                    .buffer_pool
                                    .with_page(tid.page_id, |page| {
                                        if let Some(raw) = page.read_record_slice(tid.slot_id)? {
                                            let hdr = RecordSchema::decode_header(raw)?;
                                            Ok(tx_mgr.is_visible(hdr, &check_snap))
                                        } else {
                                            Ok(false)
                                        }
                                    })?
                                    .unwrap_or(false);
                                if vis {
                                    found = true;
                                    break;
                                }
                            }
                        }
                    } else {
                        let ref_rec_schema = RecordSchema::new(ref_table.columns.clone());
                        let ref_ords: Vec<usize> = fk
                            .ref_column_ids
                            .iter()
                            .filter_map(|&cid| ref_table.column_by_id(cid).map(|(o, _)| o))
                            .collect();
                        for &pid in &ref_table.pages {
                            if let Some(hit) = self.buffer_pool.with_page(pid, |page| {
                                for slot in 0..page.slot_count() {
                                    if let Some(raw) = page.read_record_slice(slot)? {
                                        let hdr = RecordSchema::decode_header(raw)?;
                                        if tx_mgr.is_visible(hdr, &check_snap) {
                                            let vals =
                                                ref_rec_schema.decode_projected(raw, &ref_ords)?;
                                            let cand = CompositeKey(
                                                vals.iter().map(ScalarValue::to_key).collect(),
                                            );
                                            if cand == fk_key {
                                                return Ok(true);
                                            }
                                        }
                                    }
                                }
                                Ok(false)
                            })? && hit
                            {
                                found = true;
                                break;
                            }
                        }
                    }
                    if !found {
                        return Err(dql_err!(
                            ErrorCode::ForeignKeyViolation,
                            "constraint::foreign_key",
                            "foreign key violation referencing table '{}'",
                            ref_table.name
                        ));
                    }
                }
            }
        }

        Ok(())
    }

    /// Enforce parent-side FOREIGN KEY constraints after deleting rows from `parent_table`.
    /// Supports `NO ACTION` / `RESTRICT`, `CASCADE` (recursive), and `SET NULL`.
    fn enforce_parent_fk_delete(
        &self,
        parent_table: &TableSchema,
        deleted_rows: &[Row],
        txn: &mut ActiveTransaction,
        depth: usize,
    ) -> DqlResult<()> {
        if depth > 16 {
            return Err(dql_err!(
                ErrorCode::ForeignKeyViolation,
                "constraint::foreign_key",
                "foreign key cascade depth limit exceeded on table '{}'",
                parent_table.name
            ));
        }
        let referencing = self
            .read_catalog()?
            .referencing_foreign_keys(parent_table.table_id);
        if referencing.is_empty() {
            return Ok(());
        }

        let check_snap = {
            let tx_mgr = self.read_tx_mgr()?;
            let mut s = tx_mgr.take_snapshot(txn.txn_id, txn.cmd_id + 1);
            s.current_txn = txn.txn_id;
            s
        };

        for (child_table_stale, fk) in referencing {
            // Re-fetch child table so any newly allocated pages are visible.
            let (child_table, child_indexes) = {
                let cat = self.read_catalog()?;
                let Some(t) = cat.lookup_table_by_id(child_table_stale.table_id).cloned() else {
                    continue;
                };
                let idxs: Vec<crate::catalog::IndexSchema> = cat
                    .indexes_for_table(t.table_id)
                    .into_iter()
                    .cloned()
                    .collect();
                (t, idxs)
            };

            let mut checked_keys: FxHashSet<CompositeKey> = FxHashSet::default();
            for parent_row in deleted_rows {
                let parent_key = extract_index_key(parent_table, &fk.ref_column_ids, parent_row);
                if parent_key.has_null() || !checked_keys.insert(parent_key.clone()) {
                    continue;
                }
                // If another visible parent row still holds the same referenced key, no violation.
                if self.key_exists_in_table(
                    parent_table,
                    &fk.ref_column_ids,
                    &parent_key,
                    &check_snap,
                )? {
                    continue;
                }
                let child_matches = self.find_visible_rows_matching_key(
                    &child_table,
                    &child_indexes,
                    &fk.column_ids,
                    &parent_key,
                    &check_snap,
                )?;
                if child_matches.is_empty() {
                    continue;
                }

                match fk.on_delete {
                    ForeignKeyAction::NoAction | ForeignKeyAction::Restrict => {
                        return Err(dql_err!(
                            ErrorCode::ForeignKeyViolation,
                            "constraint::foreign_key",
                            "update or delete on table '{}' violates foreign key constraint on table '{}'",
                            parent_table.name,
                            child_table.name
                        ));
                    }
                    ForeignKeyAction::Cascade => {
                        let mut cascaded_rows = Vec::with_capacity(child_matches.len());
                        for (child_tid, child_row) in child_matches {
                            self.write_tx_mgr()?.lock_tuple(txn, child_tid)?;
                            self.mark_tuple_deleted(child_table.table_id, child_tid, txn)?;
                            cascaded_rows.push(child_row);
                        }
                        if !cascaded_rows.is_empty() {
                            self.write_catalog()?.adjust_row_count(
                                child_table.table_id,
                                -(cascaded_rows.len() as i64),
                            );
                            self.enforce_parent_fk_delete(
                                &child_table,
                                &cascaded_rows,
                                txn,
                                depth + 1,
                            )?;
                        }
                    }
                    ForeignKeyAction::SetNull => {
                        let child_ords: Vec<usize> = fk
                            .column_ids
                            .iter()
                            .filter_map(|&cid| child_table.column_by_id(cid).map(|(o, _)| o))
                            .collect();
                        let rec_schema = RecordSchema::new(child_table.columns.clone());
                        let mut encode_buf = Vec::with_capacity(128);
                        let mut child_changes = Vec::with_capacity(child_matches.len());
                        for (child_tid, old_child) in child_matches {
                            self.write_tx_mgr()?.lock_tuple(txn, child_tid)?;
                            let mut new_child = old_child.clone();
                            for &ord in &child_ords {
                                new_child[ord] = ScalarValue::Null;
                            }
                            self.mark_tuple_deleted(child_table.table_id, child_tid, txn)?;
                            let mut check_txn = txn.clone();
                            check_txn.cmd_id = txn.cmd_id + 1;
                            self.validate_row_constraints(
                                &child_table,
                                &child_indexes,
                                &new_child,
                                &check_txn,
                            )?;
                            let version =
                                RecordVersion::new(txn.txn_id, txn.cmd_id, new_child.clone());
                            rec_schema.encode_into(&version, &mut encode_buf)?;
                            let new_tid =
                                self.insert_encoded_tuple(child_table.table_id, &encode_buf, txn)?;
                            self.insert_into_table_indexes(
                                &child_table,
                                &child_indexes,
                                &new_child,
                                new_tid,
                            )?;
                            txn.undo_log.push(TxnUndoAction::UndoInsert {
                                table_id: child_table.table_id,
                                tuple_id: new_tid,
                            });
                            child_changes.push((old_child, new_child));
                        }
                        if !child_changes.is_empty() {
                            self.enforce_parent_fk_update(
                                &child_table,
                                &child_changes,
                                txn,
                                depth + 1,
                            )?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Enforce parent-side FOREIGN KEY constraints after updating rows in `parent_table`.
    /// Supports `NO ACTION` / `RESTRICT`, `CASCADE` (recursive), and `SET NULL`.
    fn enforce_parent_fk_update(
        &self,
        parent_table: &TableSchema,
        changed_pairs: &[(Row, Row)],
        txn: &mut ActiveTransaction,
        depth: usize,
    ) -> DqlResult<()> {
        if depth > 16 {
            return Err(dql_err!(
                ErrorCode::ForeignKeyViolation,
                "constraint::foreign_key",
                "foreign key cascade depth limit exceeded on table '{}'",
                parent_table.name
            ));
        }
        let referencing = self
            .read_catalog()?
            .referencing_foreign_keys(parent_table.table_id);
        if referencing.is_empty() {
            return Ok(());
        }

        let check_snap = {
            let tx_mgr = self.read_tx_mgr()?;
            let mut s = tx_mgr.take_snapshot(txn.txn_id, txn.cmd_id + 1);
            s.current_txn = txn.txn_id;
            s
        };

        for (child_table_stale, fk) in referencing {
            let (child_table, child_indexes) = {
                let cat = self.read_catalog()?;
                let Some(t) = cat.lookup_table_by_id(child_table_stale.table_id).cloned() else {
                    continue;
                };
                let idxs: Vec<crate::catalog::IndexSchema> = cat
                    .indexes_for_table(t.table_id)
                    .into_iter()
                    .cloned()
                    .collect();
                (t, idxs)
            };

            let child_ords: Vec<usize> = fk
                .column_ids
                .iter()
                .filter_map(|&cid| child_table.column_by_id(cid).map(|(o, _)| o))
                .collect();
            let parent_ref_ords: Vec<usize> = fk
                .ref_column_ids
                .iter()
                .filter_map(|&cid| parent_table.column_by_id(cid).map(|(o, _)| o))
                .collect();

            for (old_parent, new_parent) in changed_pairs {
                let old_key = extract_index_key(parent_table, &fk.ref_column_ids, old_parent);
                let new_key = extract_index_key(parent_table, &fk.ref_column_ids, new_parent);
                if old_key.has_null() || old_key == new_key {
                    continue;
                }
                if matches!(
                    fk.on_update,
                    ForeignKeyAction::NoAction | ForeignKeyAction::Restrict
                ) && self.key_exists_in_table(
                    parent_table,
                    &fk.ref_column_ids,
                    &old_key,
                    &check_snap,
                )? {
                    continue;
                }
                let child_matches = self.find_visible_rows_matching_key(
                    &child_table,
                    &child_indexes,
                    &fk.column_ids,
                    &old_key,
                    &check_snap,
                )?;
                if child_matches.is_empty() {
                    continue;
                }

                match fk.on_update {
                    ForeignKeyAction::NoAction | ForeignKeyAction::Restrict => {
                        return Err(dql_err!(
                            ErrorCode::ForeignKeyViolation,
                            "constraint::foreign_key",
                            "update or delete on table '{}' violates foreign key constraint on table '{}'",
                            parent_table.name,
                            child_table.name
                        ));
                    }
                    ForeignKeyAction::Cascade | ForeignKeyAction::SetNull => {
                        let rec_schema = RecordSchema::new(child_table.columns.clone());
                        let mut encode_buf = Vec::with_capacity(128);
                        let mut child_changes = Vec::with_capacity(child_matches.len());
                        for (child_tid, old_child) in child_matches {
                            self.write_tx_mgr()?.lock_tuple(txn, child_tid)?;
                            let mut new_child = old_child.clone();
                            for (pos, &c_ord) in child_ords.iter().enumerate() {
                                if fk.on_update == ForeignKeyAction::Cascade {
                                    let p_val = &new_parent[parent_ref_ords[pos]];
                                    new_child[c_ord] =
                                        p_val.cast_to(&child_table.columns[c_ord].data_type)?;
                                } else {
                                    new_child[c_ord] = ScalarValue::Null;
                                }
                            }
                            self.mark_tuple_deleted(child_table.table_id, child_tid, txn)?;
                            let mut check_txn = txn.clone();
                            check_txn.cmd_id = txn.cmd_id + 1;
                            self.validate_row_constraints(
                                &child_table,
                                &child_indexes,
                                &new_child,
                                &check_txn,
                            )?;
                            let version =
                                RecordVersion::new(txn.txn_id, txn.cmd_id, new_child.clone());
                            rec_schema.encode_into(&version, &mut encode_buf)?;
                            let new_tid =
                                self.insert_encoded_tuple(child_table.table_id, &encode_buf, txn)?;
                            self.insert_into_table_indexes(
                                &child_table,
                                &child_indexes,
                                &new_child,
                                new_tid,
                            )?;
                            txn.undo_log.push(TxnUndoAction::UndoInsert {
                                table_id: child_table.table_id,
                                tuple_id: new_tid,
                            });
                            child_changes.push((old_child, new_child));
                        }
                        if !child_changes.is_empty() {
                            self.enforce_parent_fk_update(
                                &child_table,
                                &child_changes,
                                txn,
                                depth + 1,
                            )?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn key_exists_in_table(
        &self,
        table: &TableSchema,
        col_ids: &[u32],
        target_key: &CompositeKey,
        snap: &Snapshot,
    ) -> DqlResult<bool> {
        let (fresh_table, indexes) = {
            let cat = self.read_catalog()?;
            let Some(t) = cat.lookup_table_by_id(table.table_id).cloned() else {
                return Ok(false);
            };
            let idxs: Vec<crate::catalog::IndexSchema> = cat
                .indexes_for_table(t.table_id)
                .into_iter()
                .cloned()
                .collect();
            (t, idxs)
        };
        let rows =
            self.find_visible_rows_matching_key(&fresh_table, &indexes, col_ids, target_key, snap)?;
        Ok(!rows.is_empty())
    }

    fn find_visible_rows_matching_key(
        &self,
        table: &TableSchema,
        table_indexes: &[crate::catalog::IndexSchema],
        col_ids: &[u32],
        target_key: &CompositeKey,
        snap: &Snapshot,
    ) -> DqlResult<Vec<(TupleId, Row)>> {
        let rec_schema = RecordSchema::new(table.columns.clone());
        let matching_idx = table_indexes
            .iter()
            .find(|i| i.column_ids == col_ids)
            .map(|i| i.name.clone());
        let tx_mgr = self.read_tx_mgr()?;
        let mut results = Vec::new();

        if let Some(iname) = matching_idx
            && let Some(tree) = self.get_index(&iname)
        {
            let tids = tree.read_with(|t| t.lookup_slice(target_key).unwrap_or(&[]).to_vec())?;
            let mut seen: FxHashSet<TupleId> = FxHashSet::default();
            for tid in tids {
                if !seen.insert(tid) {
                    continue;
                }
                if let Some(Some(row)) = self.buffer_pool.with_page(tid.page_id, |page| {
                    let Some(raw) = page.read_record_slice(tid.slot_id)? else {
                        return Ok(None);
                    };
                    let hdr = RecordSchema::decode_header(raw)?;
                    if !tx_mgr.is_visible(hdr, snap) {
                        return Ok(None);
                    }
                    let row = rec_schema.decode(raw)?.values;
                    if extract_index_key(table, col_ids, &row) == *target_key {
                        Ok(Some(row))
                    } else {
                        Ok(None)
                    }
                })? {
                    results.push((tid, row));
                }
            }
            return Ok(results);
        }

        for &pid in &table.pages {
            if let Some(page_rows) = self.buffer_pool.with_page(pid, |page| {
                let mut local = Vec::new();
                for slot in 0..page.slot_count() {
                    if let Some(raw) = page.read_record_slice(slot)? {
                        let hdr = RecordSchema::decode_header(raw)?;
                        if tx_mgr.is_visible(hdr, snap) {
                            let row = rec_schema.decode(raw)?.values;
                            if extract_index_key(table, col_ids, &row) == *target_key {
                                local.push((
                                    TupleId {
                                        page_id: pid,
                                        slot_id: slot,
                                    },
                                    row,
                                ));
                            }
                        }
                    }
                }
                Ok(local)
            })? {
                results.extend(page_rows);
            }
        }
        Ok(results)
    }

    fn insert_into_table_indexes(
        &self,
        table: &TableSchema,
        table_indexes: &[crate::catalog::IndexSchema],
        row: &Row,
        tid: TupleId,
    ) -> DqlResult<()> {
        for idx in table_indexes {
            let key = extract_index_key(table, &idx.column_ids, row);
            let tree = if let Some(existing) = self.get_index(&idx.name) {
                existing
            } else {
                let created = Arc::new(ConcurrentBPlusTree::new(self.config.btree_order)?);
                self.indexes
                    .write()
                    .map_err(|_| dql_err!(ErrorCode::Internal, "engine::indexes", "lock poisoned"))?
                    .insert(idx.name.clone(), Arc::clone(&created));
                created
            };
            tree.write_with(|t| t.insert(key, tid))?;
        }
        Ok(())
    }

    fn remove_from_table_indexes(
        &self,
        table: &TableSchema,
        row: &Row,
        tid: TupleId,
    ) -> DqlResult<()> {
        let index_list: Vec<(String, Vec<u32>)> = self
            .read_catalog()?
            .indexes_for_table(table.table_id)
            .into_iter()
            .map(|i| (i.name.clone(), i.column_ids.clone()))
            .collect();
        for (iname, cids) in index_list {
            let key = extract_index_key(table, &cids, row);
            if let Some(tree) = self.get_index(&iname) {
                tree.write_with(|t| {
                    t.delete(&key, Some(&tid));
                })?;
            }
        }
        Ok(())
    }

    /// O(log N) B+Tree fast-path for `UPDATE`/`DELETE WHERE indexed_col = literal`, falling back to
    /// sequential scan when no equality index matches.
    #[allow(clippy::too_many_arguments)]
    fn scan_matching_tuples(
        &self,
        table: &TableSchema,
        table_indexes: &[crate::catalog::IndexSchema],
        row_schema: &[OutputColumn],
        predicate: Option<&TypedExpr>,
        snap: &Snapshot,
        current_user: &str,
        current_role: RoleLevel,
    ) -> DqlResult<Vec<(TupleId, Row)>> {
        let rec_schema = RecordSchema::new(table.columns.clone());
        let data_source = StorageDataSource {
            inner: self,
            snapshot: snap,
            current_user,
            current_role,
        };
        let mut results = Vec::new();

        // Try O(log N) B+Tree lookup if predicate contains an indexed equality conjunct!
        if let Some(pred) = predicate
            && let Some(candidate_tids) =
                self.try_dml_index_lookup(table, table_indexes, &pred.expr)
        {
            let candidates: Vec<(TupleId, Row)> = {
                let tx_mgr = self.read_tx_mgr()?;
                let mut seen: FxHashSet<TupleId> = FxHashSet::default();
                let mut out = Vec::new();
                for tid in candidate_tids {
                    if !seen.insert(tid) {
                        continue;
                    }
                    let row_opt = self
                        .buffer_pool
                        .with_page(tid.page_id, |page| {
                            let Some(raw) = page.read_record_slice(tid.slot_id)? else {
                                return Ok(None);
                            };
                            let hdr = RecordSchema::decode_header(raw)?;
                            if !tx_mgr.is_visible(hdr, snap) {
                                return Ok(None);
                            }
                            Ok(Some(rec_schema.decode(raw)?.values))
                        })?
                        .flatten();
                    if let Some(row) = row_opt {
                        out.push((tid, row));
                    }
                }
                out
            };
            for (tid, row) in candidates {
                let batch = DataBatch::from_rows(row_schema, std::slice::from_ref(&row));
                if eval_bool(&batch, &pred.expr, 0, &data_source, 1)? {
                    results.push((tid, row));
                }
            }
            return Ok(results);
        }

        // Sequential fallback (release tx_mgr read lock per page before predicate evaluation
        // so correlated EXISTS/IN subqueries in UPDATE/DELETE WHERE clauses never re-acquire it).
        for &pid in &table.pages {
            let page_rows = {
                let tx_mgr = self.read_tx_mgr()?;
                self.buffer_pool.with_page(pid, |page| {
                    let mut local = Vec::new();
                    for slot in 0..page.slot_count() {
                        if let Some(raw) = page.read_record_slice(slot)? {
                            let hdr = RecordSchema::decode_header(raw)?;
                            if tx_mgr.is_visible(hdr, snap) {
                                let ver = rec_schema.decode(raw)?;
                                local.push((
                                    TupleId {
                                        page_id: pid,
                                        slot_id: slot,
                                    },
                                    ver.values,
                                ));
                            }
                        }
                    }
                    Ok(local)
                })?
            };
            if let Some(page_rows) = page_rows {
                for (tid, row) in page_rows {
                    if let Some(pred) = predicate {
                        let batch = DataBatch::from_rows(row_schema, std::slice::from_ref(&row));
                        if !eval_bool(&batch, &pred.expr, 0, &data_source, 1)? {
                            continue;
                        }
                    }
                    results.push((tid, row));
                }
            }
        }
        Ok(results)
    }

    fn try_dml_index_lookup(
        &self,
        table: &TableSchema,
        table_indexes: &[crate::catalog::IndexSchema],
        expr: &BoundExpr,
    ) -> Option<Vec<TupleId>> {
        let mut eq_pairs: Vec<(usize, &ScalarValue)> = Vec::new();
        fn collect_eq<'a>(e: &'a BoundExpr, out: &mut Vec<(usize, &'a ScalarValue)>) {
            match e {
                BoundExpr::Binary {
                    left,
                    op: BinaryOperator::And,
                    right,
                } => {
                    collect_eq(left, out);
                    collect_eq(right, out);
                }
                BoundExpr::Binary {
                    left,
                    op: BinaryOperator::Eq,
                    right,
                } => match (left.as_ref(), right.as_ref()) {
                    (BoundExpr::Column(c), BoundExpr::Literal(v)) if !v.is_null() => {
                        out.push((*c, v));
                    }
                    (BoundExpr::Literal(v), BoundExpr::Column(c)) if !v.is_null() => {
                        out.push((*c, v));
                    }
                    _ => {}
                },
                _ => {}
            }
        }
        collect_eq(expr, &mut eq_pairs);
        if eq_pairs.is_empty() {
            return None;
        }
        for idx in table_indexes {
            if idx.column_ids.len() != 1 {
                continue;
            }
            let (col_ord, col_schema) = table.column_by_id(idx.column_ids[0])?;
            if let Some((_, lit)) = eq_pairs.iter().find(|(ord, _)| *ord == col_ord)
                && let Ok(casted) = lit.cast_to(&col_schema.data_type)
                && casted.compare(lit).ok() == Some(std::cmp::Ordering::Equal)
            {
                let key = CompositeKey::single(casted.to_key());
                if let Some(tree) = self.get_index(&idx.name)
                    && let Ok(tids) =
                        tree.read_with(|t| t.lookup_slice(&key).unwrap_or(&[]).to_vec())
                {
                    return Some(tids);
                }
            }
        }
        None
    }

    fn eval_returning(
        &self,
        table: &TableSchema,
        items: &[SelectItem],
        rows: Vec<Row>,
        params: &[ScalarValue],
    ) -> DqlResult<QueryResult> {
        let base_schema: Vec<OutputColumn> = table
            .columns
            .iter()
            .map(|c| OutputColumn {
                table_alias: Some(table.name.clone()),
                name: c.name.clone(),
                data_type: c.data_type.clone(),
                nullable: c.nullable,
            })
            .collect();
        let (out_cols, exprs) = {
            let cat = self.read_catalog()?;
            let mut planner = QueryPlanner::with_params(&cat, params);
            let mut out_cols = Vec::new();
            let mut exprs = Vec::new();
            for (idx, item) in items.iter().enumerate() {
                match item {
                    SelectItem::Wildcard | SelectItem::QualifiedWildcard(_) => {
                        for (ci, col) in base_schema.iter().enumerate() {
                            out_cols.push(col.clone());
                            exprs.push(BoundExpr::Column(ci));
                        }
                    }
                    SelectItem::Expr { expr, alias } => {
                        let bound = planner.bind_expr(expr, &base_schema)?;
                        out_cols.push(OutputColumn {
                            table_alias: None,
                            name: alias.clone().unwrap_or_else(|| format!("col_{}", idx + 1)),
                            data_type: bound.data_type,
                            nullable: bound.nullable,
                        });
                        exprs.push(bound.expr);
                    }
                }
            }
            (out_cols, exprs)
        };
        let batch = DataBatch::from_rows(&base_schema, &rows);
        let mut out_rows = Vec::with_capacity(rows.len());
        for r in 0..rows.len() {
            let mut vals = Vec::with_capacity(exprs.len());
            for e in &exprs {
                vals.push(eval_scalar_expr(e, &batch, r, &EmptyDataSource, 1)?);
            }
            out_rows.push(vals);
        }
        Ok(QueryResult::Rows {
            columns: out_cols,
            rows: out_rows,
        })
    }

    /// Generate virtual system table rows for `dql_catalog.dql_tables`, `dql_columns`,
    /// `dql_indexes`, and `dql_users`.
    fn system_table_batch(
        &self,
        table: &TableSchema,
        projection: &[usize],
        current_user: &str,
        current_role: RoleLevel,
    ) -> DqlResult<DataBatch> {
        let cat = self.read_catalog()?;
        let all_rows: Vec<Row> = match table.name.as_str() {
            "dql_tables" => cat
                .all_tables()
                .map(|t| {
                    vec![
                        ScalarValue::Int32(t.table_id as i32),
                        ScalarValue::Text(t.schema_name.clone()),
                        ScalarValue::Text(t.name.clone()),
                        ScalarValue::Timestamp(t.created_at as i64),
                        ScalarValue::Text(t.storage_format.clone()),
                        ScalarValue::Int64(t.row_count_estimate as i64),
                    ]
                })
                .collect(),
            "dql_columns" => {
                let mut rows = Vec::new();
                for t in cat.all_tables() {
                    for c in &t.columns {
                        rows.push(vec![
                            ScalarValue::Int32(t.table_id as i32),
                            ScalarValue::Int32(c.column_id as i32),
                            ScalarValue::Text(c.name.clone()),
                            ScalarValue::Text(c.data_type.type_name()),
                            ScalarValue::Bool(c.nullable),
                            ScalarValue::Null,
                            ScalarValue::Int16(c.ordinal_pos as i16),
                        ]);
                    }
                }
                rows
            }
            "dql_indexes" => cat
                .all_indexes()
                .map(|i| {
                    vec![
                        ScalarValue::Int32(i.index_id as i32),
                        ScalarValue::Int32(i.table_id as i32),
                        ScalarValue::Text(i.name.clone()),
                        ScalarValue::Text(i.index_type.clone()),
                        ScalarValue::Bool(i.is_unique),
                        ScalarValue::Bool(i.is_primary),
                        ScalarValue::Text(format!("{:?}", i.column_ids)),
                    ]
                })
                .collect(),
            "dql_users" => cat
                .all_users()
                .filter(|u| current_role >= RoleLevel::Admin || u.username == current_user)
                .map(|u| {
                    vec![
                        ScalarValue::Text(u.username.clone()),
                        ScalarValue::Text(u.role.as_str().to_string()),
                        ScalarValue::Bool(u.password.has_password()),
                        ScalarValue::Bool(u.is_locked),
                        ScalarValue::Timestamp(u.created_at as i64),
                    ]
                })
                .collect(),
            _ => Vec::new(),
        };

        let proj_schema: Vec<OutputColumn> = projection
            .iter()
            .map(|&idx| OutputColumn {
                table_alias: Some(table.name.clone()),
                name: table.columns[idx].name.clone(),
                data_type: table.columns[idx].data_type.clone(),
                nullable: table.columns[idx].nullable,
            })
            .collect();
        let projected_rows: Vec<Row> = all_rows
            .into_iter()
            .map(|r| projection.iter().map(|&i| r[i].clone()).collect())
            .collect();
        Ok(DataBatch::from_rows(&proj_schema, &projected_rows))
    }
}

fn extract_index_key(table: &TableSchema, col_ids: &[u32], row: &Row) -> CompositeKey {
    let keys = col_ids
        .iter()
        .map(|&cid| {
            table
                .column_by_id(cid)
                .map(|(ord, _)| row[ord].to_key())
                .unwrap_or(SqlKey::Null)
        })
        .collect();
    CompositeKey(keys)
}

#[allow(clippy::too_many_arguments)]
fn scan_page_slice_into(
    pages: &[u32],
    projection: &[usize],
    proj_types: &[DataType],
    columns: &[ColumnSchema],
    buffer_pool: &ShardedBufferPool<AnyPageStore>,
    tx_mgr: &TransactionManager,
    vm: &VisibilityMap,
    snapshot: &Snapshot,
    batch_size: usize,
    cols: &mut Vec<ColumnVector>,
    count: &mut usize,
    batches: &mut Vec<DataBatch>,
) -> DqlResult<()> {
    for &pid in pages {
        let all_vis = vm.is_all_visible(pid);
        buffer_pool.with_page(pid, |page| {
            let slot_count = page.slot_count();
            for slot in 0..slot_count {
                let Some(raw) = page.read_record_slice(slot)? else {
                    continue;
                };
                if !all_vis {
                    let hdr = RecordSchema::decode_header(raw)?;
                    if !tx_mgr.is_visible(hdr, snapshot) {
                        continue;
                    }
                }
                if !projection.is_empty() {
                    RecordSchema::decode_projected_cols(columns, raw, projection, cols)?;
                }
                *count += 1;
                if *count >= batch_size {
                    let completed = std::mem::replace(
                        cols,
                        proj_types
                            .iter()
                            .map(|dt| ColumnVector::with_capacity(dt, batch_size))
                            .collect(),
                    );
                    batches.push(DataBatch {
                        columns: completed,
                        num_rows: *count,
                        selection: None,
                    });
                    *count = 0;
                }
            }
            Ok(())
        })?;
    }
    Ok(())
}

/// Lock-free-on-reads Storage-backed `TableDataSource` connecting Vectorized Execution directly to
/// `ShardedBufferPool`, `SlottedPage`, `RecordSchema` (projected columnar decode), `TransactionManager`
/// (MVCC), `ConcurrentBPlusTree` indexes, and Morsel-Driven Parallel Scans!
struct StorageDataSource<'a> {
    inner: &'a EngineInner,
    snapshot: &'a Snapshot,
    current_user: &'a str,
    current_role: RoleLevel,
}

impl<'a> TableDataSource for StorageDataSource<'a> {
    fn seq_scan(
        &self,
        table_id: u32,
        projection: &[usize],
        batch_size: usize,
    ) -> DqlResult<Vec<DataBatch>> {
        let catalog = self.inner.read_catalog()?;
        let table = catalog.lookup_table_by_id(table_id).ok_or_else(|| {
            dql_err!(
                ErrorCode::NotFound,
                "storage::seq_scan",
                "table_id {} not found",
                table_id
            )
        })?;

        if table.schema_name == "dql_catalog" {
            let table_owned = table.clone();
            drop(catalog);
            let batch = self.inner.system_table_batch(
                &table_owned,
                projection,
                self.current_user,
                self.current_role,
            )?;
            return Ok(if batch.is_empty() {
                Vec::new()
            } else {
                vec![batch]
            });
        }

        if table.pages.is_empty() {
            return Ok(Vec::new());
        }

        let columns = table.columns.as_slice();
        let proj_types: Vec<DataType> = projection
            .iter()
            .map(|&i| columns[i].data_type.clone())
            .collect();

        let tx_mgr = self.inner.read_tx_mgr()?;
        let vm = self
            .inner
            .vm
            .read()
            .map_err(|_| dql_err!(ErrorCode::Internal, "storage::vm", "lock poisoned"))?;

        let workers = self.inner.config.effective_workers();
        if workers <= 1 || table.pages.len() < PARALLEL_SCAN_MIN_PAGES {
            let mut batches = Vec::new();
            let mut cols: Vec<ColumnVector> = proj_types
                .iter()
                .map(|dt| ColumnVector::with_capacity(dt, batch_size))
                .collect();
            let mut count = 0usize;
            scan_page_slice_into(
                &table.pages,
                projection,
                &proj_types,
                columns,
                &self.inner.buffer_pool,
                &tx_mgr,
                &vm,
                self.snapshot,
                batch_size,
                &mut cols,
                &mut count,
                &mut batches,
            )?;
            if count > 0 {
                batches.push(DataBatch {
                    columns: cols,
                    num_rows: count,
                    selection: None,
                });
            }
            return Ok(batches);
        }

        // Morsel-driven work-stealing parallel scan across `ShardedBufferPool`!
        let pages = table.pages.as_slice();
        let next_morsel = AtomicUsize::new(0);
        let worker_count = workers.min(pages.len().div_ceil(MORSEL_PAGES));
        let buffer_pool = &self.inner.buffer_pool;
        let tx_ref: &TransactionManager = &tx_mgr;
        let vm_ref: &VisibilityMap = &vm;
        let snap_ref = self.snapshot;

        let worker_results: Vec<DqlResult<Vec<DataBatch>>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(worker_count);
            for _ in 0..worker_count {
                handles.push(scope.spawn(|| -> DqlResult<Vec<DataBatch>> {
                    let mut local_batches = Vec::new();
                    let mut cols: Vec<ColumnVector> = proj_types
                        .iter()
                        .map(|dt| ColumnVector::with_capacity(dt, batch_size))
                        .collect();
                    let mut count = 0usize;
                    loop {
                        let start = next_morsel.fetch_add(MORSEL_PAGES, Ordering::Relaxed);
                        if start >= pages.len() {
                            break;
                        }
                        let end = (start + MORSEL_PAGES).min(pages.len());
                        scan_page_slice_into(
                            &pages[start..end],
                            projection,
                            &proj_types,
                            columns,
                            buffer_pool,
                            tx_ref,
                            vm_ref,
                            snap_ref,
                            batch_size,
                            &mut cols,
                            &mut count,
                            &mut local_batches,
                        )?;
                    }
                    if count > 0 {
                        local_batches.push(DataBatch {
                            columns: cols,
                            num_rows: count,
                            selection: None,
                        });
                    }
                    Ok(local_batches)
                }));
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join().unwrap_or_else(|_| {
                        Err(dql_err!(
                            ErrorCode::Internal,
                            "storage::parallel_scan",
                            "worker panicked"
                        ))
                    })
                })
                .collect()
        });

        let mut merged = Vec::new();
        for res in worker_results {
            merged.extend(res?);
        }
        Ok(merged)
    }

    fn index_scan(
        &self,
        table_id: u32,
        index_name: &str,
        bounds: &IndexBounds,
        projection: &[usize],
        batch_size: usize,
    ) -> DqlResult<Vec<DataBatch>> {
        let Some(tree) = self.inner.get_index(index_name) else {
            return self.seq_scan(table_id, projection, batch_size);
        };

        let catalog = self.inner.read_catalog()?;
        let table = catalog.lookup_table_by_id(table_id).ok_or_else(|| {
            dql_err!(
                ErrorCode::NotFound,
                "storage::index_scan",
                "table_id {} not found",
                table_id
            )
        })?;

        let tids: Vec<TupleId> = tree.read_with(|t| match bounds {
            IndexBounds::Exact(key) => t.lookup_slice(key).unwrap_or(&[]).to_vec(),
            IndexBounds::Range { low, high } => {
                let lo = match low {
                    Bound::Included(k) => Bound::Included(k),
                    Bound::Excluded(k) => Bound::Excluded(k),
                    Bound::Unbounded => Bound::Unbounded,
                };
                let hi = match high {
                    Bound::Included(k) => Bound::Included(k),
                    Bound::Excluded(k) => Bound::Excluded(k),
                    Bound::Unbounded => Bound::Unbounded,
                };
                t.range_iter(lo, hi)
                    .filter(|(k, _)| !k.has_null())
                    .map(|(_, &tid)| tid)
                    .collect()
            }
            IndexBounds::InList(keys) => {
                let mut out = Vec::new();
                let mut seen: FxHashSet<TupleId> = FxHashSet::default();
                for k in keys {
                    if let Some(slice) = t.lookup_slice(k) {
                        for &tid in slice {
                            if seen.insert(tid) {
                                out.push(tid);
                            }
                        }
                    }
                }
                out
            }
        })?;

        if tids.is_empty() {
            return Ok(Vec::new());
        }

        let columns = table.columns.as_slice();
        let proj_types: Vec<DataType> = projection
            .iter()
            .map(|&i| columns[i].data_type.clone())
            .collect();
        let mut cols: Vec<ColumnVector> = proj_types
            .iter()
            .map(|dt| ColumnVector::with_capacity(dt, tids.len().min(batch_size)))
            .collect();
        let mut batches = Vec::new();
        let mut count = 0usize;
        let tx_mgr = self.inner.read_tx_mgr()?;

        for tid in tids {
            let hit = self
                .inner
                .buffer_pool
                .with_page(tid.page_id, |page| {
                    let Some(raw) = page.read_record_slice(tid.slot_id)? else {
                        return Ok(false);
                    };
                    let hdr = RecordSchema::decode_header(raw)?;
                    if !tx_mgr.is_visible(hdr, self.snapshot) {
                        return Ok(false);
                    }
                    if !projection.is_empty() {
                        RecordSchema::decode_projected_cols(columns, raw, projection, &mut cols)?;
                    }
                    Ok(true)
                })?
                .unwrap_or(false);

            if hit {
                count += 1;
                if count >= batch_size {
                    let completed = std::mem::replace(
                        &mut cols,
                        proj_types
                            .iter()
                            .map(|dt| ColumnVector::with_capacity(dt, batch_size))
                            .collect(),
                    );
                    batches.push(DataBatch {
                        columns: completed,
                        num_rows: count,
                        selection: None,
                    });
                    count = 0;
                }
            }
        }

        if count > 0 {
            batches.push(DataBatch {
                columns: cols,
                num_rows: count,
                selection: None,
            });
        }
        Ok(batches)
    }

    fn nextval(&self, name: &str) -> DqlResult<i64> {
        if self.current_role < RoleLevel::ReadWrite {
            return Err(dql_err!(
                ErrorCode::PermissionDenied,
                "storage::nextval",
                "permission denied for nextval (user '{}' has role {}, requires READWRITE)",
                self.current_user,
                self.current_role.as_str()
            ));
        }
        self.inner.write_catalog()?.nextval(name)
    }

    fn currval(&self, name: &str) -> DqlResult<i64> {
        self.inner.read_catalog()?.currval(name)
    }

    fn setval(&self, name: &str, value: i64, is_called: bool) -> DqlResult<i64> {
        if self.current_role < RoleLevel::ReadWrite {
            return Err(dql_err!(
                ErrorCode::PermissionDenied,
                "storage::setval",
                "permission denied for setval (user '{}' has role {}, requires READWRITE)",
                self.current_user,
                self.current_role.as_str()
            ));
        }
        self.inner.write_catalog()?.setval(name, value, is_called)
    }

    fn current_user(&self) -> &str {
        self.current_user
    }
}

struct EmptyDataSource;
impl TableDataSource for EmptyDataSource {
    fn seq_scan(&self, _: u32, _: &[usize], _: usize) -> DqlResult<Vec<DataBatch>> {
        Ok(Vec::new())
    }
    fn index_scan(
        &self,
        _: u32,
        _: &str,
        _: &IndexBounds,
        _: &[usize],
        _: usize,
    ) -> DqlResult<Vec<DataBatch>> {
        Ok(Vec::new())
    }
}

fn dummy_scalar_for_type(dt: &DataType) -> ScalarValue {
    match dt {
        DataType::Int8 => ScalarValue::Int8(0),
        DataType::Int16 => ScalarValue::Int16(0),
        DataType::Int32 => ScalarValue::Int32(0),
        DataType::Int64 => ScalarValue::Int64(0),
        DataType::Float32 => ScalarValue::Float32(0.0),
        DataType::Float64 => ScalarValue::Float64(0.0),
        DataType::Decimal(_, s) => ScalarValue::Decimal(0, *s),
        DataType::Bool => ScalarValue::Bool(false),
        DataType::Text => ScalarValue::Text(String::new()),
        DataType::Bytes => ScalarValue::Bytes(Vec::new()),
        DataType::Date => ScalarValue::Date(0),
        DataType::Timestamp => ScalarValue::Timestamp(0),
        DataType::Uuid => ScalarValue::Uuid([0u8; 16]),
        DataType::Vector(d) => ScalarValue::Vector(vec![0.0; *d]),
    }
}

fn describe_returning(
    catalog: &Catalog,
    table_name: &ObjectName,
    items: &[SelectItem],
    dummy_params: &[ScalarValue],
) -> DqlResult<Option<Vec<OutputColumn>>> {
    let (schema, name) = table_name.schema_and_name();
    let Some(table) = catalog.lookup_table(&schema, &name) else {
        return Ok(None);
    };
    let base_schema: Vec<OutputColumn> = table
        .columns
        .iter()
        .map(|c| OutputColumn {
            table_alias: Some(table.name.clone()),
            name: c.name.clone(),
            data_type: c.data_type.clone(),
            nullable: c.nullable,
        })
        .collect();
    let mut planner = QueryPlanner::with_params(catalog, dummy_params);
    let mut out_cols = Vec::new();
    for (idx, item) in items.iter().enumerate() {
        match item {
            SelectItem::Wildcard | SelectItem::QualifiedWildcard(_) => {
                out_cols.extend(base_schema.iter().cloned());
            }
            SelectItem::Expr { expr, alias } => {
                let bound = planner.bind_expr(expr, &base_schema)?;
                let inferred_name = match expr {
                    Expr::ColumnRef(cr) => cr
                        .parts
                        .last()
                        .cloned()
                        .unwrap_or_else(|| format!("col_{}", idx + 1)),
                    _ => format!("col_{}", idx + 1),
                };
                out_cols.push(OutputColumn {
                    table_alias: None,
                    name: alias.clone().unwrap_or(inferred_name),
                    data_type: bound.data_type,
                    nullable: bound.nullable,
                });
            }
        }
    }
    Ok(Some(out_cols))
}

/// Qualify 1-part column references in `ON CONFLICT DO UPDATE` / `ON DUPLICATE KEY UPDATE`
/// expressions with `table_name` so unqualified column names unambiguously refer to the
/// existing target row while `EXCLUDED.col` / `VALUES(col)` refer to the proposed row.
fn qualify_unqualified_refs(expr: &Expr, table_name: &str) -> Expr {
    match expr {
        Expr::ColumnRef(cr) if cr.parts.len() == 1 => Expr::ColumnRef(ColumnRefExpr {
            node_type: cr.node_type,
            location: cr.location,
            parts: vec![table_name.to_string(), cr.parts[0].clone()],
        }),
        Expr::Binary(b) => Expr::Binary(BinaryExpr {
            node_type: b.node_type,
            location: b.location,
            left: Box::new(qualify_unqualified_refs(&b.left, table_name)),
            op: b.op,
            right: Box::new(qualify_unqualified_refs(&b.right, table_name)),
        }),
        Expr::Unary(u) => Expr::Unary(UnaryExpr {
            node_type: u.node_type,
            location: u.location,
            op: u.op,
            expr: Box::new(qualify_unqualified_refs(&u.expr, table_name)),
        }),
        Expr::FuncCall(f) => Expr::FuncCall(FuncCallExpr {
            node_type: f.node_type,
            location: f.location,
            name: f.name.clone(),
            distinct: f.distinct,
            args: f
                .args
                .iter()
                .map(|a| qualify_unqualified_refs(a, table_name))
                .collect(),
        }),
        Expr::Cast(c) => Expr::Cast(CastExpr {
            node_type: c.node_type,
            location: c.location,
            expr: Box::new(qualify_unqualified_refs(&c.expr, table_name)),
            data_type: c.data_type.clone(),
        }),
        Expr::Between(b) => Expr::Between(BetweenExpr {
            node_type: b.node_type,
            location: b.location,
            expr: Box::new(qualify_unqualified_refs(&b.expr, table_name)),
            low: Box::new(qualify_unqualified_refs(&b.low, table_name)),
            high: Box::new(qualify_unqualified_refs(&b.high, table_name)),
            negated: b.negated,
        }),
        Expr::InList(il) => Expr::InList(InListExpr {
            node_type: il.node_type,
            location: il.location,
            expr: Box::new(qualify_unqualified_refs(&il.expr, table_name)),
            source: match &il.source {
                InListSource::ExprList(list) => InListSource::ExprList(
                    list.iter()
                        .map(|e| qualify_unqualified_refs(e, table_name))
                        .collect(),
                ),
                other => other.clone(),
            },
            negated: il.negated,
        }),
        Expr::Case(c) => Expr::Case(CaseExpr {
            node_type: c.node_type,
            location: c.location,
            operand: c
                .operand
                .as_ref()
                .map(|e| Box::new(qualify_unqualified_refs(e, table_name))),
            when_clauses: c
                .when_clauses
                .iter()
                .map(|(w, t)| {
                    (
                        qualify_unqualified_refs(w, table_name),
                        qualify_unqualified_refs(t, table_name),
                    )
                })
                .collect(),
            else_clause: c
                .else_clause
                .as_ref()
                .map(|e| Box::new(qualify_unqualified_refs(e, table_name))),
        }),
        other => other.clone(),
    }
}
