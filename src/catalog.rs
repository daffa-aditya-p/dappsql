use std::{
    collections::{BTreeMap, HashSet},
    fs::OpenOptions,
    io::Write,
    path::Path,
};

use crate::{
    checksum::{FxHashMap, crc32c},
    dql_err,
    error::{DqlResult, ErrorCode},
    sql::ast::{AlterTableAction, Expr},
    types::{DataType, ScalarValue},
};

const CATALOG_MAGIC: u32 = 0xDACA_0002;

#[derive(Debug, Clone, PartialEq)]
pub struct ColumnSchema {
    pub column_id: u32,
    pub name: String,
    pub data_type: DataType,
    pub nullable: bool,
    pub default_value: Option<Expr>,
    pub ordinal_pos: u16,
    pub is_primary_key: bool,
    pub is_unique: bool,
    pub check_expr: Option<Expr>,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct ColumnStats {
    pub ndv: u64,
    pub null_count: u64,
    pub min_value: Option<ScalarValue>,
    pub max_value: Option<ScalarValue>,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct TableStats {
    pub live_rows: u64,
    pub dead_rows: u64,
    pub page_count: u64,
    pub column_stats: Vec<ColumnStats>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ForeignKeySchema {
    pub column_ids: Vec<u32>,
    pub ref_table_id: u32,
    pub ref_column_ids: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TableSchema {
    pub table_id: u32,
    pub schema_name: String,
    pub name: String,
    pub created_at: u64,
    pub storage_format: String,
    pub row_count_estimate: u64,
    pub schema_version: u64,
    pub columns: Vec<ColumnSchema>,
    /// Persistent heap page IDs owned by this table.
    pub pages: Vec<u32>,
    /// Table-level primary key column IDs (supports composite primary keys).
    pub primary_key_columns: Vec<u32>,
    pub foreign_keys: Vec<ForeignKeySchema>,
    pub stats: TableStats,
}

impl TableSchema {
    pub fn column_index(&self, name: &str) -> Option<usize> {
        self.columns
            .iter()
            .position(|c| c.name.eq_ignore_ascii_case(name))
    }

    pub fn column_by_id(&self, column_id: u32) -> Option<(usize, &ColumnSchema)> {
        self.columns
            .iter()
            .enumerate()
            .find(|(_, c)| c.column_id == column_id)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct IndexSchema {
    pub index_id: u32,
    pub table_id: u32,
    pub name: String,
    pub index_type: String,
    pub is_unique: bool,
    pub is_primary: bool,
    pub column_ids: Vec<u32>,
}

#[derive(Debug, Clone)]
pub struct Catalog {
    next_table_id: u32,
    next_index_id: u32,
    tables_by_name: BTreeMap<(String, String), TableSchema>,
    indexes_by_name: BTreeMap<String, IndexSchema>,
    tables_by_id: FxHashMap<u32, (String, String)>,
}

#[derive(Debug, Clone)]
enum CatalogOp {
    CreateTable(TableSchema),
    DropTable {
        schema: String,
        table: String,
    },
    CreateIndex(IndexSchema),
    DropIndex {
        name: String,
    },
    AlterTable {
        schema: String,
        table: String,
        action: AlterTableAction,
    },
    UpdateRowCount {
        table_id: u32,
        delta: i64,
    },
}

#[derive(Debug, Clone)]
pub struct CatalogTxn {
    staged: Vec<CatalogOp>,
}

impl Catalog {
    /// Create a catalog seeded with the system tables (`dql_catalog.dql_tables`, `dql_columns`, `dql_indexes`).
    pub fn bootstrap() -> Self {
        let mut catalog = Self {
            next_table_id: 1,
            next_index_id: 1,
            tables_by_name: BTreeMap::new(),
            indexes_by_name: BTreeMap::new(),
            tables_by_id: FxHashMap::default(),
        };
        for (schema, name, columns) in system_tables() {
            let _ = catalog.create_table_direct(schema, name, columns);
        }
        catalog
    }

    pub fn begin(&self) -> CatalogTxn {
        CatalogTxn { staged: Vec::new() }
    }

    pub fn commit(&mut self, txn: CatalogTxn) -> DqlResult<()> {
        let snapshot = self.clone();
        for op in txn.staged {
            if let Err(err) = self.apply(op) {
                *self = snapshot;
                return Err(err);
            }
        }
        Ok(())
    }

    pub fn lookup_table(&self, schema: &str, name: &str) -> Option<&TableSchema> {
        self.tables_by_name
            .get(&(schema.to_ascii_lowercase(), name.to_ascii_lowercase()))
            .or_else(|| {
                self.tables_by_name
                    .get(&(schema.to_string(), name.to_string()))
            })
    }

    pub fn lookup_table_mut(&mut self, table_id: u32) -> Option<&mut TableSchema> {
        let key = self.tables_by_id.get(&table_id)?.clone();
        self.tables_by_name.get_mut(&key)
    }

    pub fn lookup_table_by_id(&self, table_id: u32) -> Option<&TableSchema> {
        self.tables_by_id
            .get(&table_id)
            .and_then(|key| self.tables_by_name.get(key))
    }

    pub fn lookup_index(&self, name: &str) -> Option<&IndexSchema> {
        self.indexes_by_name
            .get(&name.to_ascii_lowercase())
            .or_else(|| self.indexes_by_name.get(name))
    }

    /// Real catalog index lookup by table_id (replaces broken name-guessing in old planner).
    pub fn indexes_for_table(&self, table_id: u32) -> Vec<&IndexSchema> {
        self.indexes_by_name
            .values()
            .filter(|idx| idx.table_id == table_id)
            .collect()
    }

    pub fn all_indexes(&self) -> impl Iterator<Item = &IndexSchema> {
        self.indexes_by_name.values()
    }

    pub fn user_tables(&self) -> impl Iterator<Item = &TableSchema> {
        self.tables_by_name
            .values()
            .filter(|table| table.schema_name != "dql_catalog")
    }

    pub fn all_tables(&self) -> impl Iterator<Item = &TableSchema> {
        self.tables_by_name.values()
    }

    pub fn register_table_page(&mut self, table_id: u32, page_id: u32) {
        if let Some(table) = self.lookup_table_mut(table_id)
            && !table.pages.contains(&page_id)
        {
            table.pages.push(page_id);
            table.stats.page_count = table.pages.len() as u64;
        }
    }

    pub fn update_table_stats(&mut self, table_id: u32, stats: TableStats) {
        if let Some(table) = self.lookup_table_mut(table_id) {
            table.row_count_estimate = stats.live_rows;
            table.stats = stats;
        }
    }

    pub fn adjust_row_count(&mut self, table_id: u32, delta: i64) {
        if let Some(table) = self.lookup_table_mut(table_id) {
            table.row_count_estimate = (table.row_count_estimate as i64 + delta).max(0) as u64;
            table.stats.live_rows = table.row_count_estimate;
        }
    }

    pub fn clear_table_pages(&mut self, table_id: u32) {
        if let Some(table) = self.lookup_table_mut(table_id) {
            table.pages.clear();
            table.row_count_estimate = 0;
            table.stats.live_rows = 0;
            table.stats.dead_rows = 0;
            table.stats.page_count = 0;
        }
    }

    /// Persist catalog atomically (write temp file -> fdatasync -> rename) with CRC32C checksum.
    pub fn save_to_file(&self, path: impl AsRef<Path>) -> DqlResult<()> {
        let path = path.as_ref();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| {
                dql_err!(ErrorCode::IoError, "catalog::save", "mkdir failed: {}", e)
            })?;
        }
        let encoded = self.encode_binary();
        let tmp = path.with_extension("bin.tmp");
        {
            let mut file = OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&tmp)
                .map_err(|e| {
                    dql_err!(
                        ErrorCode::IoError,
                        "catalog::save",
                        "open tmp failed: {}",
                        e
                    )
                })?;
            file.write_all(&encoded).map_err(|e| {
                dql_err!(ErrorCode::IoError, "catalog::save", "write failed: {}", e)
            })?;
            file.sync_data().map_err(|e| {
                dql_err!(ErrorCode::IoError, "catalog::save", "fsync failed: {}", e)
            })?;
        }
        crate::storage::disk::replace_file_atomic(&tmp, path)
            .map_err(|e| dql_err!(ErrorCode::IoError, "catalog::save", "rename failed: {}", e))?;
        Ok(())
    }

    pub fn load_from_file(path: impl AsRef<Path>) -> DqlResult<Self> {
        let path = path.as_ref();
        if !path.exists() {
            return Ok(Self::bootstrap());
        }
        let bytes = std::fs::read(path)
            .map_err(|e| dql_err!(ErrorCode::IoError, "catalog::load", "read failed: {}", e))?;
        Self::decode_binary(&bytes)
    }

    fn encode_binary(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(1024);
        out.extend_from_slice(&CATALOG_MAGIC.to_le_bytes());
        out.extend_from_slice(&self.next_table_id.to_le_bytes());
        out.extend_from_slice(&self.next_index_id.to_le_bytes());

        let user_tables: Vec<&TableSchema> = self.user_tables().collect();
        out.extend_from_slice(&(user_tables.len() as u32).to_le_bytes());
        for t in user_tables {
            out.extend_from_slice(&t.table_id.to_le_bytes());
            encode_str(&t.schema_name, &mut out);
            encode_str(&t.name, &mut out);
            out.extend_from_slice(&t.created_at.to_le_bytes());
            out.extend_from_slice(&t.row_count_estimate.to_le_bytes());
            out.extend_from_slice(&t.schema_version.to_le_bytes());
            out.extend_from_slice(&(t.columns.len() as u32).to_le_bytes());
            for c in &t.columns {
                out.extend_from_slice(&c.column_id.to_le_bytes());
                encode_str(&c.name, &mut out);
                c.data_type.encode_into(&mut out);
                out.push(u8::from(c.nullable));
                out.extend_from_slice(&c.ordinal_pos.to_le_bytes());
                out.push(u8::from(c.is_primary_key));
                out.push(u8::from(c.is_unique));
            }
            out.extend_from_slice(&(t.pages.len() as u32).to_le_bytes());
            for &pid in &t.pages {
                out.extend_from_slice(&pid.to_le_bytes());
            }
            out.extend_from_slice(&(t.primary_key_columns.len() as u32).to_le_bytes());
            for &cid in &t.primary_key_columns {
                out.extend_from_slice(&cid.to_le_bytes());
            }
        }

        let indexes: Vec<&IndexSchema> = self.indexes_by_name.values().collect();
        out.extend_from_slice(&(indexes.len() as u32).to_le_bytes());
        for idx in indexes {
            out.extend_from_slice(&idx.index_id.to_le_bytes());
            out.extend_from_slice(&idx.table_id.to_le_bytes());
            encode_str(&idx.name, &mut out);
            encode_str(&idx.index_type, &mut out);
            out.push(u8::from(idx.is_unique));
            out.push(u8::from(idx.is_primary));
            out.extend_from_slice(&(idx.column_ids.len() as u32).to_le_bytes());
            for &cid in &idx.column_ids {
                out.extend_from_slice(&cid.to_le_bytes());
            }
        }

        let checksum = crc32c(&out);
        out.extend_from_slice(&checksum.to_le_bytes());
        out
    }

    fn decode_binary(bytes: &[u8]) -> DqlResult<Self> {
        if bytes.len() < 16 {
            return Err(dql_err!(
                ErrorCode::CatalogError,
                "catalog::decode",
                "catalog file too short"
            ));
        }
        let body = &bytes[..bytes.len() - 4];
        let stored_crc = u32::from_le_bytes(bytes[bytes.len() - 4..].try_into().unwrap());
        let actual_crc = crc32c(body);
        if stored_crc != actual_crc {
            return Err(dql_err!(
                ErrorCode::CatalogError,
                "catalog::decode",
                "catalog checksum mismatch"
            ));
        }
        let mut cursor = 0usize;
        let magic = read_u32(body, &mut cursor)?;
        if magic != CATALOG_MAGIC {
            return Err(dql_err!(
                ErrorCode::CatalogError,
                "catalog::decode",
                "bad catalog magic 0x{:08x}",
                magic
            ));
        }
        let mut catalog = Self::bootstrap();
        let saved_next_table = read_u32(body, &mut cursor)?;
        let saved_next_index = read_u32(body, &mut cursor)?;
        catalog.next_table_id = catalog.next_table_id.max(saved_next_table);
        catalog.next_index_id = catalog.next_index_id.max(saved_next_index);

        let table_count = read_u32(body, &mut cursor)? as usize;
        for _ in 0..table_count {
            let table_id = read_u32(body, &mut cursor)?;
            let schema_name = read_str(body, &mut cursor)?;
            let name = read_str(body, &mut cursor)?;
            let created_at = read_u64(body, &mut cursor)?;
            let row_count_estimate = read_u64(body, &mut cursor)?;
            let schema_version = read_u64(body, &mut cursor)?;
            let col_count = read_u32(body, &mut cursor)? as usize;
            let mut columns = Vec::with_capacity(col_count);
            for _ in 0..col_count {
                let column_id = read_u32(body, &mut cursor)?;
                let col_name = read_str(body, &mut cursor)?;
                let (data_type, used) = DataType::decode_from(&body[cursor..])?;
                cursor += used;
                let nullable = read_u8(body, &mut cursor)? != 0;
                let ordinal_pos = read_u16(body, &mut cursor)?;
                let is_primary_key = read_u8(body, &mut cursor)? != 0;
                let is_unique = read_u8(body, &mut cursor)? != 0;
                columns.push(ColumnSchema {
                    column_id,
                    name: col_name,
                    data_type,
                    nullable,
                    default_value: None,
                    ordinal_pos,
                    is_primary_key,
                    is_unique,
                    check_expr: None,
                });
            }
            let page_count = read_u32(body, &mut cursor)? as usize;
            let mut pages = Vec::with_capacity(page_count);
            for _ in 0..page_count {
                pages.push(read_u32(body, &mut cursor)?);
            }
            let pk_count = read_u32(body, &mut cursor)? as usize;
            let mut primary_key_columns = Vec::with_capacity(pk_count);
            for _ in 0..pk_count {
                primary_key_columns.push(read_u32(body, &mut cursor)?);
            }
            let stats = TableStats {
                live_rows: row_count_estimate,
                dead_rows: 0,
                page_count: pages.len() as u64,
                column_stats: Vec::new(),
            };
            let table = TableSchema {
                table_id,
                schema_name,
                name,
                created_at,
                storage_format: "heap".to_string(),
                row_count_estimate,
                schema_version,
                columns,
                pages,
                primary_key_columns,
                foreign_keys: Vec::new(),
                stats,
            };
            catalog.apply(CatalogOp::CreateTable(table))?;
        }

        let index_count = read_u32(body, &mut cursor)? as usize;
        for _ in 0..index_count {
            let index_id = read_u32(body, &mut cursor)?;
            let table_id = read_u32(body, &mut cursor)?;
            let name = read_str(body, &mut cursor)?;
            let index_type = read_str(body, &mut cursor)?;
            let is_unique = read_u8(body, &mut cursor)? != 0;
            let is_primary = read_u8(body, &mut cursor)? != 0;
            let cid_count = read_u32(body, &mut cursor)? as usize;
            let mut column_ids = Vec::with_capacity(cid_count);
            for _ in 0..cid_count {
                column_ids.push(read_u32(body, &mut cursor)?);
            }
            catalog.apply(CatalogOp::CreateIndex(IndexSchema {
                index_id,
                table_id,
                name,
                index_type,
                is_unique,
                is_primary,
                column_ids,
            }))?;
        }
        Ok(catalog)
    }

    fn apply(&mut self, op: CatalogOp) -> DqlResult<()> {
        match op {
            CatalogOp::CreateTable(mut table) => {
                table.schema_name = table.schema_name.to_ascii_lowercase();
                table.name = table.name.to_ascii_lowercase();
                let key = (table.schema_name.clone(), table.name.clone());
                if self.tables_by_name.contains_key(&key) {
                    return Err(dql_err!(
                        ErrorCode::DuplicateObject,
                        "catalog::create_table",
                        "table {}.{} already exists",
                        key.0,
                        key.1
                    ));
                }
                self.next_table_id = self.next_table_id.max(table.table_id + 1);
                self.tables_by_id.insert(table.table_id, key.clone());
                self.tables_by_name.insert(key, table);
                Ok(())
            }
            CatalogOp::DropTable { schema, table } => {
                let key = (schema.to_ascii_lowercase(), table.to_ascii_lowercase());
                let removed = self.tables_by_name.remove(&key).ok_or_else(|| {
                    dql_err!(
                        ErrorCode::NotFound,
                        "catalog::drop_table",
                        "table {}.{} not found",
                        key.0,
                        key.1
                    )
                })?;
                self.tables_by_id.remove(&removed.table_id);
                self.indexes_by_name
                    .retain(|_, index| index.table_id != removed.table_id);
                Ok(())
            }
            CatalogOp::CreateIndex(mut index) => {
                index.name = index.name.to_ascii_lowercase();
                if self.indexes_by_name.contains_key(&index.name) {
                    return Err(dql_err!(
                        ErrorCode::DuplicateObject,
                        "catalog::create_index",
                        "index {} already exists",
                        index.name
                    ));
                }
                self.next_index_id = self.next_index_id.max(index.index_id + 1);
                self.indexes_by_name.insert(index.name.clone(), index);
                Ok(())
            }
            CatalogOp::DropIndex { name } => {
                let key = name.to_ascii_lowercase();
                self.indexes_by_name.remove(&key).ok_or_else(|| {
                    dql_err!(
                        ErrorCode::NotFound,
                        "catalog::drop_index",
                        "index {} not found",
                        name
                    )
                })?;
                Ok(())
            }
            CatalogOp::AlterTable {
                schema,
                table,
                action,
            } => {
                let key = (schema.to_ascii_lowercase(), table.to_ascii_lowercase());
                if let AlterTableAction::RenameTable(new_name) = action {
                    let new_key = (key.0.clone(), new_name.to_ascii_lowercase());
                    if self.tables_by_name.contains_key(&new_key) {
                        return Err(dql_err!(
                            ErrorCode::DuplicateObject,
                            "catalog::alter_table",
                            "table {}.{} already exists",
                            new_key.0,
                            new_key.1
                        ));
                    }
                    let mut tbl = self.tables_by_name.remove(&key).ok_or_else(|| {
                        dql_err!(
                            ErrorCode::NotFound,
                            "catalog::alter_table",
                            "table {}.{} does not exist",
                            key.0,
                            key.1
                        )
                    })?;
                    tbl.name = new_key.1.clone();
                    tbl.schema_version += 1;
                    self.tables_by_id.insert(tbl.table_id, new_key.clone());
                    self.tables_by_name.insert(new_key, tbl);
                    return Ok(());
                }

                let schema_ref = self.tables_by_name.get_mut(&key).ok_or_else(|| {
                    dql_err!(
                        ErrorCode::NotFound,
                        "catalog::alter_table",
                        "table {}.{} does not exist",
                        key.0,
                        key.1
                    )
                })?;
                match action {
                    AlterTableAction::AddColumn(def) => {
                        if schema_ref
                            .columns
                            .iter()
                            .any(|c| c.name.eq_ignore_ascii_case(&def.name))
                        {
                            return Err(dql_err!(
                                ErrorCode::DuplicateObject,
                                "catalog::alter_table",
                                "column {} already exists",
                                def.name
                            ));
                        }
                        let column_id = schema_ref
                            .columns
                            .iter()
                            .map(|c| c.column_id)
                            .max()
                            .unwrap_or(0)
                            + 1;
                        let ordinal_pos = schema_ref.columns.len() as u16 + 1;
                        schema_ref.columns.push(ColumnSchema {
                            column_id,
                            name: def.name,
                            data_type: def.data_type,
                            nullable: def.nullable,
                            default_value: def.default_value,
                            ordinal_pos,
                            is_primary_key: def.is_primary_key,
                            is_unique: def.is_unique,
                            check_expr: def.check_expr,
                        });
                    }
                    AlterTableAction::DropColumn(column_name) => {
                        let original_len = schema_ref.columns.len();
                        schema_ref
                            .columns
                            .retain(|col| !col.name.eq_ignore_ascii_case(&column_name));
                        if schema_ref.columns.len() == original_len {
                            return Err(dql_err!(
                                ErrorCode::NotFound,
                                "catalog::alter_table",
                                "column {} not found",
                                column_name
                            ));
                        }
                        for (idx, col) in schema_ref.columns.iter_mut().enumerate() {
                            col.ordinal_pos = idx as u16 + 1;
                        }
                    }
                    AlterTableAction::RenameColumn { old_name, new_name } => {
                        if schema_ref
                            .columns
                            .iter()
                            .any(|col| col.name.eq_ignore_ascii_case(&new_name))
                        {
                            return Err(dql_err!(
                                ErrorCode::DuplicateObject,
                                "catalog::alter_table",
                                "column {} already exists",
                                new_name
                            ));
                        }
                        let column = schema_ref
                            .columns
                            .iter_mut()
                            .find(|col| col.name.eq_ignore_ascii_case(&old_name))
                            .ok_or_else(|| {
                                dql_err!(
                                    ErrorCode::NotFound,
                                    "catalog::alter_table",
                                    "column {} not found",
                                    old_name
                                )
                            })?;
                        column.name = new_name;
                    }
                    AlterTableAction::RenameTable(_) => unreachable!(),
                }
                schema_ref.schema_version += 1;
                Ok(())
            }
            CatalogOp::UpdateRowCount { table_id, delta } => {
                self.adjust_row_count(table_id, delta);
                Ok(())
            }
        }
    }

    fn create_table_direct(
        &mut self,
        schema: &str,
        table: &str,
        columns: Vec<ColumnSchema>,
    ) -> DqlResult<u32> {
        let table_id = self.next_table_id;
        self.next_table_id += 1;
        let pk_cols = columns
            .iter()
            .filter(|c| c.is_primary_key)
            .map(|c| c.column_id)
            .collect();
        self.apply(CatalogOp::CreateTable(TableSchema {
            table_id,
            schema_name: schema.to_string(),
            name: table.to_string(),
            created_at: 0,
            storage_format: "heap".to_string(),
            row_count_estimate: 0,
            schema_version: 1,
            columns,
            pages: Vec::new(),
            primary_key_columns: pk_cols,
            foreign_keys: Vec::new(),
            stats: TableStats::default(),
        }))?;
        Ok(table_id)
    }
}

impl CatalogTxn {
    pub fn create_table(
        &mut self,
        catalog: &Catalog,
        schema_name: &str,
        table_name: &str,
        columns: Vec<ColumnSchema>,
    ) -> DqlResult<u32> {
        let pk_cols: Vec<u32> = columns
            .iter()
            .filter(|c| c.is_primary_key)
            .map(|c| c.column_id)
            .collect();
        self.create_table_with_constraints(
            catalog,
            schema_name,
            table_name,
            columns,
            pk_cols,
            Vec::new(),
        )
    }

    pub fn create_table_with_constraints(
        &mut self,
        catalog: &Catalog,
        schema_name: &str,
        table_name: &str,
        columns: Vec<ColumnSchema>,
        primary_key_columns: Vec<u32>,
        foreign_keys: Vec<ForeignKeySchema>,
    ) -> DqlResult<u32> {
        if columns.is_empty() {
            return Err(dql_err!(
                ErrorCode::SchemaError,
                "catalog_txn::create_table",
                "table must define at least one column"
            ));
        }
        if catalog.lookup_table(schema_name, table_name).is_some() {
            return Err(dql_err!(
                ErrorCode::DuplicateObject,
                "catalog_txn::create_table",
                "table {}.{} already exists",
                schema_name,
                table_name
            ));
        }
        let mut seen = HashSet::new();
        for column in &columns {
            if !seen.insert(column.name.to_ascii_lowercase()) {
                return Err(dql_err!(
                    ErrorCode::DuplicateObject,
                    "catalog_txn::create_table",
                    "duplicate column {}",
                    column.name
                ));
            }
        }
        let table_id = catalog.next_table_id
            + self
                .staged
                .iter()
                .filter(|op| matches!(op, CatalogOp::CreateTable(_)))
                .count() as u32;
        self.staged.push(CatalogOp::CreateTable(TableSchema {
            table_id,
            schema_name: schema_name.to_ascii_lowercase(),
            name: table_name.to_ascii_lowercase(),
            created_at: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_micros() as u64)
                .unwrap_or(0),
            storage_format: "heap".to_string(),
            row_count_estimate: 0,
            schema_version: 1,
            columns,
            pages: Vec::new(),
            primary_key_columns,
            foreign_keys,
            stats: TableStats::default(),
        }));
        Ok(table_id)
    }

    pub fn drop_table(&mut self, schema_name: &str, table_name: &str) {
        self.staged.push(CatalogOp::DropTable {
            schema: schema_name.to_string(),
            table: table_name.to_string(),
        });
    }

    pub fn create_index(
        &mut self,
        catalog: &Catalog,
        index_name: &str,
        table_id: u32,
        column_names: &[String],
        is_unique: bool,
        is_primary: bool,
    ) -> DqlResult<u32> {
        let pending_table = self.staged.iter().find_map(|op| match op {
            CatalogOp::CreateTable(table) if table.table_id == table_id => Some(table.clone()),
            _ => None,
        });
        let owned_table;
        let table = if let Some(table) = pending_table {
            owned_table = table;
            &owned_table
        } else {
            catalog.lookup_table_by_id(table_id).ok_or_else(|| {
                dql_err!(
                    ErrorCode::NotFound,
                    "catalog_txn::create_index",
                    "table id {} not found",
                    table_id
                )
            })?
        };
        let mut column_ids = Vec::with_capacity(column_names.len());
        for name in column_names {
            let column = table
                .columns
                .iter()
                .find(|column| column.name.eq_ignore_ascii_case(name))
                .ok_or_else(|| {
                    dql_err!(
                        ErrorCode::NotFound,
                        "catalog_txn::create_index",
                        "column {} not found on {}.{}",
                        name,
                        table.schema_name,
                        table.name
                    )
                })?;
            column_ids.push(column.column_id);
        }
        let index_id = catalog.next_index_id
            + self
                .staged
                .iter()
                .filter(|op| matches!(op, CatalogOp::CreateIndex(_)))
                .count() as u32;
        self.staged.push(CatalogOp::CreateIndex(IndexSchema {
            index_id,
            table_id,
            name: index_name.to_ascii_lowercase(),
            index_type: "btree".to_string(),
            is_unique,
            is_primary,
            column_ids,
        }));
        Ok(index_id)
    }

    pub fn drop_index(&mut self, name: &str) {
        self.staged.push(CatalogOp::DropIndex {
            name: name.to_string(),
        });
    }

    pub fn alter_table(&mut self, schema_name: &str, table_name: &str, action: AlterTableAction) {
        self.staged.push(CatalogOp::AlterTable {
            schema: schema_name.to_string(),
            table: table_name.to_string(),
            action,
        });
    }

    pub fn update_row_count(&mut self, table_id: u32, delta: i64) {
        self.staged
            .push(CatalogOp::UpdateRowCount { table_id, delta });
    }
}

fn encode_str(s: &str, out: &mut Vec<u8>) {
    out.extend_from_slice(&(s.len() as u32).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn read_u8(bytes: &[u8], cursor: &mut usize) -> DqlResult<u8> {
    if *cursor >= bytes.len() {
        return Err(dql_err!(
            ErrorCode::CatalogError,
            "catalog::decode",
            "truncated u8"
        ));
    }
    let v = bytes[*cursor];
    *cursor += 1;
    Ok(v)
}

fn read_u16(bytes: &[u8], cursor: &mut usize) -> DqlResult<u16> {
    if *cursor + 2 > bytes.len() {
        return Err(dql_err!(
            ErrorCode::CatalogError,
            "catalog::decode",
            "truncated u16"
        ));
    }
    let v = u16::from_le_bytes([bytes[*cursor], bytes[*cursor + 1]]);
    *cursor += 2;
    Ok(v)
}

fn read_u32(bytes: &[u8], cursor: &mut usize) -> DqlResult<u32> {
    if *cursor + 4 > bytes.len() {
        return Err(dql_err!(
            ErrorCode::CatalogError,
            "catalog::decode",
            "truncated u32"
        ));
    }
    let v = u32::from_le_bytes([
        bytes[*cursor],
        bytes[*cursor + 1],
        bytes[*cursor + 2],
        bytes[*cursor + 3],
    ]);
    *cursor += 4;
    Ok(v)
}

fn read_u64(bytes: &[u8], cursor: &mut usize) -> DqlResult<u64> {
    if *cursor + 8 > bytes.len() {
        return Err(dql_err!(
            ErrorCode::CatalogError,
            "catalog::decode",
            "truncated u64"
        ));
    }
    let v = u64::from_le_bytes([
        bytes[*cursor],
        bytes[*cursor + 1],
        bytes[*cursor + 2],
        bytes[*cursor + 3],
        bytes[*cursor + 4],
        bytes[*cursor + 5],
        bytes[*cursor + 6],
        bytes[*cursor + 7],
    ]);
    *cursor += 8;
    Ok(v)
}

fn read_str(bytes: &[u8], cursor: &mut usize) -> DqlResult<String> {
    let len = read_u32(bytes, cursor)? as usize;
    if *cursor + len > bytes.len() {
        return Err(dql_err!(
            ErrorCode::CatalogError,
            "catalog::decode",
            "truncated str"
        ));
    }
    let s = std::str::from_utf8(&bytes[*cursor..*cursor + len])
        .map_err(|_| dql_err!(ErrorCode::CatalogError, "catalog::decode", "invalid utf8"))?
        .to_string();
    *cursor += len;
    Ok(s)
}

fn system_tables() -> Vec<(&'static str, &'static str, Vec<ColumnSchema>)> {
    vec![
        (
            "dql_catalog",
            "dql_tables",
            vec![
                system_column(1, "table_id", DataType::Int32, false),
                system_column(2, "schema", DataType::Text, false),
                system_column(3, "name", DataType::Text, false),
                system_column(4, "created_at", DataType::Timestamp, false),
                system_column(5, "storage_format", DataType::Text, false),
                system_column(6, "row_count_estimate", DataType::Int64, false),
            ],
        ),
        (
            "dql_catalog",
            "dql_columns",
            vec![
                system_column(1, "table_id", DataType::Int32, false),
                system_column(2, "column_id", DataType::Int32, false),
                system_column(3, "name", DataType::Text, false),
                system_column(4, "data_type", DataType::Text, false),
                system_column(5, "nullable", DataType::Bool, false),
                system_column(6, "default_value", DataType::Text, true),
                system_column(7, "ordinal_pos", DataType::Int16, false),
            ],
        ),
        (
            "dql_catalog",
            "dql_indexes",
            vec![
                system_column(1, "index_id", DataType::Int32, false),
                system_column(2, "table_id", DataType::Int32, false),
                system_column(3, "name", DataType::Text, false),
                system_column(4, "index_type", DataType::Text, false),
                system_column(5, "is_unique", DataType::Bool, false),
                system_column(6, "is_primary", DataType::Bool, false),
                system_column(7, "column_ids", DataType::Text, false),
            ],
        ),
    ]
}

fn system_column(column_id: u32, name: &str, data_type: DataType, nullable: bool) -> ColumnSchema {
    ColumnSchema {
        column_id,
        name: name.to_string(),
        data_type,
        nullable,
        default_value: None,
        ordinal_pos: column_id as u16,
        is_primary_key: false,
        is_unique: false,
        check_expr: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn catalog_persistence_and_index_lookup_by_table_id() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("dappsql_cat_{}.bin", stamp));

        let mut catalog = Catalog::bootstrap();
        let mut txn = catalog.begin();
        let tid = txn
            .create_table(
                &catalog,
                "public",
                "users",
                vec![
                    ColumnSchema {
                        column_id: 1,
                        name: "id".to_string(),
                        data_type: DataType::Int32,
                        nullable: false,
                        default_value: None,
                        ordinal_pos: 1,
                        is_primary_key: true,
                        is_unique: true,
                        check_expr: None,
                    },
                    ColumnSchema {
                        column_id: 2,
                        name: "email".to_string(),
                        data_type: DataType::Text,
                        nullable: false,
                        default_value: None,
                        ordinal_pos: 2,
                        is_primary_key: false,
                        is_unique: true,
                        check_expr: None,
                    },
                ],
            )
            .unwrap();
        txn.create_index(
            &catalog,
            "idx_custom_email",
            tid,
            &["email".to_string()],
            true,
            false,
        )
        .unwrap();
        catalog.commit(txn).unwrap();
        catalog.register_table_page(tid, 1);
        catalog.save_to_file(&path).unwrap();

        let reloaded = Catalog::load_from_file(&path).unwrap();
        let tbl = reloaded.lookup_table("public", "users").unwrap();
        assert_eq!(tbl.pages, vec![1]);
        let indexes = reloaded.indexes_for_table(tbl.table_id);
        assert_eq!(indexes.len(), 1);
        assert_eq!(indexes[0].name, "idx_custom_email");

        let _ = std::fs::remove_file(path);
    }
}
