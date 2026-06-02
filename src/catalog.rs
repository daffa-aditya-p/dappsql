use std::collections::{BTreeMap, HashMap, HashSet};

use crate::{
    dql_err,
    error::{DqlResult, ErrorCode},
    sql::ast::{AlterTableAction, Expr},
    types::DataType,
};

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
    tables_by_id: HashMap<u32, (String, String)>,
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
    /// Purpose: create a catalog seeded with the system tables because the
    /// semantic layer depends on them existing even before user objects are created.
    /// Parameters: none.
    /// Returns: a catalog containing `dql_tables`, `dql_columns`, and `dql_indexes`.
    /// Errors: none.
    /// Complexity: O(1) space excluding static metadata.
    /// Thread safety: requires external synchronization for mutation.
    pub fn bootstrap() -> Self {
        let mut catalog = Self {
            next_table_id: 1,
            next_index_id: 1,
            tables_by_name: BTreeMap::new(),
            indexes_by_name: BTreeMap::new(),
            tables_by_id: HashMap::new(),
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
            .get(&(schema.to_string(), name.to_string()))
    }

    pub fn lookup_table_by_id(&self, table_id: u32) -> Option<&TableSchema> {
        self.tables_by_id
            .get(&table_id)
            .and_then(|key| self.tables_by_name.get(key))
    }

    pub fn lookup_index(&self, name: &str) -> Option<&IndexSchema> {
        self.indexes_by_name.get(name)
    }

    pub fn user_tables(&self) -> impl Iterator<Item = &TableSchema> {
        self.tables_by_name
            .values()
            .filter(|table| table.schema_name != "dql_catalog")
    }

    fn apply(&mut self, op: CatalogOp) -> DqlResult<()> {
        match op {
            CatalogOp::CreateTable(table) => {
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
                let key = (schema, table);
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
            CatalogOp::CreateIndex(index) => {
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
                self.indexes_by_name.remove(&name).ok_or_else(|| {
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
                let schema_ref =
                    self.tables_by_name
                        .get_mut(&(schema, table))
                        .ok_or_else(|| {
                            dql_err!(
                                ErrorCode::NotFound,
                                "catalog::alter_table",
                                "table does not exist"
                            )
                        })?;
                match action {
                    AlterTableAction::AddColumn(def) => {
                        if schema_ref.columns.iter().any(|c| c.name == def.name) {
                            return Err(dql_err!(
                                ErrorCode::DuplicateObject,
                                "catalog::alter_table",
                                "column {} already exists",
                                def.name
                            ));
                        }
                        let column_id = schema_ref.columns.len() as u32 + 1;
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
                        });
                    }
                    AlterTableAction::DropColumn(column_name) => {
                        let original_len = schema_ref.columns.len();
                        schema_ref.columns.retain(|col| col.name != column_name);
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
                        if schema_ref.columns.iter().any(|col| col.name == new_name) {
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
                            .find(|col| col.name == old_name)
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
                }
                schema_ref.schema_version += 1;
                Ok(())
            }
            CatalogOp::UpdateRowCount { table_id, delta } => {
                let table = self.lookup_table_by_id(table_id).cloned().ok_or_else(|| {
                    dql_err!(
                        ErrorCode::NotFound,
                        "catalog::update_row_count",
                        "table id {} not found",
                        table_id
                    )
                })?;
                let key = (table.schema_name.clone(), table.name.clone());
                let schema = self
                    .tables_by_name
                    .get_mut(&key)
                    .expect("catalog key exists");
                schema.row_count_estimate =
                    (schema.row_count_estimate as i64 + delta).max(0) as u64;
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
        self.apply(CatalogOp::CreateTable(TableSchema {
            table_id,
            schema_name: schema.to_string(),
            name: table.to_string(),
            created_at: 0,
            storage_format: "heap".to_string(),
            row_count_estimate: 0,
            schema_version: 1,
            columns,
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
            if !seen.insert(column.name.clone()) {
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
            schema_name: schema_name.to_string(),
            name: table_name.to_string(),
            created_at: 0,
            storage_format: "heap".to_string(),
            row_count_estimate: 0,
            schema_version: 1,
            columns,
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
        let mut column_ids = Vec::new();
        for name in column_names {
            let column = table
                .columns
                .iter()
                .find(|column| column.name == *name)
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
            name: index_name.to_string(),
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
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_transaction_commits_atomically() {
        let mut catalog = Catalog::bootstrap();
        let mut txn = catalog.begin();
        let columns = vec![ColumnSchema {
            column_id: 1,
            name: "id".to_string(),
            data_type: DataType::Int32,
            nullable: false,
            default_value: None,
            ordinal_pos: 1,
            is_primary_key: true,
            is_unique: true,
        }];
        let table_id = txn
            .create_table(&catalog, "public", "users", columns)
            .unwrap();
        txn.create_index(
            &catalog,
            "users_pk",
            table_id,
            &["id".to_string()],
            true,
            true,
        )
        .unwrap();
        catalog.commit(txn).unwrap();

        assert!(catalog.lookup_table("public", "users").is_some());
        assert!(catalog.lookup_index("users_pk").is_some());
    }

    #[test]
    fn alter_table_increments_schema_version() {
        let mut catalog = Catalog::bootstrap();
        let mut txn = catalog.begin();
        txn.create_table(
            &catalog,
            "public",
            "items",
            vec![ColumnSchema {
                column_id: 1,
                name: "id".to_string(),
                data_type: DataType::Int32,
                nullable: false,
                default_value: None,
                ordinal_pos: 1,
                is_primary_key: true,
                is_unique: true,
            }],
        )
        .unwrap();
        catalog.commit(txn).unwrap();

        let version_before = catalog
            .lookup_table("public", "items")
            .unwrap()
            .schema_version;
        let mut txn = catalog.begin();
        txn.alter_table(
            "public",
            "items",
            AlterTableAction::AddColumn(crate::sql::ast::ColumnDef {
                node_type: crate::sql::ast::AstNodeType::ColumnDef,
                location: crate::sql::ast::SourceLocation { line: 1, column: 1 },
                name: "name".to_string(),
                data_type: DataType::Text,
                nullable: true,
                default_value: None,
                is_primary_key: false,
                is_unique: false,
            }),
        );
        catalog.commit(txn).unwrap();
        let version_after = catalog
            .lookup_table("public", "items")
            .unwrap()
            .schema_version;
        assert_eq!(version_after, version_before + 1);
    }
}
