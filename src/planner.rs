use std::collections::HashSet;

use crate::{
    catalog::{Catalog, IndexSchema, TableSchema},
    dql_err,
    error::{DqlResult, ErrorCode},
    sql::ast::*,
    types::{DataType, ScalarValue},
};

#[derive(Debug, Clone, PartialEq)]
pub struct TypedExpr {
    pub expr: Expr,
    pub data_type: DataType,
    pub nullable: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub enum AggregateFunction {
    Count,
    Sum,
    Avg,
    Min,
    Max,
}

#[derive(Debug, Clone, PartialEq)]
pub enum LogicalPlan {
    Scan(LogicalScan),
    Filter {
        input: Box<LogicalPlan>,
        predicate: TypedExpr,
    },
    Projection {
        input: Box<LogicalPlan>,
        expressions: Vec<TypedExpr>,
    },
    Join {
        left: Box<LogicalPlan>,
        right: Box<LogicalPlan>,
        join_type: JoinType,
        condition: Option<TypedExpr>,
    },
    Aggregate {
        input: Box<LogicalPlan>,
        group_keys: Vec<TypedExpr>,
        aggregates: Vec<(AggregateFunction, TypedExpr)>,
    },
    Sort {
        input: Box<LogicalPlan>,
        items: Vec<OrderItem>,
    },
    Limit {
        input: Box<LogicalPlan>,
        clause: LimitClause,
    },
    CreateTable(CreateTableStmt),
    DropTable(DropTableStmt),
    AlterTable(AlterTableStmt),
    CreateIndex(CreateIndexStmt),
    DropIndex(DropIndexStmt),
    Insert(InsertStmt),
    Update(UpdateStmt),
    Delete(DeleteStmt),
    Begin(BeginStmt),
    Commit(CommitStmt),
    Rollback(RollbackStmt),
    Savepoint(SavepointStmt),
}

#[derive(Debug, Clone, PartialEq)]
pub struct LogicalScan {
    pub table_id: u32,
    pub schema_name: String,
    pub table_name: String,
    pub alias: String,
    pub columns: Vec<BoundColumn>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoundColumn {
    pub table_alias: String,
    pub column_name: String,
    pub data_type: DataType,
    pub nullable: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub enum PhysicalPlan {
    SeqScan {
        table_id: u32,
        alias: String,
        estimated_rows: u64,
        cost: u64,
        predicate: Option<TypedExpr>,
    },
    IndexScan {
        index_name: String,
        table_id: u32,
        alias: String,
        estimated_rows: u64,
        cost: u64,
        predicate: TypedExpr,
    },
    Filter {
        input: Box<PhysicalPlan>,
        predicate: TypedExpr,
        estimated_rows: u64,
        cost: u64,
    },
    Project {
        input: Box<PhysicalPlan>,
        expressions: Vec<TypedExpr>,
        estimated_rows: u64,
        cost: u64,
    },
    NestedLoopJoin {
        outer: Box<PhysicalPlan>,
        inner: Box<PhysicalPlan>,
        condition: Option<TypedExpr>,
        estimated_rows: u64,
        cost: u64,
        reason: String,
    },
    HashJoin {
        build: Box<PhysicalPlan>,
        probe: Box<PhysicalPlan>,
        condition: TypedExpr,
        estimated_rows: u64,
        cost: u64,
        reason: String,
    },
    HashAggregate {
        input: Box<PhysicalPlan>,
        group_keys: Vec<TypedExpr>,
        aggregates: Vec<(AggregateFunction, TypedExpr)>,
        estimated_rows: u64,
        cost: u64,
    },
    Sort {
        input: Box<PhysicalPlan>,
        items: Vec<OrderItem>,
        estimated_rows: u64,
        cost: u64,
    },
    Limit {
        input: Box<PhysicalPlan>,
        clause: LimitClause,
        estimated_rows: u64,
        cost: u64,
    },
}

pub struct SemanticAnalyzer<'a> {
    catalog: &'a Catalog,
}

pub struct RuleBasedPlanner<'a> {
    catalog: &'a Catalog,
}

#[derive(Debug, Clone)]
struct ScopeEntry {
    table_alias: String,
    table_name: String,
    columns: Vec<BoundColumn>,
}

impl<'a> SemanticAnalyzer<'a> {
    pub fn new(catalog: &'a Catalog) -> Self {
        Self { catalog }
    }

    pub fn analyze_statement(&self, statement: &Statement) -> DqlResult<LogicalPlan> {
        match statement {
            Statement::Select(select) => self.analyze_select(select),
            Statement::CreateTable(stmt) => Ok(LogicalPlan::CreateTable(stmt.clone())),
            Statement::DropTable(stmt) => Ok(LogicalPlan::DropTable(stmt.clone())),
            Statement::AlterTable(stmt) => Ok(LogicalPlan::AlterTable(stmt.clone())),
            Statement::CreateIndex(stmt) => Ok(LogicalPlan::CreateIndex(stmt.clone())),
            Statement::DropIndex(stmt) => Ok(LogicalPlan::DropIndex(stmt.clone())),
            Statement::Insert(stmt) => self.analyze_insert(stmt),
            Statement::Update(stmt) => self.analyze_update(stmt),
            Statement::Delete(stmt) => self.analyze_delete(stmt),
            Statement::Begin(stmt) => Ok(LogicalPlan::Begin(stmt.clone())),
            Statement::Commit(stmt) => Ok(LogicalPlan::Commit(stmt.clone())),
            Statement::Rollback(stmt) => Ok(LogicalPlan::Rollback(stmt.clone())),
            Statement::Savepoint(stmt) => Ok(LogicalPlan::Savepoint(stmt.clone())),
        }
    }

    fn analyze_select(&self, select: &SelectStmt) -> DqlResult<LogicalPlan> {
        let scope = self.build_scope(&select.from)?;
        let mut plan = LogicalPlan::Scan(self.scan_for_table(&scope[0]));
        for entry in scope.iter().skip(1) {
            plan = LogicalPlan::Join {
                left: Box::new(plan),
                right: Box::new(LogicalPlan::Scan(self.scan_for_table(entry))),
                join_type: select.from.joins[scope
                    .iter()
                    .position(|candidate| candidate.table_alias == entry.table_alias)
                    .unwrap()
                    - 1]
                .join_type,
                condition: select.from.joins[scope
                    .iter()
                    .position(|candidate| candidate.table_alias == entry.table_alias)
                    .unwrap()
                    - 1]
                .condition
                .as_ref()
                .map(|expr| self.type_expr(expr, &scope))
                .transpose()?,
            };
        }
        if let Some(where_clause) = &select.where_clause {
            let predicate = self.type_expr(&where_clause.predicate, &scope)?;
            if predicate.data_type != DataType::Bool {
                return Err(dql_err!(
                    ErrorCode::TypeError,
                    "semantic::where",
                    "WHERE predicate must be boolean"
                ));
            }
            plan = LogicalPlan::Filter {
                input: Box::new(plan),
                predicate,
            };
        }
        if let Some(group_by) = &select.group_by {
            let mut group_keys = Vec::new();
            for expr in &group_by.expressions {
                group_keys.push(self.type_expr(expr, &scope)?);
            }
            let aggregates = select
                .projection
                .iter()
                .filter_map(|item| match item {
                    SelectItem::Expr { expr, .. } => extract_aggregate(expr).ok(),
                    SelectItem::Wildcard => None,
                })
                .collect::<Vec<_>>();
            plan = LogicalPlan::Aggregate {
                input: Box::new(plan),
                group_keys,
                aggregates,
            };
        }
        if let Some(having) = &select.having {
            let predicate = self.type_expr(&having.predicate, &scope)?;
            plan = LogicalPlan::Filter {
                input: Box::new(plan),
                predicate,
            };
        }
        let expressions = self.projection_exprs(select, &scope)?;
        plan = LogicalPlan::Projection {
            input: Box::new(plan),
            expressions,
        };
        if let Some(order_by) = &select.order_by {
            plan = LogicalPlan::Sort {
                input: Box::new(plan),
                items: order_by.items.clone(),
            };
        }
        if let Some(limit) = &select.limit {
            plan = LogicalPlan::Limit {
                input: Box::new(plan),
                clause: limit.clone(),
            };
        }
        Ok(plan)
    }

    fn analyze_insert(&self, stmt: &InsertStmt) -> DqlResult<LogicalPlan> {
        let table = self.lookup_table(&stmt.table)?;
        if !stmt.columns.is_empty()
            && stmt.columns.len() != stmt.values.first().map(|row| row.len()).unwrap_or(0)
        {
            return Err(dql_err!(
                ErrorCode::SchemaError,
                "semantic::insert",
                "column/value count mismatch"
            ));
        }
        for row in &stmt.values {
            if !stmt.columns.is_empty() && row.len() != stmt.columns.len() {
                return Err(dql_err!(
                    ErrorCode::SchemaError,
                    "semantic::insert",
                    "column/value count mismatch"
                ));
            }
        }
        if stmt.columns.is_empty() {
            for row in &stmt.values {
                if row.len() != table.columns.len() {
                    return Err(dql_err!(
                        ErrorCode::SchemaError,
                        "semantic::insert",
                        "row width does not match table schema"
                    ));
                }
            }
        }
        Ok(LogicalPlan::Insert(stmt.clone()))
    }

    fn analyze_update(&self, stmt: &UpdateStmt) -> DqlResult<LogicalPlan> {
        let table = self.lookup_table(&stmt.table)?;
        let scope = vec![scope_entry_for_table(table, None)];
        let known: HashSet<_> = table
            .columns
            .iter()
            .map(|column| column.name.clone())
            .collect();
        for assignment in &stmt.assignments {
            if !known.contains(&assignment.column) {
                return Err(dql_err!(
                    ErrorCode::NotFound,
                    "semantic::update",
                    "unknown column {}",
                    assignment.column
                ));
            }
            self.type_expr(&assignment.value, &scope)?;
        }
        if let Some(where_clause) = &stmt.where_clause {
            self.type_expr(&where_clause.predicate, &scope)?;
        }
        Ok(LogicalPlan::Update(stmt.clone()))
    }

    fn analyze_delete(&self, stmt: &DeleteStmt) -> DqlResult<LogicalPlan> {
        let table = self.lookup_table(&stmt.table)?;
        let scope = vec![scope_entry_for_table(table, None)];
        if let Some(where_clause) = &stmt.where_clause {
            self.type_expr(&where_clause.predicate, &scope)?;
        }
        Ok(LogicalPlan::Delete(stmt.clone()))
    }

    fn build_scope(&self, from: &FromClause) -> DqlResult<Vec<ScopeEntry>> {
        let mut scope = Vec::new();
        let table = self.lookup_table(&from.base.name)?;
        scope.push(scope_entry_for_table(table, from.base.alias.clone()));
        for join in &from.joins {
            let table = self.lookup_table(&join.table.name)?;
            scope.push(scope_entry_for_table(table, join.table.alias.clone()));
        }
        Ok(scope)
    }

    fn scan_for_table(&self, entry: &ScopeEntry) -> LogicalScan {
        let table = self
            .catalog
            .lookup_table(
                &entry.table_name.split('.').next().unwrap_or("public"),
                &entry.table_name,
            )
            .unwrap_or_else(|| {
                self.catalog
                    .lookup_table("public", &entry.table_name)
                    .expect("scope table exists")
            });
        LogicalScan {
            table_id: table.table_id,
            schema_name: table.schema_name.clone(),
            table_name: table.name.clone(),
            alias: entry.table_alias.clone(),
            columns: entry.columns.clone(),
        }
    }

    fn lookup_table(&self, name: &ObjectName) -> DqlResult<&TableSchema> {
        let (schema, table) = name.schema_and_name();
        self.catalog.lookup_table(&schema, &table).ok_or_else(|| {
            dql_err!(
                ErrorCode::NotFound,
                "semantic::lookup_table",
                "table {}.{} not found",
                schema,
                table
            )
        })
    }

    fn projection_exprs(
        &self,
        select: &SelectStmt,
        scope: &[ScopeEntry],
    ) -> DqlResult<Vec<TypedExpr>> {
        let mut expressions = Vec::new();
        for item in &select.projection {
            match item {
                SelectItem::Wildcard => {
                    for entry in scope {
                        for column in &entry.columns {
                            expressions.push(TypedExpr {
                                expr: Expr::ColumnRef(ColumnRefExpr {
                                    node_type: AstNodeType::ColumnRef,
                                    location: select.location,
                                    parts: vec![
                                        column.table_alias.clone(),
                                        column.column_name.clone(),
                                    ],
                                }),
                                data_type: column.data_type.clone(),
                                nullable: column.nullable,
                            });
                        }
                    }
                }
                SelectItem::Expr { expr, .. } => expressions.push(self.type_expr(expr, scope)?),
            }
        }
        Ok(expressions)
    }

    fn type_expr(&self, expr: &Expr, scope: &[ScopeEntry]) -> DqlResult<TypedExpr> {
        match expr {
            Expr::Literal(literal) => Ok(TypedExpr {
                expr: expr.clone(),
                data_type: literal.value.data_type().unwrap_or(DataType::Text),
                nullable: literal.value.is_null(),
            }),
            Expr::ColumnRef(column_ref) => {
                let candidates = resolve_column(scope, &column_ref.parts)?;
                if candidates.len() > 1 {
                    return Err(dql_err!(
                        ErrorCode::SchemaError,
                        "semantic::column_ref",
                        "ambiguous column reference {}",
                        column_ref.parts.join(".")
                    ));
                }
                let column = candidates.first().ok_or_else(|| {
                    dql_err!(
                        ErrorCode::NotFound,
                        "semantic::column_ref",
                        "unknown column {}",
                        column_ref.parts.join(".")
                    )
                })?;
                Ok(TypedExpr {
                    expr: expr.clone(),
                    data_type: column.data_type.clone(),
                    nullable: column.nullable,
                })
            }
            Expr::Unary(unary) => {
                let inner = self.type_expr(&unary.expr, scope)?;
                match unary.op {
                    UnaryOperator::Not => ensure_type(&inner, &DataType::Bool)?,
                    UnaryOperator::Plus | UnaryOperator::Minus => {
                        if !inner.data_type.is_numeric() {
                            return Err(dql_err!(
                                ErrorCode::TypeError,
                                "semantic::unary",
                                "unary numeric operator requires numeric input"
                            ));
                        }
                    }
                }
                Ok(TypedExpr {
                    expr: expr.clone(),
                    data_type: inner.data_type,
                    nullable: inner.nullable,
                })
            }
            Expr::Binary(binary) => {
                let left = self.type_expr(&binary.left, scope)?;
                let right = self.type_expr(&binary.right, scope)?;
                let data_type = match binary.op {
                    BinaryOperator::Add
                    | BinaryOperator::Sub
                    | BinaryOperator::Mul
                    | BinaryOperator::Div
                    | BinaryOperator::Mod => {
                        if !(left.data_type.is_numeric() && right.data_type.is_numeric()) {
                            return Err(dql_err!(
                                ErrorCode::TypeError,
                                "semantic::binary",
                                "arithmetic requires numeric operands"
                            ));
                        }
                        promote_numeric(&left.data_type, &right.data_type)
                    }
                    BinaryOperator::Concat => DataType::Text,
                    BinaryOperator::And
                    | BinaryOperator::Or
                    | BinaryOperator::Eq
                    | BinaryOperator::NotEq
                    | BinaryOperator::Lt
                    | BinaryOperator::Lte
                    | BinaryOperator::Gt
                    | BinaryOperator::Gte
                    | BinaryOperator::Like
                    | BinaryOperator::Is
                    | BinaryOperator::IsNot => DataType::Bool,
                };
                Ok(TypedExpr {
                    expr: expr.clone(),
                    data_type,
                    nullable: left.nullable || right.nullable,
                })
            }
            Expr::FuncCall(call) => {
                let name = call.name.to_ascii_uppercase();
                let typed_args = call
                    .args
                    .iter()
                    .map(|arg| self.type_expr(arg, scope))
                    .collect::<DqlResult<Vec<_>>>()?;
                let data_type = match name.as_str() {
                    "COUNT" => DataType::Int64,
                    "SUM" | "AVG" | "MIN" | "MAX" => typed_args
                        .first()
                        .map(|expr| expr.data_type.clone())
                        .unwrap_or(DataType::Int64),
                    "LENGTH" => DataType::Int64,
                    "UPPER" | "LOWER" | "SUBSTR" | "TRIM" => DataType::Text,
                    "NOW" => DataType::Timestamp,
                    "EXTRACT" => DataType::Int64,
                    _ => {
                        return Err(dql_err!(
                            ErrorCode::Unsupported,
                            "semantic::func",
                            "unsupported function {}",
                            call.name
                        ));
                    }
                };
                Ok(TypedExpr {
                    expr: expr.clone(),
                    data_type,
                    nullable: false,
                })
            }
            Expr::Subquery(_) => Ok(TypedExpr {
                expr: expr.clone(),
                data_type: DataType::Bool,
                nullable: false,
            }),
            Expr::Cast(cast) => Ok(TypedExpr {
                expr: expr.clone(),
                data_type: cast.data_type.clone(),
                nullable: true,
            }),
            Expr::Between(between) => {
                self.type_expr(&between.expr, scope)?;
                self.type_expr(&between.low, scope)?;
                self.type_expr(&between.high, scope)?;
                Ok(TypedExpr {
                    expr: expr.clone(),
                    data_type: DataType::Bool,
                    nullable: false,
                })
            }
            Expr::InList(in_list) => {
                self.type_expr(&in_list.expr, scope)?;
                match &in_list.source {
                    InListSource::ExprList(list) => {
                        for candidate in list {
                            self.type_expr(candidate, scope)?;
                        }
                    }
                    InListSource::Subquery(_) => {}
                }
                Ok(TypedExpr {
                    expr: expr.clone(),
                    data_type: DataType::Bool,
                    nullable: false,
                })
            }
        }
    }
}

impl<'a> RuleBasedPlanner<'a> {
    pub fn new(catalog: &'a Catalog) -> Self {
        Self { catalog }
    }

    pub fn plan(&self, logical: &LogicalPlan) -> DqlResult<PhysicalPlan> {
        match logical {
            LogicalPlan::Scan(scan) => Ok(self.plan_scan(scan, None)?),
            LogicalPlan::Filter { input, predicate } => match input.as_ref() {
                LogicalPlan::Scan(scan) => self.plan_scan(scan, Some(predicate.clone())),
                _ => {
                    let child = self.plan(input)?;
                    let rows = estimated_rows(&child) / 2;
                    let cost = estimated_cost(&child) + rows;
                    Ok(PhysicalPlan::Filter {
                        input: Box::new(child),
                        predicate: predicate.clone(),
                        estimated_rows: rows,
                        cost,
                    })
                }
            },
            LogicalPlan::Projection { input, expressions } => {
                let child = self.plan(input)?;
                let rows = estimated_rows(&child);
                let cost = estimated_cost(&child);
                Ok(PhysicalPlan::Project {
                    input: Box::new(child),
                    expressions: expressions.clone(),
                    estimated_rows: rows,
                    cost,
                })
            }
            LogicalPlan::Join {
                left,
                right,
                condition,
                ..
            } => {
                let left_plan = self.plan(left)?;
                let right_plan = self.plan(right)?;
                let left_rows = estimated_rows(&left_plan);
                let right_rows = estimated_rows(&right_plan);
                let estimated_rows = (left_rows.max(1) * right_rows.max(1)) / 10;
                if let Some(condition) = condition.clone() {
                    if is_equality_join(&condition.expr) {
                        let cost = estimated_cost(&left_plan)
                            + estimated_cost(&right_plan)
                            + left_rows
                            + right_rows;
                        return Ok(PhysicalPlan::HashJoin {
                            build: Box::new(if left_rows <= right_rows {
                                left_plan.clone()
                            } else {
                                right_plan.clone()
                            }),
                            probe: Box::new(if left_rows <= right_rows {
                                right_plan.clone()
                            } else {
                                left_plan.clone()
                            }),
                            condition,
                            estimated_rows,
                            cost,
                            reason: "equality join allows hash build on smaller input".to_string(),
                        });
                    }
                }
                let cost = estimated_cost(&left_plan)
                    + estimated_cost(&right_plan)
                    + left_rows * right_rows;
                Ok(PhysicalPlan::NestedLoopJoin {
                    outer: Box::new(if left_rows <= right_rows {
                        left_plan.clone()
                    } else {
                        right_plan.clone()
                    }),
                    inner: Box::new(if left_rows <= right_rows {
                        right_plan.clone()
                    } else {
                        left_plan.clone()
                    }),
                    condition: condition.clone(),
                    estimated_rows,
                    cost,
                    reason: "fallback join because predicate is not hashable".to_string(),
                })
            }
            LogicalPlan::Aggregate {
                input,
                group_keys,
                aggregates,
            } => {
                let child = self.plan(input)?;
                let rows = (estimated_rows(&child) / 4).max(1);
                let cost = estimated_cost(&child) + estimated_rows(&child);
                Ok(PhysicalPlan::HashAggregate {
                    input: Box::new(child),
                    group_keys: group_keys.clone(),
                    aggregates: aggregates.clone(),
                    estimated_rows: rows,
                    cost,
                })
            }
            LogicalPlan::Sort { input, items } => {
                let child = self.plan(input)?;
                let rows = estimated_rows(&child);
                let sort_rows = rows.max(1);
                let cost =
                    estimated_cost(&child) + rows.saturating_mul(sort_rows.ilog2() as u64 + 1);
                Ok(PhysicalPlan::Sort {
                    input: Box::new(child),
                    items: items.clone(),
                    estimated_rows: rows,
                    cost,
                })
            }
            LogicalPlan::Limit { input, clause } => {
                let child = self.plan(input)?;
                let rows = clause.limit.unwrap_or(estimated_rows(&child) as usize) as u64;
                Ok(PhysicalPlan::Limit {
                    input: Box::new(child.clone()),
                    clause: clause.clone(),
                    estimated_rows: rows,
                    cost: estimated_cost(&child),
                })
            }
            _ => Err(dql_err!(
                ErrorCode::Unsupported,
                "planner::plan",
                "physical planning is implemented for SELECT trees only"
            )),
        }
    }

    pub fn explain(&self, plan: &PhysicalPlan) -> String {
        let mut out = String::new();
        explain_plan(plan, 0, &mut out);
        out
    }

    fn plan_scan(
        &self,
        scan: &LogicalScan,
        predicate: Option<TypedExpr>,
    ) -> DqlResult<PhysicalPlan> {
        let table = self
            .catalog
            .lookup_table_by_id(scan.table_id)
            .ok_or_else(|| {
                dql_err!(
                    ErrorCode::NotFound,
                    "planner::scan",
                    "table id {} not found",
                    scan.table_id
                )
            })?;
        let base_rows = table.row_count_estimate.max(1);
        if let Some(predicate) = predicate {
            if let Some(index) = self.find_usable_index(table, &predicate) {
                let estimated_rows = (base_rows as f64 * 0.10) as u64 + 1;
                let cost = (base_rows as f64 * 0.15) as u64 + 1;
                return Ok(PhysicalPlan::IndexScan {
                    index_name: index.name.clone(),
                    table_id: scan.table_id,
                    alias: scan.alias.clone(),
                    estimated_rows,
                    cost,
                    predicate,
                });
            }
            let estimated_rows = (base_rows as f64 * 0.50) as u64 + 1;
            return Ok(PhysicalPlan::SeqScan {
                table_id: scan.table_id,
                alias: scan.alias.clone(),
                estimated_rows,
                cost: base_rows,
                predicate: Some(predicate),
            });
        }
        Ok(PhysicalPlan::SeqScan {
            table_id: scan.table_id,
            alias: scan.alias.clone(),
            estimated_rows: base_rows,
            cost: base_rows,
            predicate: None,
        })
    }

    fn find_usable_index<'b>(
        &self,
        table: &TableSchema,
        predicate: &TypedExpr,
    ) -> Option<&'b IndexSchema>
    where
        'a: 'b,
    {
        let column_name = simple_predicate_column(&predicate.expr)?;
        self.catalog
            .lookup_table(&table.schema_name, &table.name)
            .and_then(|resolved| {
                resolved
                    .columns
                    .iter()
                    .find(|column| column.name == column_name)
            })
            .and_then(|column| {
                self.catalog
                    .lookup_index(&format!("{}_{}_idx", table.name, column.name))
                    .or_else(|| {
                        self.catalog
                            .user_tables()
                            .flat_map(|_| std::iter::empty::<&IndexSchema>())
                            .next()
                    })
            })
            .or_else(|| self.catalog.lookup_index(&format!("{}_pkey", table.name)))
    }
}

fn estimated_rows(plan: &PhysicalPlan) -> u64 {
    match plan {
        PhysicalPlan::SeqScan { estimated_rows, .. }
        | PhysicalPlan::IndexScan { estimated_rows, .. }
        | PhysicalPlan::Filter { estimated_rows, .. }
        | PhysicalPlan::Project { estimated_rows, .. }
        | PhysicalPlan::NestedLoopJoin { estimated_rows, .. }
        | PhysicalPlan::HashJoin { estimated_rows, .. }
        | PhysicalPlan::HashAggregate { estimated_rows, .. }
        | PhysicalPlan::Sort { estimated_rows, .. }
        | PhysicalPlan::Limit { estimated_rows, .. } => *estimated_rows,
    }
}

fn estimated_cost(plan: &PhysicalPlan) -> u64 {
    match plan {
        PhysicalPlan::SeqScan { cost, .. }
        | PhysicalPlan::IndexScan { cost, .. }
        | PhysicalPlan::Filter { cost, .. }
        | PhysicalPlan::Project { cost, .. }
        | PhysicalPlan::NestedLoopJoin { cost, .. }
        | PhysicalPlan::HashJoin { cost, .. }
        | PhysicalPlan::HashAggregate { cost, .. }
        | PhysicalPlan::Sort { cost, .. }
        | PhysicalPlan::Limit { cost, .. } => *cost,
    }
}

fn explain_plan(plan: &PhysicalPlan, depth: usize, out: &mut String) {
    let indent = "  ".repeat(depth);
    match plan {
        PhysicalPlan::SeqScan {
            table_id,
            alias,
            estimated_rows,
            cost,
            predicate,
        } => {
            out.push_str(&format!(
                "{}SeqScan table_id={} alias={} rows={} cost={} predicate={}\n",
                indent,
                table_id,
                alias,
                estimated_rows,
                cost,
                predicate.is_some()
            ));
        }
        PhysicalPlan::IndexScan {
            index_name,
            table_id,
            alias,
            estimated_rows,
            cost,
            ..
        } => {
            out.push_str(&format!(
                "{}IndexScan index={} table_id={} alias={} rows={} cost={}\n",
                indent, index_name, table_id, alias, estimated_rows, cost
            ));
        }
        PhysicalPlan::Filter {
            input,
            estimated_rows,
            cost,
            ..
        } => {
            out.push_str(&format!(
                "{}Filter rows={} cost={}\n",
                indent, estimated_rows, cost
            ));
            explain_plan(input, depth + 1, out);
        }
        PhysicalPlan::Project {
            input,
            estimated_rows,
            cost,
            ..
        } => {
            out.push_str(&format!(
                "{}Project rows={} cost={}\n",
                indent, estimated_rows, cost
            ));
            explain_plan(input, depth + 1, out);
        }
        PhysicalPlan::NestedLoopJoin {
            outer,
            inner,
            estimated_rows,
            cost,
            reason,
            ..
        } => {
            out.push_str(&format!(
                "{}NestedLoopJoin rows={} cost={} reason={}\n",
                indent, estimated_rows, cost, reason
            ));
            explain_plan(outer, depth + 1, out);
            explain_plan(inner, depth + 1, out);
        }
        PhysicalPlan::HashJoin {
            build,
            probe,
            estimated_rows,
            cost,
            reason,
            ..
        } => {
            out.push_str(&format!(
                "{}HashJoin rows={} cost={} reason={}\n",
                indent, estimated_rows, cost, reason
            ));
            explain_plan(build, depth + 1, out);
            explain_plan(probe, depth + 1, out);
        }
        PhysicalPlan::HashAggregate {
            input,
            estimated_rows,
            cost,
            ..
        } => {
            out.push_str(&format!(
                "{}HashAggregate rows={} cost={}\n",
                indent, estimated_rows, cost
            ));
            explain_plan(input, depth + 1, out);
        }
        PhysicalPlan::Sort {
            input,
            estimated_rows,
            cost,
            ..
        } => {
            out.push_str(&format!(
                "{}Sort rows={} cost={}\n",
                indent, estimated_rows, cost
            ));
            explain_plan(input, depth + 1, out);
        }
        PhysicalPlan::Limit {
            input,
            estimated_rows,
            cost,
            clause,
        } => {
            out.push_str(&format!(
                "{}Limit rows={} cost={} limit={:?} offset={}\n",
                indent, estimated_rows, cost, clause.limit, clause.offset
            ));
            explain_plan(input, depth + 1, out);
        }
    }
}

fn scope_entry_for_table(table: &TableSchema, alias: Option<String>) -> ScopeEntry {
    let table_alias = alias.unwrap_or_else(|| table.name.clone());
    ScopeEntry {
        table_alias: table_alias.clone(),
        table_name: table.name.clone(),
        columns: table
            .columns
            .iter()
            .map(|column| BoundColumn {
                table_alias: table_alias.clone(),
                column_name: column.name.clone(),
                data_type: column.data_type.clone(),
                nullable: column.nullable,
            })
            .collect(),
    }
}

fn resolve_column<'a>(
    scope: &'a [ScopeEntry],
    parts: &[String],
) -> DqlResult<Vec<&'a BoundColumn>> {
    match parts.len() {
        1 => Ok(scope
            .iter()
            .flat_map(|entry| entry.columns.iter())
            .filter(|column| column.column_name == parts[0])
            .collect()),
        2 => {
            let entry = scope
                .iter()
                .find(|entry| entry.table_alias == parts[0] || entry.table_name == parts[0])
                .ok_or_else(|| {
                    dql_err!(
                        ErrorCode::NotFound,
                        "semantic::resolve_column",
                        "unknown table alias {}",
                        parts[0]
                    )
                })?;
            Ok(entry
                .columns
                .iter()
                .filter(|column| column.column_name == parts[1])
                .collect())
        }
        _ => Err(dql_err!(
            ErrorCode::SchemaError,
            "semantic::resolve_column",
            "unsupported column reference depth"
        )),
    }
}

fn ensure_type(expr: &TypedExpr, expected: &DataType) -> DqlResult<()> {
    if &expr.data_type != expected {
        return Err(dql_err!(
            ErrorCode::TypeError,
            "semantic::ensure_type",
            "expected {:?}, got {:?}",
            expected,
            expr.data_type
        ));
    }
    Ok(())
}

fn promote_numeric(left: &DataType, right: &DataType) -> DataType {
    use DataType::*;
    match (left, right) {
        (Float64, _) | (_, Float64) => Float64,
        (Float32, _) | (_, Float32) => Float32,
        (Int64, _) | (_, Int64) => Int64,
        (Int32, _) | (_, Int32) => Int32,
        (Int16, _) | (_, Int16) => Int16,
        _ => Int8,
    }
}

fn extract_aggregate(expr: &Expr) -> Result<(AggregateFunction, TypedExpr), ()> {
    if let Expr::FuncCall(call) = expr {
        let func = match call.name.to_ascii_uppercase().as_str() {
            "COUNT" => AggregateFunction::Count,
            "SUM" => AggregateFunction::Sum,
            "AVG" => AggregateFunction::Avg,
            "MIN" => AggregateFunction::Min,
            "MAX" => AggregateFunction::Max,
            _ => return Err(()),
        };
        let arg = call
            .args
            .first()
            .cloned()
            .unwrap_or(Expr::Literal(LiteralExpr {
                node_type: AstNodeType::Literal,
                location: call.location,
                value: ScalarValue::Int64(1),
            }));
        Ok((
            func,
            TypedExpr {
                expr: arg,
                data_type: DataType::Int64,
                nullable: false,
            },
        ))
    } else {
        Err(())
    }
}

fn is_equality_join(expr: &Expr) -> bool {
    matches!(expr, Expr::Binary(binary) if binary.op == BinaryOperator::Eq)
}

fn simple_predicate_column(expr: &Expr) -> Option<String> {
    match expr {
        Expr::Binary(binary)
            if matches!(
                binary.op,
                BinaryOperator::Eq
                    | BinaryOperator::Lt
                    | BinaryOperator::Lte
                    | BinaryOperator::Gt
                    | BinaryOperator::Gte
            ) =>
        {
            match (&*binary.left, &*binary.right) {
                (Expr::ColumnRef(column), Expr::Literal(_)) => column.parts.last().cloned(),
                (Expr::Literal(_), Expr::ColumnRef(column)) => column.parts.last().cloned(),
                _ => None,
            }
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        catalog::{Catalog, ColumnSchema},
        sql::parser::parse_sql,
    };

    fn catalog() -> Catalog {
        let mut catalog = Catalog::bootstrap();
        let mut txn = catalog.begin();
        txn.create_table(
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
                },
                ColumnSchema {
                    column_id: 2,
                    name: "name".to_string(),
                    data_type: DataType::Text,
                    nullable: false,
                    default_value: None,
                    ordinal_pos: 2,
                    is_primary_key: false,
                    is_unique: false,
                },
            ],
        )
        .unwrap();
        txn.create_table(
            &catalog,
            "public",
            "orders",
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
                },
                ColumnSchema {
                    column_id: 2,
                    name: "user_id".to_string(),
                    data_type: DataType::Int32,
                    nullable: false,
                    default_value: None,
                    ordinal_pos: 2,
                    is_primary_key: false,
                    is_unique: false,
                },
                ColumnSchema {
                    column_id: 3,
                    name: "total".to_string(),
                    data_type: DataType::Float64,
                    nullable: false,
                    default_value: None,
                    ordinal_pos: 3,
                    is_primary_key: false,
                    is_unique: false,
                },
            ],
        )
        .unwrap();
        catalog.commit(txn).unwrap();
        catalog
    }

    #[test]
    fn semantic_analyzer_rejects_ambiguous_columns() {
        let catalog = catalog();
        let sql = "SELECT id FROM users u JOIN orders o ON u.id = o.user_id";
        let parsed = parse_sql(sql).unwrap();
        let err = SemanticAnalyzer::new(&catalog)
            .analyze_statement(&parsed[0])
            .unwrap_err();
        assert_eq!(err.error_code, ErrorCode::SchemaError);
    }

    #[test]
    fn planner_emits_join_plan() {
        let catalog = catalog();
        let sql = "SELECT u.id, o.total FROM users u JOIN orders o ON u.id = o.user_id WHERE o.total > 10 ORDER BY o.total DESC LIMIT 5";
        let parsed = parse_sql(sql).unwrap();
        let logical = SemanticAnalyzer::new(&catalog)
            .analyze_statement(&parsed[0])
            .unwrap();
        let physical = RuleBasedPlanner::new(&catalog).plan(&logical).unwrap();
        let explain = RuleBasedPlanner::new(&catalog).explain(&physical);
        assert!(explain.contains("Join") || explain.contains("HashJoin"));
        assert!(explain.contains("Limit"));
    }
}
