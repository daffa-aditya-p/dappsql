use crate::{
    mvcc::IsolationLevel,
    types::{DataType, ScalarValue},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SourceLocation {
    pub line: usize,
    pub column: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AstNodeType {
    CreateTableStmt,
    DropTableStmt,
    AlterTableStmt,
    TruncateTableStmt,
    CreateIndexStmt,
    DropIndexStmt,
    InsertStmt,
    UpdateStmt,
    DeleteStmt,
    SelectStmt,
    ColumnDef,
    FromClause,
    JoinClause,
    WhereClause,
    GroupByClause,
    HavingClause,
    OrderByClause,
    LimitClause,
    BinaryOp,
    UnaryOp,
    ColumnRef,
    Literal,
    FuncCall,
    SubqueryExpr,
    ExistsExpr,
    CastExpr,
    BetweenExpr,
    InListExpr,
    CaseExpr,
    Wildcard,
    Parameter,
    BeginStmt,
    CommitStmt,
    RollbackStmt,
    SavepointStmt,
    ReleaseSavepointStmt,
    ExplainStmt,
    AnalyzeStmt,
    VacuumStmt,
    CheckpointStmt,
    ShowTablesStmt,
    DescribeTableStmt,
    WindowExpr,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Statement {
    CreateTable(CreateTableStmt),
    DropTable(DropTableStmt),
    AlterTable(AlterTableStmt),
    TruncateTable(TruncateTableStmt),
    CreateIndex(CreateIndexStmt),
    DropIndex(DropIndexStmt),
    Insert(InsertStmt),
    Update(UpdateStmt),
    Delete(DeleteStmt),
    Select(Box<SelectStmt>),
    Begin(BeginStmt),
    Commit(CommitStmt),
    Rollback(RollbackStmt),
    Savepoint(SavepointStmt),
    ReleaseSavepoint(ReleaseSavepointStmt),
    Explain(ExplainStmt),
    Analyze(AnalyzeStmt),
    Vacuum(VacuumStmt),
    Checkpoint,
    ShowTables,
    DescribeTable(ObjectName),
    SetSession { name: String, value: String },
    ShowParam(String),
    DiscardAll,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ObjectName {
    pub parts: Vec<String>,
}

impl ObjectName {
    pub fn new(parts: Vec<String>) -> Self {
        Self { parts }
    }

    pub fn schema_and_name(&self) -> (String, String) {
        if self.parts.len() == 1 {
            ("public".to_string(), self.parts[0].clone())
        } else {
            (
                self.parts[self.parts.len() - 2].clone(),
                self.parts[self.parts.len() - 1].clone(),
            )
        }
    }

    pub fn display_name(&self) -> String {
        self.parts.join(".")
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ColumnDef {
    pub node_type: AstNodeType,
    pub location: SourceLocation,
    pub name: String,
    pub data_type: DataType,
    pub nullable: bool,
    pub default_value: Option<Expr>,
    pub is_primary_key: bool,
    pub is_unique: bool,
    pub check_expr: Option<Expr>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum TableConstraint {
    PrimaryKey(Vec<String>),
    Unique(Vec<String>),
    Check(Expr),
    ForeignKey {
        columns: Vec<String>,
        ref_table: ObjectName,
        ref_columns: Vec<String>,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct CreateTableStmt {
    pub node_type: AstNodeType,
    pub location: SourceLocation,
    pub if_not_exists: bool,
    pub name: ObjectName,
    pub columns: Vec<ColumnDef>,
    pub constraints: Vec<TableConstraint>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DropTableStmt {
    pub node_type: AstNodeType,
    pub location: SourceLocation,
    pub if_exists: bool,
    pub name: ObjectName,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TruncateTableStmt {
    pub node_type: AstNodeType,
    pub location: SourceLocation,
    pub name: ObjectName,
}

#[derive(Debug, Clone, PartialEq)]
pub enum AlterTableAction {
    AddColumn(Box<ColumnDef>),
    DropColumn(String),
    RenameColumn { old_name: String, new_name: String },
    RenameTable(String),
}

#[derive(Debug, Clone, PartialEq)]
pub struct AlterTableStmt {
    pub node_type: AstNodeType,
    pub location: SourceLocation,
    pub name: ObjectName,
    pub action: AlterTableAction,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CreateIndexStmt {
    pub node_type: AstNodeType,
    pub location: SourceLocation,
    pub if_not_exists: bool,
    pub name: String,
    pub table: ObjectName,
    pub columns: Vec<String>,
    pub is_unique: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DropIndexStmt {
    pub node_type: AstNodeType,
    pub location: SourceLocation,
    pub if_exists: bool,
    pub name: String,
}

#[derive(Debug, Clone, PartialEq)]
pub enum InsertSource {
    Values(Vec<Vec<Expr>>),
    Select(Box<SelectStmt>),
}

#[derive(Debug, Clone, PartialEq)]
pub enum OnConflictAction {
    DoNothing,
}

#[derive(Debug, Clone, PartialEq)]
pub struct InsertStmt {
    pub node_type: AstNodeType,
    pub location: SourceLocation,
    pub table: ObjectName,
    pub columns: Vec<String>,
    pub source: InsertSource,
    pub on_conflict: Option<OnConflictAction>,
    pub returning: Vec<SelectItem>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Assignment {
    pub column: String,
    pub value: Expr,
}

#[derive(Debug, Clone, PartialEq)]
pub struct UpdateStmt {
    pub node_type: AstNodeType,
    pub location: SourceLocation,
    pub table: ObjectName,
    pub alias: Option<String>,
    pub assignments: Vec<Assignment>,
    pub where_clause: Option<WhereClause>,
    pub returning: Vec<SelectItem>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DeleteStmt {
    pub node_type: AstNodeType,
    pub location: SourceLocation,
    pub table: ObjectName,
    pub alias: Option<String>,
    pub where_clause: Option<WhereClause>,
    pub returning: Vec<SelectItem>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CteDef {
    pub name: String,
    pub columns: Vec<String>,
    pub query: Box<SelectStmt>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SetOperator {
    Union,
    UnionAll,
    Intersect,
    Except,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SetOpClause {
    pub op: SetOperator,
    pub right: Box<SelectStmt>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SelectStmt {
    pub node_type: AstNodeType,
    pub location: SourceLocation,
    pub with: Vec<CteDef>,
    pub distinct: bool,
    pub projection: Vec<SelectItem>,
    pub from: Option<FromClause>,
    pub where_clause: Option<WhereClause>,
    pub group_by: Option<GroupByClause>,
    pub having: Option<HavingClause>,
    pub set_op: Option<Box<SetOpClause>>,
    pub order_by: Option<OrderByClause>,
    pub limit: Option<LimitClause>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum SelectItem {
    Wildcard,
    QualifiedWildcard(String),
    Expr { expr: Expr, alias: Option<String> },
}

#[derive(Debug, Clone, PartialEq)]
pub enum TableFactor {
    Table {
        name: ObjectName,
        alias: Option<String>,
    },
    Derived {
        query: Box<SelectStmt>,
        alias: String,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct FromClause {
    pub node_type: AstNodeType,
    pub location: SourceLocation,
    pub base: TableFactor,
    pub joins: Vec<JoinClause>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JoinType {
    Inner,
    Left,
    Right,
    Full,
    Cross,
}

#[derive(Debug, Clone, PartialEq)]
pub struct JoinClause {
    pub node_type: AstNodeType,
    pub location: SourceLocation,
    pub join_type: JoinType,
    pub table: TableFactor,
    pub condition: Option<Expr>,
    pub using_columns: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct WhereClause {
    pub node_type: AstNodeType,
    pub location: SourceLocation,
    pub predicate: Expr,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GroupByClause {
    pub node_type: AstNodeType,
    pub location: SourceLocation,
    pub expressions: Vec<Expr>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HavingClause {
    pub node_type: AstNodeType,
    pub location: SourceLocation,
    pub predicate: Expr,
}

#[derive(Debug, Clone, PartialEq)]
pub struct OrderByClause {
    pub node_type: AstNodeType,
    pub location: SourceLocation,
    pub items: Vec<OrderItem>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SortDirection {
    Asc,
    Desc,
}

#[derive(Debug, Clone, PartialEq)]
pub struct OrderItem {
    pub expr: Expr,
    pub direction: SortDirection,
    pub nulls_first: Option<bool>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LimitClause {
    pub node_type: AstNodeType,
    pub location: SourceLocation,
    pub limit: Option<usize>,
    pub offset: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOperator {
    Eq,
    NotEq,
    Lt,
    Lte,
    Gt,
    Gte,
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Concat,
    And,
    Or,
    Like,
    ILike,
    Is,
    IsNot,
    L2Distance,
    CosineDistance,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOperator {
    Plus,
    Minus,
    Not,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    Binary(BinaryExpr),
    Unary(UnaryExpr),
    ColumnRef(ColumnRefExpr),
    Literal(LiteralExpr),
    FuncCall(FuncCallExpr),
    Subquery(SubqueryExpr),
    Exists(ExistsExpr),
    Cast(CastExpr),
    Between(BetweenExpr),
    InList(InListExpr),
    Case(CaseExpr),
    Window(WindowExpr),
    Wildcard,
    Parameter(usize),
}

#[derive(Debug, Clone, PartialEq)]
pub struct WindowSpec {
    pub partition_by: Vec<Expr>,
    pub order_by: Vec<OrderItem>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct WindowExpr {
    pub node_type: AstNodeType,
    pub location: SourceLocation,
    pub func: FuncCallExpr,
    pub over: WindowSpec,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BinaryExpr {
    pub node_type: AstNodeType,
    pub location: SourceLocation,
    pub left: Box<Expr>,
    pub op: BinaryOperator,
    pub right: Box<Expr>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct UnaryExpr {
    pub node_type: AstNodeType,
    pub location: SourceLocation,
    pub op: UnaryOperator,
    pub expr: Box<Expr>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ColumnRefExpr {
    pub node_type: AstNodeType,
    pub location: SourceLocation,
    pub parts: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LiteralExpr {
    pub node_type: AstNodeType,
    pub location: SourceLocation,
    pub value: ScalarValue,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FuncCallExpr {
    pub node_type: AstNodeType,
    pub location: SourceLocation,
    pub name: String,
    pub distinct: bool,
    pub args: Vec<Expr>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SubqueryExpr {
    pub node_type: AstNodeType,
    pub location: SourceLocation,
    pub query: Box<SelectStmt>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ExistsExpr {
    pub node_type: AstNodeType,
    pub location: SourceLocation,
    pub query: Box<SelectStmt>,
    pub negated: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CastExpr {
    pub node_type: AstNodeType,
    pub location: SourceLocation,
    pub expr: Box<Expr>,
    pub data_type: DataType,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BetweenExpr {
    pub node_type: AstNodeType,
    pub location: SourceLocation,
    pub expr: Box<Expr>,
    pub low: Box<Expr>,
    pub high: Box<Expr>,
    pub negated: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub enum InListSource {
    ExprList(Vec<Expr>),
    Subquery(Box<SelectStmt>),
}

#[derive(Debug, Clone, PartialEq)]
pub struct InListExpr {
    pub node_type: AstNodeType,
    pub location: SourceLocation,
    pub expr: Box<Expr>,
    pub source: InListSource,
    pub negated: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CaseExpr {
    pub node_type: AstNodeType,
    pub location: SourceLocation,
    pub operand: Option<Box<Expr>>,
    pub when_clauses: Vec<(Expr, Expr)>,
    pub else_clause: Option<Box<Expr>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BeginStmt {
    pub node_type: AstNodeType,
    pub location: SourceLocation,
    pub isolation: Option<IsolationLevel>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CommitStmt {
    pub node_type: AstNodeType,
    pub location: SourceLocation,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RollbackStmt {
    pub node_type: AstNodeType,
    pub location: SourceLocation,
    pub to_savepoint: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SavepointStmt {
    pub node_type: AstNodeType,
    pub location: SourceLocation,
    pub name: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ReleaseSavepointStmt {
    pub node_type: AstNodeType,
    pub location: SourceLocation,
    pub name: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ExplainStmt {
    pub node_type: AstNodeType,
    pub location: SourceLocation,
    pub analyze: bool,
    pub statement: Box<Statement>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AnalyzeStmt {
    pub node_type: AstNodeType,
    pub location: SourceLocation,
    pub table: Option<ObjectName>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct VacuumStmt {
    pub node_type: AstNodeType,
    pub location: SourceLocation,
    pub table: Option<ObjectName>,
}
