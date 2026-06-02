use crate::types::{DataType, ScalarValue};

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
    CastExpr,
    BetweenExpr,
    InListExpr,
    BeginStmt,
    CommitStmt,
    RollbackStmt,
    SavepointStmt,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Statement {
    CreateTable(CreateTableStmt),
    DropTable(DropTableStmt),
    AlterTable(AlterTableStmt),
    CreateIndex(CreateIndexStmt),
    DropIndex(DropIndexStmt),
    Insert(InsertStmt),
    Update(UpdateStmt),
    Delete(DeleteStmt),
    Select(SelectStmt),
    Begin(BeginStmt),
    Commit(CommitStmt),
    Rollback(RollbackStmt),
    Savepoint(SavepointStmt),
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
}

#[derive(Debug, Clone, PartialEq)]
pub struct CreateTableStmt {
    pub node_type: AstNodeType,
    pub location: SourceLocation,
    pub name: ObjectName,
    pub columns: Vec<ColumnDef>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DropTableStmt {
    pub node_type: AstNodeType,
    pub location: SourceLocation,
    pub name: ObjectName,
}

#[derive(Debug, Clone, PartialEq)]
pub enum AlterTableAction {
    AddColumn(ColumnDef),
    DropColumn(String),
    RenameColumn { old_name: String, new_name: String },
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
    pub name: String,
    pub table: ObjectName,
    pub columns: Vec<String>,
    pub is_unique: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DropIndexStmt {
    pub node_type: AstNodeType,
    pub location: SourceLocation,
    pub name: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct InsertStmt {
    pub node_type: AstNodeType,
    pub location: SourceLocation,
    pub table: ObjectName,
    pub columns: Vec<String>,
    pub values: Vec<Vec<Expr>>,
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
    pub assignments: Vec<Assignment>,
    pub where_clause: Option<WhereClause>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DeleteStmt {
    pub node_type: AstNodeType,
    pub location: SourceLocation,
    pub table: ObjectName,
    pub where_clause: Option<WhereClause>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SelectStmt {
    pub node_type: AstNodeType,
    pub location: SourceLocation,
    pub distinct: bool,
    pub projection: Vec<SelectItem>,
    pub from: FromClause,
    pub where_clause: Option<WhereClause>,
    pub group_by: Option<GroupByClause>,
    pub having: Option<HavingClause>,
    pub order_by: Option<OrderByClause>,
    pub limit: Option<LimitClause>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum SelectItem {
    Wildcard,
    Expr { expr: Expr, alias: Option<String> },
}

#[derive(Debug, Clone, PartialEq)]
pub struct TableRef {
    pub name: ObjectName,
    pub alias: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FromClause {
    pub node_type: AstNodeType,
    pub location: SourceLocation,
    pub base: TableRef,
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
    pub table: TableRef,
    pub condition: Option<Expr>,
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
    Is,
    IsNot,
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
    Cast(CastExpr),
    Between(BetweenExpr),
    InList(InListExpr),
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
    pub args: Vec<Expr>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SubqueryExpr {
    pub node_type: AstNodeType,
    pub location: SourceLocation,
    pub query: Box<SelectStmt>,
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
pub struct BeginStmt {
    pub node_type: AstNodeType,
    pub location: SourceLocation,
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
}

#[derive(Debug, Clone, PartialEq)]
pub struct SavepointStmt {
    pub node_type: AstNodeType,
    pub location: SourceLocation,
    pub name: String,
}
