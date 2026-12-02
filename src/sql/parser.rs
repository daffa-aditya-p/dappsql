use crate::{
    auth::RoleLevel,
    dql_err,
    error::{DqlResult, ErrorCode},
    mvcc::IsolationLevel,
    sql::{
        ast::*,
        lexer::{Keyword, Token, TokenKind, lex},
    },
    types::{DataType, ScalarValue},
};

pub fn parse_sql(input: &str) -> DqlResult<Vec<Statement>> {
    let tokens = lex(input)?;
    Parser::new(tokens).parse_statements()
}

pub fn parse_expr_str(input: &str) -> DqlResult<Expr> {
    let tokens = lex(input)?;
    let mut parser = Parser::new(tokens);
    let expr = parser.parse_expr()?;
    if !parser.is_eof() {
        return Err(parser.error("unexpected trailing tokens in expression"));
    }
    Ok(expr)
}

/// Maximum expression / subquery / statement nesting depth (guards against stack overflow on
/// pathological inputs like `((((1))))` x 10000 or `NOT NOT ...`, safe even on 1 MiB Windows/debug stacks).
const MAX_PARSE_DEPTH: usize = 32;
/// Maximum flat binary/set-op chain length (guards against stack overflow on recursive AST Drop
/// and planning on pathological chains like `1+1+1+...` x 100000).
const MAX_CHAIN_LEN: usize = 256;

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    depth: usize,
}

impl Parser {
    fn new(tokens: Vec<Token>) -> Self {
        Self {
            tokens,
            pos: 0,
            depth: 0,
        }
    }

    #[inline]
    fn enter_depth(&mut self) -> DqlResult<()> {
        if self.depth >= MAX_PARSE_DEPTH {
            return Err(dql_err!(
                ErrorCode::StatementTooComplex,
                "parser::depth",
                "expression or query nesting depth exceeds limit ({})",
                MAX_PARSE_DEPTH
            ));
        }
        self.depth += 1;
        Ok(())
    }

    #[inline]
    fn leave_depth(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }

    #[inline]
    fn check_chain_len(&self, count: usize) -> DqlResult<()> {
        if count >= MAX_CHAIN_LEN {
            return Err(dql_err!(
                ErrorCode::StatementTooComplex,
                "parser::chain",
                "expression chain length exceeds limit ({})",
                MAX_CHAIN_LEN
            ));
        }
        Ok(())
    }

    fn parse_statements(&mut self) -> DqlResult<Vec<Statement>> {
        let mut statements = Vec::new();
        while !self.is_eof() {
            if self.matches(TokenMatcher::Semicolon) {
                self.advance();
                continue;
            }
            statements.push(self.parse_statement()?);
            if self.matches(TokenMatcher::Semicolon) {
                self.advance();
            } else if !self.is_eof() {
                return Err(self.error("expected ';' or end of input after statement"));
            }
        }
        Ok(statements)
    }

    fn parse_statement(&mut self) -> DqlResult<Statement> {
        self.enter_depth()?;
        let res = self.parse_statement_inner();
        self.leave_depth();
        res
    }

    fn parse_statement_inner(&mut self) -> DqlResult<Statement> {
        match self.current().kind.clone() {
            TokenKind::Keyword(Keyword::Create) => self.parse_create(),
            TokenKind::Keyword(Keyword::Drop) => self.parse_drop(),
            TokenKind::Keyword(Keyword::Alter) => self.parse_alter(),
            TokenKind::Keyword(Keyword::Truncate) => {
                self.parse_truncate().map(Statement::TruncateTable)
            }
            TokenKind::Keyword(Keyword::Insert) => self.parse_insert().map(Statement::Insert),
            TokenKind::Keyword(Keyword::Update) => self.parse_update().map(Statement::Update),
            TokenKind::Keyword(Keyword::Delete) => self.parse_delete().map(Statement::Delete),
            TokenKind::Keyword(Keyword::Select) | TokenKind::Keyword(Keyword::With) => {
                self.parse_select().map(Box::new).map(Statement::Select)
            }
            TokenKind::Keyword(Keyword::Begin) => self.parse_begin().map(Statement::Begin),
            TokenKind::Keyword(Keyword::Commit) => {
                let location = self.current().location;
                self.advance();
                self.eat_keyword(Keyword::Transaction);
                Ok(Statement::Commit(CommitStmt {
                    node_type: AstNodeType::CommitStmt,
                    location,
                }))
            }
            TokenKind::Keyword(Keyword::Rollback) => self.parse_rollback().map(Statement::Rollback),
            TokenKind::Keyword(Keyword::Savepoint) => {
                let location = self.current().location;
                self.advance();
                let name = self.expect_identifier()?;
                Ok(Statement::Savepoint(SavepointStmt {
                    node_type: AstNodeType::SavepointStmt,
                    location,
                    name,
                }))
            }
            TokenKind::Keyword(Keyword::Release) => {
                let location = self.current().location;
                self.advance();
                self.eat_keyword(Keyword::Savepoint);
                let name = self.expect_identifier()?;
                Ok(Statement::ReleaseSavepoint(ReleaseSavepointStmt {
                    node_type: AstNodeType::ReleaseSavepointStmt,
                    location,
                    name,
                }))
            }
            TokenKind::Keyword(Keyword::Explain) => self.parse_explain().map(Statement::Explain),
            TokenKind::Keyword(Keyword::Analyze) => self.parse_analyze().map(Statement::Analyze),
            TokenKind::Keyword(Keyword::Vacuum) => self.parse_vacuum().map(Statement::Vacuum),
            TokenKind::Keyword(Keyword::Checkpoint) => {
                self.advance();
                Ok(Statement::Checkpoint)
            }
            TokenKind::Keyword(Keyword::Show) => {
                self.advance();
                if self.eat_keyword(Keyword::Tables) {
                    Ok(Statement::ShowTables)
                } else if self.eat_ident_ci("USERS") || self.eat_ident_ci("ROLES") {
                    Ok(Statement::ShowUsers)
                } else {
                    let mut parts = Vec::new();
                    while !self.is_eof() && !self.matches(TokenMatcher::Semicolon) {
                        parts.push(self.token_text(&self.current().kind));
                        self.advance();
                    }
                    if parts.is_empty() {
                        return Err(self.error("expected parameter name or TABLES after SHOW"));
                    }
                    Ok(Statement::ShowParam(parts.join(" ").to_ascii_lowercase()))
                }
            }
            TokenKind::Keyword(Keyword::Set) => {
                self.advance();
                let mut parts = Vec::new();
                while !self.is_eof() && !self.matches(TokenMatcher::Semicolon) {
                    parts.push(self.token_text(&self.current().kind));
                    self.advance();
                }
                let name = parts
                    .first()
                    .cloned()
                    .unwrap_or_default()
                    .to_ascii_lowercase();
                let value = if parts.len() > 1 {
                    parts[1..].join(" ")
                } else {
                    String::new()
                };
                Ok(Statement::SetSession { name, value })
            }
            TokenKind::Keyword(Keyword::Discard) => {
                self.advance();
                let _ = self.eat_keyword(Keyword::All);
                Ok(Statement::DiscardAll)
            }
            TokenKind::Keyword(Keyword::Describe) => {
                self.advance();
                let name = self.parse_object_name()?;
                Ok(Statement::DescribeTable(name))
            }
            TokenKind::Identifier(ref s) if s.eq_ignore_ascii_case("REPLACE") => {
                self.parse_replace().map(Statement::Insert)
            }
            TokenKind::Identifier(ref s) if s.eq_ignore_ascii_case("GRANT") => self.parse_grant(),
            TokenKind::Identifier(ref s) if s.eq_ignore_ascii_case("REVOKE") => self.parse_revoke(),
            _ => Err(self.error("unexpected start of statement")),
        }
    }

    fn parse_begin(&mut self) -> DqlResult<BeginStmt> {
        let location = self.current().location;
        self.expect_keyword(Keyword::Begin)?;
        self.eat_keyword(Keyword::Transaction);
        let isolation = if self.eat_keyword(Keyword::Isolation) {
            self.expect_keyword(Keyword::Level)?;
            if self.eat_keyword(Keyword::Read) {
                self.expect_keyword(Keyword::Committed)?;
                Some(IsolationLevel::ReadCommitted)
            } else if self.eat_keyword(Keyword::Repeatable) {
                self.expect_keyword(Keyword::Read)?;
                Some(IsolationLevel::RepeatableRead)
            } else {
                return Err(self.error(
                    "unsupported ISOLATION LEVEL (expected READ COMMITTED or REPEATABLE READ)",
                ));
            }
        } else {
            None
        };
        Ok(BeginStmt {
            node_type: AstNodeType::BeginStmt,
            location,
            isolation,
        })
    }

    fn parse_rollback(&mut self) -> DqlResult<RollbackStmt> {
        let location = self.current().location;
        self.expect_keyword(Keyword::Rollback)?;
        self.eat_keyword(Keyword::Transaction);
        let to_savepoint = if self.eat_keyword(Keyword::To) {
            self.eat_keyword(Keyword::Savepoint);
            Some(self.expect_identifier()?)
        } else {
            None
        };
        Ok(RollbackStmt {
            node_type: AstNodeType::RollbackStmt,
            location,
            to_savepoint,
        })
    }

    fn parse_explain(&mut self) -> DqlResult<ExplainStmt> {
        let location = self.current().location;
        self.expect_keyword(Keyword::Explain)?;
        let analyze = self.eat_keyword(Keyword::Analyze);
        let stmt = self.parse_statement()?;
        Ok(ExplainStmt {
            node_type: AstNodeType::ExplainStmt,
            location,
            analyze,
            statement: Box::new(stmt),
        })
    }

    fn parse_analyze(&mut self) -> DqlResult<AnalyzeStmt> {
        let location = self.current().location;
        self.expect_keyword(Keyword::Analyze)?;
        let table = if matches!(self.current().kind, TokenKind::Identifier(_)) {
            Some(self.parse_object_name()?)
        } else {
            None
        };
        Ok(AnalyzeStmt {
            node_type: AstNodeType::AnalyzeStmt,
            location,
            table,
        })
    }

    fn parse_vacuum(&mut self) -> DqlResult<VacuumStmt> {
        let location = self.current().location;
        self.expect_keyword(Keyword::Vacuum)?;
        let full = self.eat_keyword(Keyword::Full);
        let table = if matches!(self.current().kind, TokenKind::Identifier(_)) {
            Some(self.parse_object_name()?)
        } else {
            None
        };
        Ok(VacuumStmt {
            node_type: AstNodeType::VacuumStmt,
            location,
            table,
            full,
        })
    }

    fn parse_truncate(&mut self) -> DqlResult<TruncateTableStmt> {
        let location = self.current().location;
        self.expect_keyword(Keyword::Truncate)?;
        self.eat_keyword(Keyword::Table);
        let name = self.parse_object_name()?;
        Ok(TruncateTableStmt {
            node_type: AstNodeType::TruncateTableStmt,
            location,
            name,
        })
    }

    fn parse_create(&mut self) -> DqlResult<Statement> {
        self.expect_keyword(Keyword::Create)?;
        let location = self.previous().location;
        let unique = self.eat_keyword(Keyword::Unique);
        match self.current().kind.clone() {
            TokenKind::Keyword(Keyword::Table) => {
                if unique {
                    return Err(self.error("UNIQUE cannot be applied to CREATE TABLE"));
                }
                self.advance();
                let if_not_exists = if self.eat_keyword(Keyword::If) {
                    self.expect_keyword(Keyword::Not)?;
                    self.expect_keyword(Keyword::Exists)?;
                    true
                } else {
                    false
                };
                let name = self.parse_object_name()?;
                self.expect(TokenMatcher::LParen)?;
                let mut columns = Vec::new();
                let mut constraints = Vec::new();
                while !self.matches(TokenMatcher::RParen) {
                    // Optional `CONSTRAINT <name>` prefix on table-level constraints.
                    let named_constraint = self.eat_ident_ci("CONSTRAINT");
                    if named_constraint {
                        let _constraint_name = self.expect_identifier()?;
                    }
                    if self.eat_keyword(Keyword::Primary) {
                        self.expect_keyword(Keyword::Key)?;
                        self.expect(TokenMatcher::LParen)?;
                        let cols = self.parse_identifier_list()?;
                        self.expect(TokenMatcher::RParen)?;
                        constraints.push(TableConstraint::PrimaryKey(cols));
                    } else if self.eat_keyword(Keyword::Unique) {
                        self.expect(TokenMatcher::LParen)?;
                        let cols = self.parse_identifier_list()?;
                        self.expect(TokenMatcher::RParen)?;
                        constraints.push(TableConstraint::Unique(cols));
                    } else if self.eat_keyword(Keyword::Check) {
                        self.expect(TokenMatcher::LParen)?;
                        let expr = self.parse_expr()?;
                        self.expect(TokenMatcher::RParen)?;
                        constraints.push(TableConstraint::Check(expr));
                    } else if self.eat_keyword(Keyword::Foreign) {
                        self.expect_keyword(Keyword::Key)?;
                        self.expect(TokenMatcher::LParen)?;
                        let cols = self.parse_identifier_list()?;
                        self.expect(TokenMatcher::RParen)?;
                        self.expect_keyword(Keyword::References)?;
                        let ref_table = self.parse_object_name()?;
                        let ref_columns = if self.eat(TokenMatcher::LParen) {
                            let rc = self.parse_identifier_list()?;
                            self.expect(TokenMatcher::RParen)?;
                            rc
                        } else {
                            Vec::new()
                        };
                        let (on_delete, on_update) = self.parse_fk_actions()?;
                        constraints.push(TableConstraint::ForeignKey {
                            columns: cols,
                            ref_table,
                            ref_columns,
                            on_delete,
                            on_update,
                        });
                    } else if named_constraint {
                        return Err(self.error("expected table constraint after CONSTRAINT name"));
                    } else {
                        let (col, inline_fks) = self.parse_column_def_with_fks()?;
                        constraints.extend(inline_fks);
                        columns.push(col);
                    }
                    if self.matches(TokenMatcher::Comma) {
                        self.advance();
                    } else {
                        break;
                    }
                }
                self.expect(TokenMatcher::RParen)?;
                // Accept optional MySQL table options (ENGINE=InnoDB, DEFAULT CHARSET=utf8mb4, COLLATE=..., AUTO_INCREMENT=N, COMMENT='...')
                loop {
                    let _ = self.eat_keyword(Keyword::Default);
                    if self.eat_ident_ci("ENGINE")
                        || self.eat_ident_ci("CHARSET")
                        || self.eat_ident_ci("COLLATE")
                        || self.eat_ident_ci("AUTO_INCREMENT")
                        || self.eat_ident_ci("COMMENT")
                        || self.eat_ident_ci("ROW_FORMAT")
                        || (self.eat_ident_ci("CHARACTER") && self.eat_keyword(Keyword::Set))
                    {
                        let _ = self.eat(TokenMatcher::Eq);
                        if !self.is_eof() && !self.matches(TokenMatcher::Semicolon) {
                            self.advance();
                        }
                    } else {
                        break;
                    }
                }
                Ok(Statement::CreateTable(CreateTableStmt {
                    node_type: AstNodeType::CreateTableStmt,
                    location,
                    if_not_exists,
                    name,
                    columns,
                    constraints,
                }))
            }
            TokenKind::Keyword(Keyword::Index) => {
                self.advance();
                let if_not_exists = if self.eat_keyword(Keyword::If) {
                    self.expect_keyword(Keyword::Not)?;
                    self.expect_keyword(Keyword::Exists)?;
                    true
                } else {
                    false
                };
                let name = self.expect_identifier()?;
                self.expect_keyword(Keyword::On)?;
                let table = self.parse_object_name()?;
                self.expect(TokenMatcher::LParen)?;
                let columns = self.parse_identifier_list()?;
                self.expect(TokenMatcher::RParen)?;
                Ok(Statement::CreateIndex(CreateIndexStmt {
                    node_type: AstNodeType::CreateIndexStmt,
                    location,
                    if_not_exists,
                    name,
                    table,
                    columns,
                    is_unique: unique,
                }))
            }
            TokenKind::Identifier(ref s)
                if s.eq_ignore_ascii_case("USER") || s.eq_ignore_ascii_case("ROLE") =>
            {
                if unique {
                    return Err(self.error("UNIQUE cannot be applied to CREATE USER"));
                }
                self.advance();
                self.parse_create_user()
            }
            _ => Err(self.error("expected TABLE, INDEX, USER, or ROLE after CREATE")),
        }
    }

    fn parse_drop(&mut self) -> DqlResult<Statement> {
        self.expect_keyword(Keyword::Drop)?;
        let location = self.previous().location;
        match self.current().kind.clone() {
            TokenKind::Keyword(Keyword::Table) => {
                self.advance();
                let if_exists = if self.eat_keyword(Keyword::If) {
                    self.expect_keyword(Keyword::Exists)?;
                    true
                } else {
                    false
                };
                Ok(Statement::DropTable(DropTableStmt {
                    node_type: AstNodeType::DropTableStmt,
                    location,
                    if_exists,
                    name: self.parse_object_name()?,
                }))
            }
            TokenKind::Keyword(Keyword::Index) => {
                self.advance();
                let if_exists = if self.eat_keyword(Keyword::If) {
                    self.expect_keyword(Keyword::Exists)?;
                    true
                } else {
                    false
                };
                Ok(Statement::DropIndex(DropIndexStmt {
                    node_type: AstNodeType::DropIndexStmt,
                    location,
                    if_exists,
                    name: self.expect_identifier()?,
                }))
            }
            TokenKind::Identifier(ref s)
                if s.eq_ignore_ascii_case("USER") || s.eq_ignore_ascii_case("ROLE") =>
            {
                self.advance();
                let if_exists = if self.eat_keyword(Keyword::If) {
                    self.expect_keyword(Keyword::Exists)?;
                    true
                } else {
                    false
                };
                let username = self.parse_username()?;
                Ok(Statement::DropUser(DropUserStmt {
                    if_exists,
                    username,
                }))
            }
            _ => Err(self.error("expected TABLE, INDEX, USER, or ROLE after DROP")),
        }
    }

    fn parse_alter(&mut self) -> DqlResult<Statement> {
        self.expect_keyword(Keyword::Alter)?;
        let location = self.previous().location;
        if self.eat_ident_ci("USER") || self.eat_ident_ci("ROLE") {
            return self.parse_alter_user();
        }
        self.parse_alter_table_tail(location)
            .map(Statement::AlterTable)
    }

    fn parse_create_user(&mut self) -> DqlResult<Statement> {
        let if_not_exists = if self.eat_keyword(Keyword::If) {
            self.expect_keyword(Keyword::Not)?;
            self.expect_keyword(Keyword::Exists)?;
            true
        } else {
            false
        };
        let username = self.parse_username()?;
        let mut password: Option<String> = None;
        let mut role = RoleLevel::ReadWrite;
        loop {
            let _ = self.eat_keyword(Keyword::With);
            if self.eat_ident_ci("IDENTIFIED") {
                self.expect_keyword(Keyword::By)?;
                password = Some(self.expect_string_literal()?);
            } else if self.eat_ident_ci("PASSWORD") {
                password = Some(self.expect_string_literal()?);
            } else if self.eat_ident_ci("ROLE") {
                role = self.parse_role_level()?;
            } else if let Some(r) = self.try_eat_role_level() {
                role = r;
            } else {
                break;
            }
        }
        Ok(Statement::CreateUser(CreateUserStmt {
            if_not_exists,
            username,
            password,
            role,
        }))
    }

    fn parse_alter_user(&mut self) -> DqlResult<Statement> {
        let username = self.parse_username()?;
        let mut password: Option<String> = None;
        let mut role: Option<RoleLevel> = None;
        let mut locked: Option<bool> = None;
        let mut saw_option = false;
        loop {
            let _ = self.eat_keyword(Keyword::With);
            if self.eat_ident_ci("IDENTIFIED") {
                self.expect_keyword(Keyword::By)?;
                password = Some(self.expect_string_literal()?);
                saw_option = true;
            } else if self.eat_ident_ci("PASSWORD") {
                password = Some(self.expect_string_literal()?);
                saw_option = true;
            } else if self.eat_ident_ci("ROLE") {
                role = Some(self.parse_role_level()?);
                saw_option = true;
            } else if self.eat_ident_ci("LOCK") || self.eat_ident_ci("NOLOGIN") {
                locked = Some(true);
                saw_option = true;
            } else if self.eat_ident_ci("UNLOCK") || self.eat_ident_ci("LOGIN") {
                locked = Some(false);
                saw_option = true;
            } else if let Some(r) = self.try_eat_role_level() {
                role = Some(r);
                saw_option = true;
            } else {
                break;
            }
        }
        if !saw_option {
            return Err(
                self.error("expected PASSWORD, IDENTIFIED BY, ROLE, LOCK, or UNLOCK in ALTER USER")
            );
        }
        Ok(Statement::AlterUser(AlterUserStmt {
            username,
            password,
            role,
            locked,
        }))
    }

    fn parse_grant(&mut self) -> DqlResult<Statement> {
        self.advance(); // consume GRANT
        let role = self.parse_role_level()?;
        self.expect_keyword(Keyword::To)?;
        let username = self.parse_username()?;
        Ok(Statement::GrantRole { role, username })
    }

    fn parse_revoke(&mut self) -> DqlResult<Statement> {
        self.advance(); // consume REVOKE
        let role = self.parse_role_level()?;
        self.expect_keyword(Keyword::From)?;
        let username = self.parse_username()?;
        Ok(Statement::RevokeRole { role, username })
    }

    fn parse_username(&mut self) -> DqlResult<String> {
        let name = match self.current().kind.clone() {
            TokenKind::Identifier(s) => {
                self.advance();
                s
            }
            TokenKind::String(s) => {
                self.advance();
                s
            }
            _ => return Err(self.error("expected username")),
        };
        if name.trim().is_empty() {
            return Err(self.error("username cannot be empty"));
        }
        Ok(name.to_ascii_lowercase())
    }

    fn expect_string_literal(&mut self) -> DqlResult<String> {
        match self.current().kind.clone() {
            TokenKind::String(s) => {
                self.advance();
                Ok(s)
            }
            _ => Err(self.error("expected quoted string literal")),
        }
    }

    fn try_eat_role_level(&mut self) -> Option<RoleLevel> {
        if let TokenKind::Identifier(s) = &self.current().kind
            && let Some(role) = RoleLevel::parse(s)
        {
            self.advance();
            return Some(role);
        }
        None
    }

    fn parse_role_level(&mut self) -> DqlResult<RoleLevel> {
        self.try_eat_role_level().ok_or_else(|| {
            self.error("expected role level (SUPERADMIN, ADMIN, READWRITE, or READONLY)")
        })
    }

    fn parse_alter_table_tail(&mut self, location: SourceLocation) -> DqlResult<AlterTableStmt> {
        self.expect_keyword(Keyword::Table)?;
        let name = self.parse_object_name()?;
        let action = if self.eat_keyword(Keyword::Add) {
            self.eat_keyword(Keyword::Column);
            AlterTableAction::AddColumn(Box::new(self.parse_column_def()?))
        } else if self.eat_keyword(Keyword::Drop) {
            self.eat_keyword(Keyword::Column);
            AlterTableAction::DropColumn(self.expect_identifier()?)
        } else if self.eat_keyword(Keyword::Rename) {
            if self.eat_keyword(Keyword::To) {
                AlterTableAction::RenameTable(self.expect_identifier()?)
            } else {
                self.eat_keyword(Keyword::Column);
                let old_name = self.expect_identifier()?;
                self.expect_keyword(Keyword::To)?;
                let new_name = self.expect_identifier()?;
                AlterTableAction::RenameColumn { old_name, new_name }
            }
        } else {
            return Err(self.error("unsupported ALTER TABLE action"));
        };
        Ok(AlterTableStmt {
            node_type: AstNodeType::AlterTableStmt,
            location,
            name,
            action,
        })
    }

    fn parse_insert(&mut self) -> DqlResult<InsertStmt> {
        self.expect_keyword(Keyword::Insert)?;
        let location = self.previous().location;
        let is_ignore = self.eat_ident_ci("IGNORE");
        let _ = self.eat_keyword(Keyword::Into);
        self.parse_insert_body(
            location,
            if is_ignore {
                Some(OnConflictAction::DoNothing)
            } else {
                None
            },
        )
    }

    fn parse_replace(&mut self) -> DqlResult<InsertStmt> {
        let location = self.current().location;
        self.advance(); // consume REPLACE
        let _ = self.eat_keyword(Keyword::Into);
        self.parse_insert_body(location, Some(OnConflictAction::Replace))
    }

    fn parse_insert_body(
        &mut self,
        location: SourceLocation,
        default_conflict: Option<OnConflictAction>,
    ) -> DqlResult<InsertStmt> {
        let table = self.parse_object_name()?;
        let columns = if self.eat(TokenMatcher::LParen) {
            let cols = self.parse_identifier_list()?;
            self.expect(TokenMatcher::RParen)?;
            cols
        } else {
            Vec::new()
        };
        let source = if self.eat_keyword(Keyword::Values) {
            let mut values = Vec::new();
            loop {
                self.expect(TokenMatcher::LParen)?;
                values.push(self.parse_expr_list(TokenMatcher::RParen)?);
                self.expect(TokenMatcher::RParen)?;
                if self.matches(TokenMatcher::Comma) {
                    self.advance();
                } else {
                    break;
                }
            }
            InsertSource::Values(values)
        } else if self.matches_keyword(Keyword::Select) || self.matches_keyword(Keyword::With) {
            InsertSource::Select(Box::new(self.parse_select()?))
        } else {
            return Err(self.error("expected VALUES or SELECT in INSERT"));
        };

        let on_conflict = if self.eat_keyword(Keyword::On) {
            if self.eat_keyword(Keyword::Conflict) {
                if self.eat(TokenMatcher::LParen) {
                    let _ = self.parse_identifier_list()?;
                    self.expect(TokenMatcher::RParen)?;
                }
                self.expect_keyword(Keyword::Do)?;
                if self.eat_keyword(Keyword::Nothing) {
                    Some(OnConflictAction::DoNothing)
                } else if self.eat_keyword(Keyword::Update) {
                    self.expect_keyword(Keyword::Set)?;
                    Some(OnConflictAction::DoUpdate(self.parse_assignment_list()?))
                } else {
                    return Err(self.error("expected NOTHING or UPDATE after ON CONFLICT DO"));
                }
            } else if self.eat_ident_ci("DUPLICATE") {
                self.expect_keyword(Keyword::Key)?;
                self.expect_keyword(Keyword::Update)?;
                Some(OnConflictAction::DoUpdate(self.parse_assignment_list()?))
            } else {
                return Err(self.error("expected CONFLICT or DUPLICATE KEY after ON"));
            }
        } else {
            default_conflict
        };

        let returning = if self.eat_keyword(Keyword::Returning) {
            self.parse_projection_list()?
        } else {
            Vec::new()
        };

        Ok(InsertStmt {
            node_type: AstNodeType::InsertStmt,
            location,
            table,
            columns,
            source,
            on_conflict,
            returning,
        })
    }

    fn parse_assignment_list(&mut self) -> DqlResult<Vec<Assignment>> {
        let mut assignments = Vec::new();
        loop {
            let column = self.expect_identifier()?;
            self.expect(TokenMatcher::Eq)?;
            let value = self.parse_expr()?;
            assignments.push(Assignment { column, value });
            if self.matches(TokenMatcher::Comma) {
                self.advance();
            } else {
                break;
            }
        }
        Ok(assignments)
    }

    fn parse_update(&mut self) -> DqlResult<UpdateStmt> {
        self.expect_keyword(Keyword::Update)?;
        let location = self.previous().location;
        let table = self.parse_object_name()?;
        let alias = if self.eat_keyword(Keyword::As)
            || matches!(self.current().kind, TokenKind::Identifier(_))
        {
            Some(self.expect_identifier()?)
        } else {
            None
        };
        self.expect_keyword(Keyword::Set)?;
        let mut assignments = Vec::new();
        loop {
            let column = self.expect_identifier()?;
            self.expect(TokenMatcher::Eq)?;
            let value = self.parse_expr()?;
            assignments.push(Assignment { column, value });
            if self.matches(TokenMatcher::Comma) {
                self.advance();
            } else {
                break;
            }
        }
        let where_clause = if self.eat_keyword(Keyword::Where) {
            Some(WhereClause {
                node_type: AstNodeType::WhereClause,
                location: self.previous().location,
                predicate: self.parse_expr()?,
            })
        } else {
            None
        };
        let returning = if self.eat_keyword(Keyword::Returning) {
            self.parse_projection_list()?
        } else {
            Vec::new()
        };
        Ok(UpdateStmt {
            node_type: AstNodeType::UpdateStmt,
            location,
            table,
            alias,
            assignments,
            where_clause,
            returning,
        })
    }

    fn parse_delete(&mut self) -> DqlResult<DeleteStmt> {
        self.expect_keyword(Keyword::Delete)?;
        let location = self.previous().location;
        self.expect_keyword(Keyword::From)?;
        let table = self.parse_object_name()?;
        let alias = if self.eat_keyword(Keyword::As)
            || matches!(self.current().kind, TokenKind::Identifier(_))
        {
            Some(self.expect_identifier()?)
        } else {
            None
        };
        let where_clause = if self.eat_keyword(Keyword::Where) {
            Some(WhereClause {
                node_type: AstNodeType::WhereClause,
                location: self.previous().location,
                predicate: self.parse_expr()?,
            })
        } else {
            None
        };
        let returning = if self.eat_keyword(Keyword::Returning) {
            self.parse_projection_list()?
        } else {
            Vec::new()
        };
        Ok(DeleteStmt {
            node_type: AstNodeType::DeleteStmt,
            location,
            table,
            alias,
            where_clause,
            returning,
        })
    }

    fn parse_select(&mut self) -> DqlResult<SelectStmt> {
        self.enter_depth()?;
        let res = self.parse_select_inner();
        self.leave_depth();
        res
    }

    fn parse_select_inner(&mut self) -> DqlResult<SelectStmt> {
        let with = if self.eat_keyword(Keyword::With) {
            let _recursive = self.eat_keyword(Keyword::Recursive);
            let mut ctes = Vec::new();
            loop {
                let name = self.expect_identifier()?;
                let columns = if self.eat(TokenMatcher::LParen) {
                    let cols = self.parse_identifier_list()?;
                    self.expect(TokenMatcher::RParen)?;
                    cols
                } else {
                    Vec::new()
                };
                self.expect_keyword(Keyword::As)?;
                self.expect(TokenMatcher::LParen)?;
                let query = self.parse_select()?;
                self.expect(TokenMatcher::RParen)?;
                ctes.push(CteDef {
                    name,
                    columns,
                    query: Box::new(query),
                });
                if self.matches(TokenMatcher::Comma) {
                    self.advance();
                } else {
                    break;
                }
            }
            ctes
        } else {
            Vec::new()
        };

        let mut stmt = self.parse_select_core()?;
        stmt.with = with;

        // Parse optional set operations: UNION [ALL], INTERSECT, EXCEPT
        if let Some(op) = self.try_parse_set_op() {
            let right = self.parse_select_core()?;
            stmt.set_op = Some(Box::new(SetOpClause {
                op,
                right: Box::new(right),
            }));
            let mut cursor = stmt.set_op.as_mut().unwrap();
            let mut chain_len = 1usize;
            while let Some(next_op) = self.try_parse_set_op() {
                self.check_chain_len(chain_len)?;
                chain_len += 1;
                let next_right = self.parse_select_core()?;
                cursor.right.set_op = Some(Box::new(SetOpClause {
                    op: next_op,
                    right: Box::new(next_right),
                }));
                cursor = cursor.right.set_op.as_mut().unwrap();
            }
        }

        // Top-level ORDER BY / LIMIT apply to the whole query (including any set operations).
        if self.matches_keyword(Keyword::Order) {
            stmt.order_by = Some(self.parse_order_by()?);
        }
        if self.matches_keyword(Keyword::Limit) || self.matches_keyword(Keyword::Offset) {
            stmt.limit = Some(self.parse_limit_clause()?);
        }
        Ok(stmt)
    }

    fn try_parse_set_op(&mut self) -> Option<SetOperator> {
        if self.eat_keyword(Keyword::Union) {
            if self.eat_keyword(Keyword::All) {
                Some(SetOperator::UnionAll)
            } else {
                Some(SetOperator::Union)
            }
        } else if self.eat_keyword(Keyword::Intersect) {
            Some(SetOperator::Intersect)
        } else if self.eat_keyword(Keyword::Except) {
            Some(SetOperator::Except)
        } else {
            None
        }
    }

    fn parse_select_core(&mut self) -> DqlResult<SelectStmt> {
        self.expect_keyword(Keyword::Select)?;
        let location = self.previous().location;
        let distinct = self.eat_keyword(Keyword::Distinct);
        let projection = self.parse_projection_list()?;

        // FROM is optional (supports `SELECT 1 + 1`, `SELECT NOW()`, etc.)
        let from = if self.eat_keyword(Keyword::From) {
            Some(self.parse_from_clause()?)
        } else {
            None
        };
        let where_clause = if self.eat_keyword(Keyword::Where) {
            Some(WhereClause {
                node_type: AstNodeType::WhereClause,
                location: self.previous().location,
                predicate: self.parse_expr()?,
            })
        } else {
            None
        };
        let group_by = if self.eat_keyword(Keyword::Group) {
            let location = self.previous().location;
            self.expect_keyword(Keyword::By)?;
            Some(GroupByClause {
                node_type: AstNodeType::GroupByClause,
                location,
                expressions: self.parse_expr_list(TokenMatcher::ClauseBoundary)?,
            })
        } else {
            None
        };
        let having = if self.eat_keyword(Keyword::Having) {
            Some(HavingClause {
                node_type: AstNodeType::HavingClause,
                location: self.previous().location,
                predicate: self.parse_expr()?,
            })
        } else {
            None
        };
        Ok(SelectStmt {
            node_type: AstNodeType::SelectStmt,
            location,
            with: Vec::new(),
            distinct,
            projection,
            from,
            where_clause,
            group_by,
            having,
            set_op: None,
            order_by: None,
            limit: None,
        })
    }

    fn parse_projection_list(&mut self) -> DqlResult<Vec<SelectItem>> {
        let mut projection = Vec::new();
        loop {
            if self.eat(TokenMatcher::Star) {
                projection.push(SelectItem::Wildcard);
            } else if matches!(self.current().kind, TokenKind::Identifier(_))
                && self
                    .peek_token(1)
                    .is_some_and(|t| matches!(t.kind, TokenKind::Dot))
                && self
                    .peek_token(2)
                    .is_some_and(|t| matches!(t.kind, TokenKind::Star))
            {
                let qualifier = self.expect_identifier()?;
                self.advance(); // '.'
                self.advance(); // '*'
                projection.push(SelectItem::QualifiedWildcard(qualifier));
            } else {
                let expr = self.parse_expr()?;
                let alias = if self.eat_keyword(Keyword::As) {
                    Some(self.expect_identifier_or_alias()?)
                } else if matches!(self.current().kind, TokenKind::Identifier(_)) {
                    Some(self.expect_identifier()?)
                } else {
                    None
                };
                projection.push(SelectItem::Expr { expr, alias });
            }
            if self.matches(TokenMatcher::Comma) {
                self.advance();
            } else {
                break;
            }
        }
        Ok(projection)
    }

    fn parse_order_by(&mut self) -> DqlResult<OrderByClause> {
        let location = self.current().location;
        self.expect_keyword(Keyword::Order)?;
        self.expect_keyword(Keyword::By)?;
        let mut items = Vec::new();
        loop {
            let expr = self.parse_expr()?;
            let direction = if self.eat_keyword(Keyword::Desc) {
                SortDirection::Desc
            } else {
                self.eat_keyword(Keyword::Asc);
                SortDirection::Asc
            };
            let nulls_first = if self.eat_keyword(Keyword::Nulls) {
                if self.eat_keyword(Keyword::First) {
                    Some(true)
                } else if self.eat_keyword(Keyword::Last) {
                    Some(false)
                } else {
                    return Err(self.error("expected FIRST or LAST after NULLS"));
                }
            } else {
                None
            };
            items.push(OrderItem {
                expr,
                direction,
                nulls_first,
            });
            if self.matches(TokenMatcher::Comma) {
                self.advance();
            } else {
                break;
            }
        }
        Ok(OrderByClause {
            node_type: AstNodeType::OrderByClause,
            location,
            items,
        })
    }

    fn parse_limit_clause(&mut self) -> DqlResult<LimitClause> {
        if self.eat_keyword(Keyword::Limit) {
            let location = self.previous().location;
            let first = self.expect_usize()?;
            let (limit, offset) = if self.eat(TokenMatcher::Comma) {
                // MySQL syntax: LIMIT offset, count
                let count = self.expect_usize()?;
                (Some(count), first)
            } else if self.eat_keyword(Keyword::Offset) {
                (Some(first), self.expect_usize()?)
            } else {
                (Some(first), 0)
            };
            Ok(LimitClause {
                node_type: AstNodeType::LimitClause,
                location,
                limit,
                offset,
            })
        } else {
            self.expect_keyword(Keyword::Offset)?;
            let location = self.previous().location;
            let offset = self.expect_usize()?;
            let limit = if self.eat_keyword(Keyword::Limit) {
                Some(self.expect_usize()?)
            } else {
                None
            };
            Ok(LimitClause {
                node_type: AstNodeType::LimitClause,
                location,
                limit,
                offset,
            })
        }
    }

    fn parse_from_clause(&mut self) -> DqlResult<FromClause> {
        let location = self.current().location;
        let base = self.parse_table_factor()?;
        let mut joins = Vec::new();
        loop {
            if self.is_join_start() {
                joins.push(self.parse_join_clause()?);
            } else if self.eat(TokenMatcher::Comma) {
                // Implicit CROSS JOIN (`FROM a, b`)
                let jloc = self.previous().location;
                let table = self.parse_table_factor()?;
                joins.push(JoinClause {
                    node_type: AstNodeType::JoinClause,
                    location: jloc,
                    join_type: JoinType::Cross,
                    table,
                    condition: None,
                    using_columns: Vec::new(),
                });
            } else {
                break;
            }
        }
        Ok(FromClause {
            node_type: AstNodeType::FromClause,
            location,
            base,
            joins,
        })
    }

    fn parse_join_clause(&mut self) -> DqlResult<JoinClause> {
        let location = self.current().location;
        let join_type = if self.eat_keyword(Keyword::Inner) {
            self.expect_keyword(Keyword::Join)?;
            JoinType::Inner
        } else if self.eat_keyword(Keyword::Left) {
            self.eat_keyword(Keyword::Outer);
            self.expect_keyword(Keyword::Join)?;
            JoinType::Left
        } else if self.eat_keyword(Keyword::Right) {
            self.eat_keyword(Keyword::Outer);
            self.expect_keyword(Keyword::Join)?;
            JoinType::Right
        } else if self.eat_keyword(Keyword::Full) {
            self.eat_keyword(Keyword::Outer);
            self.expect_keyword(Keyword::Join)?;
            JoinType::Full
        } else if self.eat_keyword(Keyword::Cross) {
            self.expect_keyword(Keyword::Join)?;
            JoinType::Cross
        } else {
            self.expect_keyword(Keyword::Join)?;
            JoinType::Inner
        };
        let table = self.parse_table_factor()?;
        let (condition, using_columns) = if join_type == JoinType::Cross {
            (None, Vec::new())
        } else if self.eat_keyword(Keyword::Using) {
            self.expect(TokenMatcher::LParen)?;
            let cols = self.parse_identifier_list()?;
            self.expect(TokenMatcher::RParen)?;
            (None, cols)
        } else {
            self.expect_keyword(Keyword::On)?;
            (Some(self.parse_expr()?), Vec::new())
        };
        Ok(JoinClause {
            node_type: AstNodeType::JoinClause,
            location,
            join_type,
            table,
            condition,
            using_columns,
        })
    }

    fn parse_table_factor(&mut self) -> DqlResult<TableFactor> {
        if self.eat(TokenMatcher::LParen) {
            let query = self.parse_select()?;
            self.expect(TokenMatcher::RParen)?;
            self.eat_keyword(Keyword::As);
            let alias = self.expect_identifier()?;
            Ok(TableFactor::Derived {
                query: Box::new(query),
                alias,
            })
        } else {
            let name = self.parse_object_name()?;
            let alias = if self.eat_keyword(Keyword::As)
                || matches!(self.current().kind, TokenKind::Identifier(_))
            {
                Some(self.expect_identifier()?)
            } else {
                None
            };
            Ok(TableFactor::Table { name, alias })
        }
    }

    fn parse_column_def(&mut self) -> DqlResult<ColumnDef> {
        let (col, _) = self.parse_column_def_with_fks()?;
        Ok(col)
    }

    fn parse_column_def_with_fks(&mut self) -> DqlResult<(ColumnDef, Vec<TableConstraint>)> {
        let location = self.current().location;
        let name = self.expect_identifier()?;
        let (data_type, mut is_serial, max_len) = self.parse_data_type_full()?;
        let mut nullable = !is_serial;
        let mut default_value = None;
        let mut is_primary_key = false;
        let mut is_unique = false;
        let mut check_expr = None;
        let mut inline_fks = Vec::new();
        loop {
            if self.eat_keyword(Keyword::Not) {
                self.expect_keyword(Keyword::Null)?;
                nullable = false;
            } else if self.eat_keyword(Keyword::Null) {
                nullable = true;
            } else if self.eat_keyword(Keyword::Primary) {
                self.expect_keyword(Keyword::Key)?;
                is_primary_key = true;
                nullable = false;
                is_unique = true;
            } else if self.eat_keyword(Keyword::Unique) {
                is_unique = true;
            } else if self.eat_ident_ci("AUTO_INCREMENT") || self.eat_ident_ci("AUTOINCREMENT") {
                if !data_type.is_integer() {
                    return Err(self.error("AUTO_INCREMENT requires an integer column type"));
                }
                is_serial = true;
                nullable = false;
            } else if self.eat_keyword(Keyword::Default) {
                default_value = Some(self.parse_expr()?);
            } else if self.eat_keyword(Keyword::Check) {
                self.expect(TokenMatcher::LParen)?;
                check_expr = Some(self.parse_expr()?);
                self.expect(TokenMatcher::RParen)?;
            } else if self.eat_keyword(Keyword::References) {
                let ref_table = self.parse_object_name()?;
                let ref_columns = if self.eat(TokenMatcher::LParen) {
                    let rc = self.parse_identifier_list()?;
                    self.expect(TokenMatcher::RParen)?;
                    rc
                } else {
                    Vec::new()
                };
                let (on_delete, on_update) = self.parse_fk_actions()?;
                inline_fks.push(TableConstraint::ForeignKey {
                    columns: vec![name.clone()],
                    ref_table,
                    ref_columns,
                    on_delete,
                    on_update,
                });
            } else {
                break;
            }
        }
        Ok((
            ColumnDef {
                node_type: AstNodeType::ColumnDef,
                location,
                name,
                data_type,
                max_len,
                nullable,
                default_value,
                is_primary_key,
                is_unique,
                is_serial,
                check_expr,
            },
            inline_fks,
        ))
    }

    fn parse_fk_actions(&mut self) -> DqlResult<(ForeignKeyAction, ForeignKeyAction)> {
        let mut on_delete = ForeignKeyAction::NoAction;
        let mut on_update = ForeignKeyAction::NoAction;
        while self.eat_keyword(Keyword::On) {
            if self.eat_keyword(Keyword::Delete) {
                on_delete = self.parse_fk_action_kind()?;
            } else if self.eat_keyword(Keyword::Update) {
                on_update = self.parse_fk_action_kind()?;
            } else {
                return Err(self.error("expected DELETE or UPDATE after ON in foreign key"));
            }
        }
        Ok((on_delete, on_update))
    }

    fn parse_fk_action_kind(&mut self) -> DqlResult<ForeignKeyAction> {
        if self.eat_ident_ci("CASCADE") {
            Ok(ForeignKeyAction::Cascade)
        } else if self.eat_ident_ci("RESTRICT") {
            Ok(ForeignKeyAction::Restrict)
        } else if self.eat_keyword(Keyword::Set) {
            self.expect_keyword(Keyword::Null)?;
            Ok(ForeignKeyAction::SetNull)
        } else if self.eat_ident_ci("NO") {
            if !self.eat_ident_ci("ACTION") {
                return Err(self.error("expected ACTION after NO in foreign key"));
            }
            Ok(ForeignKeyAction::NoAction)
        } else {
            Err(self.error("expected CASCADE, RESTRICT, SET NULL, or NO ACTION"))
        }
    }

    fn eat_ident_ci(&mut self, expected: &str) -> bool {
        if matches!(&self.current().kind, TokenKind::Identifier(s) if s.eq_ignore_ascii_case(expected))
        {
            self.advance();
            true
        } else {
            false
        }
    }

    fn parse_data_type_with_len(&mut self) -> DqlResult<(DataType, Option<u32>)> {
        let (dt, _, max_len) = self.parse_data_type_full()?;
        Ok((dt, max_len))
    }

    fn parse_data_type_full(&mut self) -> DqlResult<(DataType, bool, Option<u32>)> {
        let mut name = match self.current().kind.clone() {
            TokenKind::Identifier(value) => {
                self.advance();
                value
            }
            TokenKind::Keyword(keyword) => {
                let text = format!("{:?}", keyword);
                self.advance();
                text
            }
            _ => return Err(self.error("expected data type name")),
        };
        if name.eq_ignore_ascii_case("VECTOR") {
            self.expect(TokenMatcher::LParen)?;
            let dim = self.expect_usize()?;
            self.expect(TokenMatcher::RParen)?;
            return Ok((DataType::Vector(dim), false, None));
        }
        // Handle `DOUBLE PRECISION`
        if name.eq_ignore_ascii_case("DOUBLE") {
            if matches!(&self.current().kind, TokenKind::Identifier(s) if s.eq_ignore_ascii_case("PRECISION"))
            {
                self.advance();
            }
            return Ok((DataType::Float64, false, None));
        }
        // Handle `CHARACTER VARYING[(n)]` / `CHAR VARYING[(n)]`
        if (name.eq_ignore_ascii_case("CHARACTER") || name.eq_ignore_ascii_case("CHAR"))
            && self.eat_ident_ci("VARYING")
        {
            name = "VARCHAR".to_string();
        }
        // Handle `NUMERIC` / `DECIMAL` with optional `(precision[, scale])`
        if name.eq_ignore_ascii_case("NUMERIC") || name.eq_ignore_ascii_case("DECIMAL") {
            if self.eat(TokenMatcher::LParen) {
                let p_usize = self.expect_usize()?;
                let s_usize = if self.eat(TokenMatcher::Comma) {
                    self.expect_usize()?
                } else {
                    0
                };
                self.expect(TokenMatcher::RParen)?;
                if p_usize == 0 || p_usize > crate::types::MAX_DECIMAL_PRECISION as usize {
                    return Err(self.error(&format!(
                        "NUMERIC precision must be between 1 and {}",
                        crate::types::MAX_DECIMAL_PRECISION
                    )));
                }
                if s_usize > p_usize {
                    return Err(self.error("NUMERIC scale cannot exceed precision"));
                }
                return Ok((DataType::Decimal(p_usize as u8, s_usize as u8), false, None));
            }
            return Ok((DataType::Decimal(0, 0), false, None));
        }
        let upper = name.to_ascii_uppercase();
        let is_char_type = matches!(
            upper.as_str(),
            "VARCHAR" | "CHAR" | "CHARACTER" | "NVARCHAR" | "BPCHAR"
        );
        // Handle optional length modifiers like VARCHAR(255), CHAR(10), INT(11)
        let mut max_len = None;
        if self.eat(TokenMatcher::LParen) {
            if is_char_type {
                let n = self.expect_usize()?;
                if n == 0 || n > u32::MAX as usize {
                    return Err(self.error("character type length must be >= 1"));
                }
                max_len = Some(n as u32);
                self.expect(TokenMatcher::RParen)?;
            } else {
                while !self.matches(TokenMatcher::RParen) && !self.is_eof() {
                    self.advance();
                }
                self.expect(TokenMatcher::RParen)?;
            }
        }
        let is_serial = matches!(
            upper.as_str(),
            "SERIAL" | "SERIAL4" | "BIGSERIAL" | "SERIAL8" | "SMALLSERIAL" | "SERIAL2"
        );
        let dt = DataType::parse(&name).ok_or_else(|| self.error("unsupported data type"))?;
        Ok((dt, is_serial, max_len))
    }

    // -------------------------------------------------------------------------
    // Stratified Expression Grammar (100% accurate SQL operator precedence!)
    // Lowest -> Highest:
    //   1. OR
    //   2. AND
    //   3. NOT
    //   4. Comparisons (=, !=, <, <=, >, >=, LIKE, ILIKE, IS, BETWEEN, IN)
    //   5. Concatenation (||) & Vector distances (<->, <=>)
    //   6. Additive (+, -)           [LEFT-ASSOCIATIVE]
    //   7. Multiplicative (*, /, %)  [LEFT-ASSOCIATIVE]
    //   8. Unary (+, -)
    //   9. Postfix (::TYPE)
    //  10. Primary (literals, identifiers, funcs, CASE, CAST, EXISTS, subqueries)
    // -------------------------------------------------------------------------

    fn parse_expr(&mut self) -> DqlResult<Expr> {
        self.parse_or()
    }

    fn parse_or(&mut self) -> DqlResult<Expr> {
        let mut expr = self.parse_and()?;
        let mut count = 0usize;
        while self.eat_keyword(Keyword::Or) {
            self.check_chain_len(count)?;
            count += 1;
            let location = self.previous().location;
            let right = self.parse_and()?;
            expr = make_binary(expr, BinaryOperator::Or, right, location);
        }
        Ok(expr)
    }

    fn parse_and(&mut self) -> DqlResult<Expr> {
        let mut expr = self.parse_not()?;
        let mut count = 0usize;
        while self.eat_keyword(Keyword::And) {
            self.check_chain_len(count)?;
            count += 1;
            let location = self.previous().location;
            let right = self.parse_not()?;
            expr = make_binary(expr, BinaryOperator::And, right, location);
        }
        Ok(expr)
    }

    fn parse_not(&mut self) -> DqlResult<Expr> {
        let mut not_locs: Vec<SourceLocation> = Vec::new();
        while self.eat_keyword(Keyword::Not) {
            let location = self.previous().location;
            if self.eat_keyword(Keyword::Exists) {
                let mut expr = self.parse_exists_tail(location, true)?;
                for loc in not_locs.into_iter().rev() {
                    expr = Expr::Unary(UnaryExpr {
                        node_type: AstNodeType::UnaryOp,
                        location: loc,
                        op: UnaryOperator::Not,
                        expr: Box::new(expr),
                    });
                }
                return Ok(expr);
            }
            if self.depth + not_locs.len() >= MAX_PARSE_DEPTH {
                return Err(dql_err!(
                    ErrorCode::StatementTooComplex,
                    "parser::depth",
                    "expression or query nesting depth exceeds limit ({})",
                    MAX_PARSE_DEPTH
                ));
            }
            not_locs.push(location);
        }
        let mut expr = self.parse_comparison()?;
        for loc in not_locs.into_iter().rev() {
            expr = Expr::Unary(UnaryExpr {
                node_type: AstNodeType::UnaryOp,
                location: loc,
                op: UnaryOperator::Not,
                expr: Box::new(expr),
            });
        }
        Ok(expr)
    }

    fn parse_like_tail(
        &mut self,
        expr: Expr,
        case_insensitive: bool,
        negated: bool,
        location: SourceLocation,
    ) -> DqlResult<Expr> {
        let right = self.parse_concat()?;
        let base = if self.eat_ident_ci("ESCAPE") {
            let esc = self.parse_concat()?;
            Expr::FuncCall(FuncCallExpr {
                node_type: AstNodeType::FuncCall,
                location,
                name: if case_insensitive {
                    "__ilike_escape".to_string()
                } else {
                    "__like_escape".to_string()
                },
                distinct: false,
                args: vec![expr, right, esc],
            })
        } else {
            make_binary(
                expr,
                if case_insensitive {
                    BinaryOperator::ILike
                } else {
                    BinaryOperator::Like
                },
                right,
                location,
            )
        };
        if negated {
            Ok(Expr::Unary(UnaryExpr {
                node_type: AstNodeType::UnaryOp,
                location,
                op: UnaryOperator::Not,
                expr: Box::new(base),
            }))
        } else {
            Ok(base)
        }
    }

    fn parse_comparison(&mut self) -> DqlResult<Expr> {
        let mut expr = self.parse_concat()?;
        let mut count = 0usize;
        loop {
            let location = self.current().location;
            let next = if self.eat(TokenMatcher::Eq) {
                let right = self.parse_concat()?;
                make_binary(expr, BinaryOperator::Eq, right, location)
            } else if self.eat(TokenMatcher::NotEq) {
                let right = self.parse_concat()?;
                make_binary(expr, BinaryOperator::NotEq, right, location)
            } else if self.eat(TokenMatcher::Lt) {
                let right = self.parse_concat()?;
                make_binary(expr, BinaryOperator::Lt, right, location)
            } else if self.eat(TokenMatcher::Lte) {
                let right = self.parse_concat()?;
                make_binary(expr, BinaryOperator::Lte, right, location)
            } else if self.eat(TokenMatcher::Gt) {
                let right = self.parse_concat()?;
                make_binary(expr, BinaryOperator::Gt, right, location)
            } else if self.eat(TokenMatcher::Gte) {
                let right = self.parse_concat()?;
                make_binary(expr, BinaryOperator::Gte, right, location)
            } else if self.eat_keyword(Keyword::Like) {
                self.parse_like_tail(expr, false, false, location)?
            } else if self.eat_keyword(Keyword::ILike) {
                self.parse_like_tail(expr, true, false, location)?
            } else if self.eat_keyword(Keyword::Is) {
                let negated = self.eat_keyword(Keyword::Not);
                let right = self.parse_concat()?;
                make_binary(
                    expr,
                    if negated {
                        BinaryOperator::IsNot
                    } else {
                        BinaryOperator::Is
                    },
                    right,
                    location,
                )
            } else if self.eat_keyword(Keyword::Between) {
                let low = self.parse_concat()?;
                self.expect_keyword(Keyword::And)?;
                let high = self.parse_concat()?;
                Expr::Between(BetweenExpr {
                    node_type: AstNodeType::BetweenExpr,
                    location,
                    expr: Box::new(expr),
                    low: Box::new(low),
                    high: Box::new(high),
                    negated: false,
                })
            } else if self.eat_keyword(Keyword::In) {
                self.parse_in_tail(expr, location, false)?
            } else if self.eat_keyword(Keyword::Not) {
                if self.eat_keyword(Keyword::Between) {
                    let low = self.parse_concat()?;
                    self.expect_keyword(Keyword::And)?;
                    let high = self.parse_concat()?;
                    Expr::Between(BetweenExpr {
                        node_type: AstNodeType::BetweenExpr,
                        location,
                        expr: Box::new(expr),
                        low: Box::new(low),
                        high: Box::new(high),
                        negated: true,
                    })
                } else if self.eat_keyword(Keyword::In) {
                    self.parse_in_tail(expr, location, true)?
                } else if self.eat_keyword(Keyword::Like) {
                    self.parse_like_tail(expr, false, true, location)?
                } else if self.eat_keyword(Keyword::ILike) {
                    self.parse_like_tail(expr, true, true, location)?
                } else {
                    self.pos -= 1;
                    break;
                }
            } else {
                break;
            };
            self.check_chain_len(count)?;
            count += 1;
            expr = next;
        }
        Ok(expr)
    }

    fn parse_in_tail(
        &mut self,
        expr: Expr,
        location: SourceLocation,
        negated: bool,
    ) -> DqlResult<Expr> {
        self.enter_depth()?;
        let res = (|| {
            self.expect(TokenMatcher::LParen)?;
            let source =
                if self.matches_keyword(Keyword::Select) || self.matches_keyword(Keyword::With) {
                    InListSource::Subquery(Box::new(self.parse_select()?))
                } else {
                    InListSource::ExprList(self.parse_expr_list(TokenMatcher::RParen)?)
                };
            self.expect(TokenMatcher::RParen)?;
            Ok(Expr::InList(InListExpr {
                node_type: AstNodeType::InListExpr,
                location,
                expr: Box::new(expr),
                source,
                negated,
            }))
        })();
        self.leave_depth();
        res
    }

    fn parse_concat(&mut self) -> DqlResult<Expr> {
        let mut expr = self.parse_additive()?;
        let mut count = 0usize;
        loop {
            let location = self.current().location;
            if self.eat(TokenMatcher::Concat) {
                self.check_chain_len(count)?;
                count += 1;
                let right = self.parse_additive()?;
                expr = make_binary(expr, BinaryOperator::Concat, right, location);
            } else if self.eat(TokenMatcher::L2Distance) {
                self.check_chain_len(count)?;
                count += 1;
                let right = self.parse_additive()?;
                expr = make_binary(expr, BinaryOperator::L2Distance, right, location);
            } else if self.eat(TokenMatcher::CosineDistance) {
                self.check_chain_len(count)?;
                count += 1;
                let right = self.parse_additive()?;
                expr = make_binary(expr, BinaryOperator::CosineDistance, right, location);
            } else {
                break;
            }
        }
        Ok(expr)
    }

    /// Fixed left-associative additive parser (`+`, `-`) calling `parse_multiplicative()`.
    fn parse_additive(&mut self) -> DqlResult<Expr> {
        let mut expr = self.parse_multiplicative()?;
        let mut count = 0usize;
        loop {
            let location = self.current().location;
            if self.eat(TokenMatcher::Plus) {
                self.check_chain_len(count)?;
                count += 1;
                let right = self.parse_multiplicative()?;
                expr = make_binary(expr, BinaryOperator::Add, right, location);
            } else if self.eat(TokenMatcher::Minus) {
                self.check_chain_len(count)?;
                count += 1;
                let right = self.parse_multiplicative()?;
                expr = make_binary(expr, BinaryOperator::Sub, right, location);
            } else {
                break;
            }
        }
        Ok(expr)
    }

    /// Fixed left-associative multiplicative parser (`*`, `/`, `%`) calling `parse_unary()`.
    fn parse_multiplicative(&mut self) -> DqlResult<Expr> {
        let mut expr = self.parse_unary()?;
        let mut count = 0usize;
        loop {
            let location = self.current().location;
            if self.eat(TokenMatcher::Star) {
                self.check_chain_len(count)?;
                count += 1;
                let right = self.parse_unary()?;
                expr = make_binary(expr, BinaryOperator::Mul, right, location);
            } else if self.eat(TokenMatcher::Slash) {
                self.check_chain_len(count)?;
                count += 1;
                let right = self.parse_unary()?;
                expr = make_binary(expr, BinaryOperator::Div, right, location);
            } else if self.eat(TokenMatcher::Percent) {
                self.check_chain_len(count)?;
                count += 1;
                let right = self.parse_unary()?;
                expr = make_binary(expr, BinaryOperator::Mod, right, location);
            } else {
                break;
            }
        }
        Ok(expr)
    }

    fn parse_unary(&mut self) -> DqlResult<Expr> {
        let mut ops: Vec<(UnaryOperator, SourceLocation)> = Vec::new();
        loop {
            let location = self.current().location;
            let op = if self.eat(TokenMatcher::Plus) {
                UnaryOperator::Plus
            } else if self.eat(TokenMatcher::Minus) {
                UnaryOperator::Minus
            } else {
                break;
            };
            if self.depth + ops.len() >= MAX_PARSE_DEPTH {
                return Err(dql_err!(
                    ErrorCode::StatementTooComplex,
                    "parser::depth",
                    "expression or query nesting depth exceeds limit ({})",
                    MAX_PARSE_DEPTH
                ));
            }
            ops.push((op, location));
        }
        let mut expr = self.parse_postfix()?;
        for (op, location) in ops.into_iter().rev() {
            expr = Expr::Unary(UnaryExpr {
                node_type: AstNodeType::UnaryOp,
                location,
                op,
                expr: Box::new(expr),
            });
        }
        Ok(expr)
    }

    fn parse_postfix(&mut self) -> DqlResult<Expr> {
        let mut expr = self.parse_primary()?;
        let mut count = 0usize;
        while self.eat(TokenMatcher::Cast) {
            self.check_chain_len(count)?;
            count += 1;
            let location = self.previous().location;
            let (data_type, max_len) = self.parse_data_type_with_len()?;
            expr = Expr::Cast(CastExpr {
                node_type: AstNodeType::CastExpr,
                location,
                expr: Box::new(expr),
                data_type,
                max_len,
            });
        }
        Ok(expr)
    }

    fn parse_primary(&mut self) -> DqlResult<Expr> {
        let token = self.current().clone();
        match token.kind {
            TokenKind::Integer(value) => {
                self.advance();
                let scalar = if let Ok(v) = i32::try_from(value) {
                    ScalarValue::Int32(v)
                } else {
                    ScalarValue::Int64(value)
                };
                Ok(Expr::Literal(LiteralExpr {
                    node_type: AstNodeType::Literal,
                    location: token.location,
                    value: scalar,
                }))
            }
            TokenKind::Decimal(text) => {
                self.advance();
                let (mantissa, scale) = crate::types::parse_decimal(&text)?;
                Ok(Expr::Literal(LiteralExpr {
                    node_type: AstNodeType::Literal,
                    location: token.location,
                    value: ScalarValue::Decimal(mantissa, scale),
                }))
            }
            TokenKind::Float(value) => {
                self.advance();
                Ok(Expr::Literal(LiteralExpr {
                    node_type: AstNodeType::Literal,
                    location: token.location,
                    value: ScalarValue::Float64(value),
                }))
            }
            TokenKind::String(value) => {
                self.advance();
                Ok(Expr::Literal(LiteralExpr {
                    node_type: AstNodeType::Literal,
                    location: token.location,
                    value: ScalarValue::Text(value),
                }))
            }
            TokenKind::Parameter(idx) => {
                self.advance();
                Ok(Expr::Parameter(idx))
            }
            TokenKind::Keyword(Keyword::True) => {
                self.advance();
                Ok(Expr::Literal(LiteralExpr {
                    node_type: AstNodeType::Literal,
                    location: token.location,
                    value: ScalarValue::Bool(true),
                }))
            }
            TokenKind::Keyword(Keyword::False) => {
                self.advance();
                Ok(Expr::Literal(LiteralExpr {
                    node_type: AstNodeType::Literal,
                    location: token.location,
                    value: ScalarValue::Bool(false),
                }))
            }
            TokenKind::Keyword(Keyword::Null) => {
                self.advance();
                Ok(Expr::Literal(LiteralExpr {
                    node_type: AstNodeType::Literal,
                    location: token.location,
                    value: ScalarValue::Null,
                }))
            }
            TokenKind::Keyword(Keyword::Default) => {
                self.advance();
                Ok(Expr::Default)
            }
            TokenKind::Keyword(Keyword::Case) => {
                self.enter_depth()?;
                let res = self.parse_case_expr();
                self.leave_depth();
                res
            }
            TokenKind::Keyword(Keyword::Cast) => {
                self.enter_depth()?;
                let res = self.parse_cast_expr();
                self.leave_depth();
                res
            }
            TokenKind::Keyword(Keyword::Exists) => {
                self.advance();
                self.parse_exists_tail(token.location, false)
            }
            TokenKind::Keyword(Keyword::Values)
                if self
                    .peek_token(1)
                    .is_some_and(|t| matches!(t.kind, TokenKind::LParen)) =>
            {
                // MySQL `ON DUPLICATE KEY UPDATE col = VALUES(col)` -> `EXCLUDED.col`
                self.advance();
                self.expect(TokenMatcher::LParen)?;
                let col = self.expect_identifier()?;
                self.expect(TokenMatcher::RParen)?;
                Ok(Expr::ColumnRef(ColumnRefExpr {
                    node_type: AstNodeType::ColumnRef,
                    location: token.location,
                    parts: vec!["excluded".to_string(), col],
                }))
            }
            TokenKind::Keyword(Keyword::If)
                if self
                    .peek_token(1)
                    .is_some_and(|t| matches!(t.kind, TokenKind::LParen)) =>
            {
                self.advance();
                self.parse_func_call_args("IF".to_string(), token.location)
            }
            TokenKind::Keyword(Keyword::Left) | TokenKind::Keyword(Keyword::Right)
                if self
                    .peek_token(1)
                    .is_some_and(|t| matches!(t.kind, TokenKind::LParen)) =>
            {
                let name = match token.kind {
                    TokenKind::Keyword(Keyword::Left) => "LEFT".to_string(),
                    TokenKind::Keyword(Keyword::Right) => "RIGHT".to_string(),
                    _ => unreachable!(),
                };
                self.advance();
                self.parse_func_call_args(name, token.location)
            }
            TokenKind::LBracket => self.parse_vector_literal(),
            TokenKind::Identifier(_) => self.parse_identifier_expr(),
            TokenKind::LParen => {
                self.enter_depth()?;
                self.advance();
                let res = if self.matches_keyword(Keyword::Select)
                    || self.matches_keyword(Keyword::With)
                {
                    self.parse_select().and_then(|select| {
                        self.expect(TokenMatcher::RParen)?;
                        Ok(Expr::Subquery(SubqueryExpr {
                            node_type: AstNodeType::SubqueryExpr,
                            location: token.location,
                            query: Box::new(select),
                        }))
                    })
                } else {
                    self.parse_expr().and_then(|expr| {
                        self.expect(TokenMatcher::RParen)?;
                        Ok(expr)
                    })
                };
                self.leave_depth();
                res
            }
            _ => Err(self.error("unexpected token in expression")),
        }
    }

    fn parse_case_expr(&mut self) -> DqlResult<Expr> {
        let location = self.current().location;
        self.expect_keyword(Keyword::Case)?;
        let operand = if !self.matches_keyword(Keyword::When) {
            Some(Box::new(self.parse_expr()?))
        } else {
            None
        };
        let mut when_clauses = Vec::new();
        while self.eat_keyword(Keyword::When) {
            let cond = self.parse_expr()?;
            self.expect_keyword(Keyword::Then)?;
            let res = self.parse_expr()?;
            when_clauses.push((cond, res));
        }
        if when_clauses.is_empty() {
            return Err(self.error("CASE expression requires at least one WHEN clause"));
        }
        let else_clause = if self.eat_keyword(Keyword::Else) {
            Some(Box::new(self.parse_expr()?))
        } else {
            None
        };
        self.expect_keyword(Keyword::End)?;
        Ok(Expr::Case(CaseExpr {
            node_type: AstNodeType::CaseExpr,
            location,
            operand,
            when_clauses,
            else_clause,
        }))
    }

    fn parse_cast_expr(&mut self) -> DqlResult<Expr> {
        let location = self.current().location;
        self.expect_keyword(Keyword::Cast)?;
        self.expect(TokenMatcher::LParen)?;
        let expr = self.parse_expr()?;
        self.expect_keyword(Keyword::As)?;
        let (data_type, max_len) = self.parse_data_type_with_len()?;
        self.expect(TokenMatcher::RParen)?;
        Ok(Expr::Cast(CastExpr {
            node_type: AstNodeType::CastExpr,
            location,
            expr: Box::new(expr),
            data_type,
            max_len,
        }))
    }

    fn parse_exists_tail(&mut self, location: SourceLocation, negated: bool) -> DqlResult<Expr> {
        self.expect(TokenMatcher::LParen)?;
        let query = self.parse_select()?;
        self.expect(TokenMatcher::RParen)?;
        Ok(Expr::Exists(ExistsExpr {
            node_type: AstNodeType::ExistsExpr,
            location,
            query: Box::new(query),
            negated,
        }))
    }

    fn parse_vector_literal(&mut self) -> DqlResult<Expr> {
        let location = self.current().location;
        self.expect(TokenMatcher::LBracket)?;
        let mut vals = Vec::new();
        while !self.matches(TokenMatcher::RBracket) {
            let neg = self.eat(TokenMatcher::Minus);
            let num = match &self.current().kind {
                TokenKind::Float(f) => {
                    let f = *f;
                    self.advance();
                    f as f32
                }
                TokenKind::Decimal(s) => {
                    let f: f32 = s
                        .parse()
                        .map_err(|_| self.error("invalid float literal inside vector [...]"))?;
                    self.advance();
                    f
                }
                TokenKind::Integer(i) => {
                    let i = *i;
                    self.advance();
                    i as f32
                }
                _ => return Err(self.error("expected numeric literal inside vector [...]")),
            };
            vals.push(if neg { -num } else { num });
            if self.matches(TokenMatcher::Comma) {
                self.advance();
            } else {
                break;
            }
        }
        self.expect(TokenMatcher::RBracket)?;
        Ok(Expr::Literal(LiteralExpr {
            node_type: AstNodeType::Literal,
            location,
            value: ScalarValue::Vector(vals),
        }))
    }

    fn parse_identifier_expr(&mut self) -> DqlResult<Expr> {
        let location = self.current().location;
        let first = self.expect_identifier()?;
        if self.matches(TokenMatcher::LParen) {
            return self.parse_func_call_args(first, location);
        }
        if !self.matches(TokenMatcher::Dot) && first.eq_ignore_ascii_case("CURRENT_USER") {
            return Ok(Expr::FuncCall(FuncCallExpr {
                node_type: AstNodeType::FuncCall,
                location,
                name: "CURRENT_USER".to_string(),
                distinct: false,
                args: Vec::new(),
            }));
        }
        let mut parts = vec![first];
        while self.eat(TokenMatcher::Dot) {
            parts.push(self.expect_identifier()?);
        }
        Ok(Expr::ColumnRef(ColumnRefExpr {
            node_type: AstNodeType::ColumnRef,
            location,
            parts,
        }))
    }

    fn parse_func_call_args(&mut self, name: String, location: SourceLocation) -> DqlResult<Expr> {
        self.enter_depth()?;
        let res = self.parse_func_call_args_inner(name, location);
        self.leave_depth();
        res
    }

    fn parse_func_call_args_inner(
        &mut self,
        name: String,
        location: SourceLocation,
    ) -> DqlResult<Expr> {
        self.expect(TokenMatcher::LParen)?;
        let mut distinct = false;
        let args = if self.matches(TokenMatcher::RParen) {
            Vec::new()
        } else if self.eat(TokenMatcher::Star) {
            // Supports COUNT(*) cleanly!
            vec![Expr::Wildcard]
        } else {
            distinct = self.eat_keyword(Keyword::Distinct);
            self.parse_expr_list(TokenMatcher::RParen)?
        };
        self.expect(TokenMatcher::RParen)?;
        let func = FuncCallExpr {
            node_type: AstNodeType::FuncCall,
            location,
            name,
            distinct,
            args,
        };
        if self.eat_keyword(Keyword::Over) {
            self.expect(TokenMatcher::LParen)?;
            let partition_by = if self.eat_keyword(Keyword::Partition) {
                self.expect_keyword(Keyword::By)?;
                self.parse_expr_list(TokenMatcher::ClauseBoundary)?
            } else {
                Vec::new()
            };
            let order_by = if self.matches_keyword(Keyword::Order) {
                self.parse_order_by()?.items
            } else {
                Vec::new()
            };
            self.expect(TokenMatcher::RParen)?;
            return Ok(Expr::Window(WindowExpr {
                node_type: AstNodeType::WindowExpr,
                location,
                func,
                over: WindowSpec {
                    partition_by,
                    order_by,
                },
            }));
        }
        Ok(Expr::FuncCall(func))
    }

    fn token_text(&self, kind: &TokenKind) -> String {
        match kind {
            TokenKind::Identifier(s) | TokenKind::String(s) | TokenKind::Decimal(s) => s.clone(),
            TokenKind::Keyword(kw) => format!("{:?}", kw).to_ascii_lowercase(),
            TokenKind::Integer(n) => n.to_string(),
            TokenKind::Float(f) => f.to_string(),
            TokenKind::Eq => "=".to_string(),
            other => format!("{:?}", other),
        }
    }

    fn parse_object_name(&mut self) -> DqlResult<ObjectName> {
        let mut parts = vec![self.expect_identifier()?];
        while self.eat(TokenMatcher::Dot) {
            parts.push(self.expect_identifier()?);
        }
        Ok(ObjectName::new(parts))
    }

    fn parse_expr_list(&mut self, terminator: TokenMatcher) -> DqlResult<Vec<Expr>> {
        let mut exprs = Vec::new();
        while !self.matches(terminator) && !self.is_eof() {
            if matches!(terminator, TokenMatcher::ClauseBoundary) && self.is_clause_boundary() {
                break;
            }
            exprs.push(self.parse_expr()?);
            if self.matches(TokenMatcher::Comma) {
                self.advance();
            } else {
                break;
            }
        }
        Ok(exprs)
    }

    fn parse_identifier_list(&mut self) -> DqlResult<Vec<String>> {
        let mut items = Vec::new();
        loop {
            items.push(self.expect_identifier()?);
            if self.matches(TokenMatcher::Comma) {
                self.advance();
            } else {
                break;
            }
        }
        Ok(items)
    }

    fn expect_identifier(&mut self) -> DqlResult<String> {
        match self.current().kind.clone() {
            TokenKind::Identifier(value) => {
                self.advance();
                Ok(value)
            }
            _ => Err(self.error("expected identifier")),
        }
    }

    fn expect_identifier_or_alias(&mut self) -> DqlResult<String> {
        match self.current().kind.clone() {
            TokenKind::Identifier(value) => {
                self.advance();
                Ok(value)
            }
            TokenKind::Keyword(kw) => {
                self.advance();
                Ok(format!("{:?}", kw).to_ascii_lowercase())
            }
            _ => Err(self.error("expected alias identifier")),
        }
    }

    fn expect_usize(&mut self) -> DqlResult<usize> {
        match self.current().kind.clone() {
            TokenKind::Integer(value) if value >= 0 => {
                self.advance();
                Ok(value as usize)
            }
            _ => Err(self.error("expected non-negative integer")),
        }
    }

    fn expect_keyword(&mut self, keyword: Keyword) -> DqlResult<()> {
        if self.eat_keyword(keyword) {
            Ok(())
        } else {
            Err(self.error(&format!("expected keyword {:?}", keyword)))
        }
    }

    fn expect(&mut self, matcher: TokenMatcher) -> DqlResult<()> {
        if self.eat(matcher) {
            Ok(())
        } else {
            Err(self.error("unexpected token"))
        }
    }

    fn eat_keyword(&mut self, keyword: Keyword) -> bool {
        if self.matches_keyword(keyword) {
            self.advance();
            true
        } else {
            false
        }
    }

    fn matches_keyword(&self, keyword: Keyword) -> bool {
        matches!(self.current().kind, TokenKind::Keyword(k) if k == keyword)
    }

    fn eat(&mut self, matcher: TokenMatcher) -> bool {
        if self.matches(matcher) {
            self.advance();
            true
        } else {
            false
        }
    }

    fn matches(&self, matcher: TokenMatcher) -> bool {
        matcher.matches(&self.current().kind, self)
    }

    fn is_join_start(&self) -> bool {
        matches!(
            self.current().kind,
            TokenKind::Keyword(Keyword::Join)
                | TokenKind::Keyword(Keyword::Inner)
                | TokenKind::Keyword(Keyword::Left)
                | TokenKind::Keyword(Keyword::Right)
                | TokenKind::Keyword(Keyword::Full)
                | TokenKind::Keyword(Keyword::Cross)
        )
    }

    fn is_clause_boundary(&self) -> bool {
        matches!(
            self.current().kind,
            TokenKind::Keyword(Keyword::From)
                | TokenKind::Keyword(Keyword::Where)
                | TokenKind::Keyword(Keyword::Group)
                | TokenKind::Keyword(Keyword::Having)
                | TokenKind::Keyword(Keyword::Order)
                | TokenKind::Keyword(Keyword::Limit)
                | TokenKind::Keyword(Keyword::Offset)
                | TokenKind::Keyword(Keyword::Union)
                | TokenKind::Keyword(Keyword::Intersect)
                | TokenKind::Keyword(Keyword::Except)
                | TokenKind::Keyword(Keyword::Join)
                | TokenKind::Keyword(Keyword::Inner)
                | TokenKind::Keyword(Keyword::Left)
                | TokenKind::Keyword(Keyword::Right)
                | TokenKind::Keyword(Keyword::Full)
                | TokenKind::Keyword(Keyword::Cross)
                | TokenKind::Keyword(Keyword::On)
                | TokenKind::Keyword(Keyword::Returning)
                | TokenKind::Semicolon
                | TokenKind::Eof
                | TokenKind::RParen
        )
    }

    #[inline]
    fn current(&self) -> &Token {
        self.tokens.get(self.pos).expect("token exists")
    }

    #[inline]
    fn peek_token(&self, offset: usize) -> Option<&Token> {
        self.tokens.get(self.pos + offset)
    }

    #[inline]
    fn previous(&self) -> &Token {
        self.tokens
            .get(self.pos.saturating_sub(1))
            .expect("previous token exists")
    }

    #[inline]
    fn advance(&mut self) {
        if !self.is_eof() {
            self.pos += 1;
        }
    }

    #[inline]
    fn is_eof(&self) -> bool {
        matches!(self.current().kind, TokenKind::Eof)
    }

    fn error(&self, message: &str) -> crate::error::DqlError {
        dql_err!(
            ErrorCode::ParseError,
            "parser",
            "{} at line {}, column {} (got {:?})",
            message,
            self.current().location.line,
            self.current().location.column,
            self.current().kind
        )
    }
}

fn make_binary(left: Expr, op: BinaryOperator, right: Expr, location: SourceLocation) -> Expr {
    Expr::Binary(BinaryExpr {
        node_type: AstNodeType::BinaryOp,
        location,
        left: Box::new(left),
        op,
        right: Box::new(right),
    })
}

#[derive(Clone, Copy)]
enum TokenMatcher {
    Eq,
    NotEq,
    Lt,
    Gt,
    Lte,
    Gte,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Concat,
    Cast,
    L2Distance,
    CosineDistance,
    LParen,
    RParen,
    LBracket,
    RBracket,
    Comma,
    Semicolon,
    Dot,
    ClauseBoundary,
}

impl TokenMatcher {
    fn matches(self, kind: &TokenKind, parser: &Parser) -> bool {
        match self {
            Self::Eq => matches!(kind, TokenKind::Eq),
            Self::NotEq => matches!(kind, TokenKind::NotEq),
            Self::Lt => matches!(kind, TokenKind::Lt),
            Self::Gt => matches!(kind, TokenKind::Gt),
            Self::Lte => matches!(kind, TokenKind::Lte),
            Self::Gte => matches!(kind, TokenKind::Gte),
            Self::Plus => matches!(kind, TokenKind::Plus),
            Self::Minus => matches!(kind, TokenKind::Minus),
            Self::Star => matches!(kind, TokenKind::Star),
            Self::Slash => matches!(kind, TokenKind::Slash),
            Self::Percent => matches!(kind, TokenKind::Percent),
            Self::Concat => matches!(kind, TokenKind::Concat),
            Self::Cast => matches!(kind, TokenKind::Cast),
            Self::L2Distance => matches!(kind, TokenKind::L2Distance),
            Self::CosineDistance => matches!(kind, TokenKind::CosineDistance),
            Self::LParen => matches!(kind, TokenKind::LParen),
            Self::RParen => matches!(kind, TokenKind::RParen),
            Self::LBracket => matches!(kind, TokenKind::LBracket),
            Self::RBracket => matches!(kind, TokenKind::RBracket),
            Self::Comma => matches!(kind, TokenKind::Comma),
            Self::Semicolon => matches!(kind, TokenKind::Semicolon),
            Self::Dot => matches!(kind, TokenKind::Dot),
            Self::ClauseBoundary => parser.is_clause_boundary(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixes_arithmetic_operator_precedence_and_associativity() {
        // 2 * 3 + 4 MUST parse as (2 * 3) + 4, NOT 2 * (3 + 4)!
        let stmts = parse_sql("SELECT 2 * 3 + 4, 10 - 3 - 2").unwrap();
        let Statement::Select(sel) = &stmts[0] else {
            panic!("expected select");
        };
        assert!(sel.from.is_none());
        match &sel.projection[0] {
            SelectItem::Expr {
                expr: Expr::Binary(top),
                ..
            } => {
                assert_eq!(top.op, BinaryOperator::Add);
                assert!(matches!(
                    *top.left,
                    Expr::Binary(BinaryExpr {
                        op: BinaryOperator::Mul,
                        ..
                    })
                ));
            }
            other => panic!("unexpected AST: {:?}", other),
        }
        // 10 - 3 - 2 MUST parse left-associatively as (10 - 3) - 2!
        match &sel.projection[1] {
            SelectItem::Expr {
                expr: Expr::Binary(top),
                ..
            } => {
                assert_eq!(top.op, BinaryOperator::Sub);
                assert!(matches!(
                    *top.left,
                    Expr::Binary(BinaryExpr {
                        op: BinaryOperator::Sub,
                        ..
                    })
                ));
            }
            other => panic!("unexpected AST: {:?}", other),
        }
    }

    #[test]
    fn parses_count_star_case_cast_cte_union_and_explain() {
        let sql = "WITH high AS (SELECT id FROM orders WHERE total > 10) SELECT COUNT(*), COUNT(DISTINCT id), CASE WHEN id > 5 THEN CAST(id AS TEXT) ELSE 'low' END FROM high UNION ALL SELECT 1, 2, 'x' ORDER BY 1 DESC LIMIT 5;";
        let stmts = parse_sql(sql).unwrap();
        assert_eq!(stmts.len(), 1);
        let Statement::Select(sel) = &stmts[0] else {
            panic!("expected select");
        };
        assert_eq!(sel.with.len(), 1);
        assert!(sel.set_op.is_some());
        assert!(sel.order_by.is_some());
        assert!(sel.limit.is_some());

        let ex = parse_sql("EXPLAIN ANALYZE SELECT 1 + 1;").unwrap();
        assert!(matches!(
            ex[0],
            Statement::Explain(ExplainStmt { analyze: true, .. })
        ));
    }
}
