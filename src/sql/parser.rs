use crate::{
    dql_err,
    error::{DqlResult, ErrorCode},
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

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
}

impl Parser {
    fn new(tokens: Vec<Token>) -> Self {
        Self { tokens, pos: 0 }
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
            }
        }
        Ok(statements)
    }

    fn parse_statement(&mut self) -> DqlResult<Statement> {
        match self.current().kind.clone() {
            TokenKind::Keyword(Keyword::Create) => self.parse_create(),
            TokenKind::Keyword(Keyword::Drop) => self.parse_drop(),
            TokenKind::Keyword(Keyword::Alter) => {
                self.parse_alter_table().map(Statement::AlterTable)
            }
            TokenKind::Keyword(Keyword::Insert) => self.parse_insert().map(Statement::Insert),
            TokenKind::Keyword(Keyword::Update) => self.parse_update().map(Statement::Update),
            TokenKind::Keyword(Keyword::Delete) => self.parse_delete().map(Statement::Delete),
            TokenKind::Keyword(Keyword::Select) => self.parse_select().map(Statement::Select),
            TokenKind::Keyword(Keyword::Begin) => {
                let location = self.current().location;
                self.advance();
                Ok(Statement::Begin(BeginStmt {
                    node_type: AstNodeType::BeginStmt,
                    location,
                }))
            }
            TokenKind::Keyword(Keyword::Commit) => {
                let location = self.current().location;
                self.advance();
                Ok(Statement::Commit(CommitStmt {
                    node_type: AstNodeType::CommitStmt,
                    location,
                }))
            }
            TokenKind::Keyword(Keyword::Rollback) => {
                let location = self.current().location;
                self.advance();
                Ok(Statement::Rollback(RollbackStmt {
                    node_type: AstNodeType::RollbackStmt,
                    location,
                }))
            }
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
            _ => Err(self.error("unexpected start of statement")),
        }
    }

    fn parse_create(&mut self) -> DqlResult<Statement> {
        self.expect_keyword(Keyword::Create)?;
        let location = self.previous().location;
        let unique = self.eat_keyword(Keyword::Unique);
        match self.current().kind.clone() {
            TokenKind::Keyword(Keyword::Table) => {
                self.advance();
                let name = self.parse_object_name()?;
                self.expect(TokenMatcher::LParen)?;
                let mut columns = Vec::new();
                while !self.matches(TokenMatcher::RParen) {
                    columns.push(self.parse_column_def()?);
                    if self.matches(TokenMatcher::Comma) {
                        self.advance();
                    } else {
                        break;
                    }
                }
                self.expect(TokenMatcher::RParen)?;
                Ok(Statement::CreateTable(CreateTableStmt {
                    node_type: AstNodeType::CreateTableStmt,
                    location,
                    name,
                    columns,
                }))
            }
            TokenKind::Keyword(Keyword::Index) => {
                self.advance();
                let name = self.expect_identifier()?;
                self.expect_keyword(Keyword::On)?;
                let table = self.parse_object_name()?;
                self.expect(TokenMatcher::LParen)?;
                let columns = self.parse_identifier_list()?;
                self.expect(TokenMatcher::RParen)?;
                Ok(Statement::CreateIndex(CreateIndexStmt {
                    node_type: AstNodeType::CreateIndexStmt,
                    location,
                    name,
                    table,
                    columns,
                    is_unique: unique,
                }))
            }
            _ => Err(self.error("expected TABLE or INDEX after CREATE")),
        }
    }

    fn parse_drop(&mut self) -> DqlResult<Statement> {
        self.expect_keyword(Keyword::Drop)?;
        let location = self.previous().location;
        match self.current().kind.clone() {
            TokenKind::Keyword(Keyword::Table) => {
                self.advance();
                Ok(Statement::DropTable(DropTableStmt {
                    node_type: AstNodeType::DropTableStmt,
                    location,
                    name: self.parse_object_name()?,
                }))
            }
            TokenKind::Keyword(Keyword::Index) => {
                self.advance();
                Ok(Statement::DropIndex(DropIndexStmt {
                    node_type: AstNodeType::DropIndexStmt,
                    location,
                    name: self.expect_identifier()?,
                }))
            }
            _ => Err(self.error("expected TABLE or INDEX after DROP")),
        }
    }

    fn parse_alter_table(&mut self) -> DqlResult<AlterTableStmt> {
        self.expect_keyword(Keyword::Alter)?;
        let location = self.previous().location;
        self.expect_keyword(Keyword::Table)?;
        let name = self.parse_object_name()?;
        let action = if self.eat_keyword(Keyword::Add) {
            self.eat_keyword(Keyword::Column);
            AlterTableAction::AddColumn(self.parse_column_def()?)
        } else if self.eat_keyword(Keyword::Drop) {
            self.eat_keyword(Keyword::Column);
            AlterTableAction::DropColumn(self.expect_identifier()?)
        } else if self.eat_keyword(Keyword::Rename) {
            self.eat_keyword(Keyword::Column);
            let old_name = self.expect_identifier()?;
            self.expect_keyword(Keyword::To)?;
            let new_name = self.expect_identifier()?;
            AlterTableAction::RenameColumn { old_name, new_name }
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
        self.expect_keyword(Keyword::Into)?;
        let table = self.parse_object_name()?;
        let columns = if self.eat(TokenMatcher::LParen) {
            let cols = self.parse_identifier_list()?;
            self.expect(TokenMatcher::RParen)?;
            cols
        } else {
            Vec::new()
        };
        self.expect_keyword(Keyword::Values)?;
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
        Ok(InsertStmt {
            node_type: AstNodeType::InsertStmt,
            location,
            table,
            columns,
            values,
        })
    }

    fn parse_update(&mut self) -> DqlResult<UpdateStmt> {
        self.expect_keyword(Keyword::Update)?;
        let location = self.previous().location;
        let table = self.parse_object_name()?;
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
        Ok(UpdateStmt {
            node_type: AstNodeType::UpdateStmt,
            location,
            table,
            assignments,
            where_clause,
        })
    }

    fn parse_delete(&mut self) -> DqlResult<DeleteStmt> {
        self.expect_keyword(Keyword::Delete)?;
        let location = self.previous().location;
        self.expect_keyword(Keyword::From)?;
        let table = self.parse_object_name()?;
        let where_clause = if self.eat_keyword(Keyword::Where) {
            Some(WhereClause {
                node_type: AstNodeType::WhereClause,
                location: self.previous().location,
                predicate: self.parse_expr()?,
            })
        } else {
            None
        };
        Ok(DeleteStmt {
            node_type: AstNodeType::DeleteStmt,
            location,
            table,
            where_clause,
        })
    }

    fn parse_select(&mut self) -> DqlResult<SelectStmt> {
        self.expect_keyword(Keyword::Select)?;
        let location = self.previous().location;
        let distinct = self.eat_keyword(Keyword::Distinct);
        let mut projection = Vec::new();
        loop {
            if self.eat(TokenMatcher::Star) {
                projection.push(SelectItem::Wildcard);
            } else {
                let expr = self.parse_expr()?;
                let alias = if self.eat_keyword(Keyword::As) {
                    Some(self.expect_identifier()?)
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
        self.expect_keyword(Keyword::From)?;
        let from = self.parse_from_clause()?;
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
        let order_by = if self.eat_keyword(Keyword::Order) {
            let location = self.previous().location;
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
                items.push(OrderItem { expr, direction });
                if self.matches(TokenMatcher::Comma) {
                    self.advance();
                } else {
                    break;
                }
            }
            Some(OrderByClause {
                node_type: AstNodeType::OrderByClause,
                location,
                items,
            })
        } else {
            None
        };
        let limit = if self.eat_keyword(Keyword::Limit) {
            let location = self.previous().location;
            let limit = Some(self.expect_usize()?);
            let offset = if self.eat_keyword(Keyword::Offset) {
                self.expect_usize()?
            } else {
                0
            };
            Some(LimitClause {
                node_type: AstNodeType::LimitClause,
                location,
                limit,
                offset,
            })
        } else if self.eat_keyword(Keyword::Offset) {
            let location = self.previous().location;
            let offset = self.expect_usize()?;
            let limit = if self.eat_keyword(Keyword::Limit) {
                Some(self.expect_usize()?)
            } else {
                None
            };
            Some(LimitClause {
                node_type: AstNodeType::LimitClause,
                location,
                limit,
                offset,
            })
        } else {
            None
        };
        Ok(SelectStmt {
            node_type: AstNodeType::SelectStmt,
            location,
            distinct,
            projection,
            from,
            where_clause,
            group_by,
            having,
            order_by,
            limit,
        })
    }

    fn parse_from_clause(&mut self) -> DqlResult<FromClause> {
        let location = self.current().location;
        let base = self.parse_table_ref()?;
        let mut joins = Vec::new();
        while self.is_join_start() {
            joins.push(self.parse_join_clause()?);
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
        let table = self.parse_table_ref()?;
        let condition = if join_type == JoinType::Cross {
            None
        } else {
            self.expect_keyword(Keyword::On)?;
            Some(self.parse_expr()?)
        };
        Ok(JoinClause {
            node_type: AstNodeType::JoinClause,
            location,
            join_type,
            table,
            condition,
        })
    }

    fn parse_table_ref(&mut self) -> DqlResult<TableRef> {
        let name = self.parse_object_name()?;
        let alias = if self.eat_keyword(Keyword::As) {
            Some(self.expect_identifier()?)
        } else if matches!(self.current().kind, TokenKind::Identifier(_)) {
            Some(self.expect_identifier()?)
        } else {
            None
        };
        Ok(TableRef { name, alias })
    }

    fn parse_column_def(&mut self) -> DqlResult<ColumnDef> {
        let location = self.current().location;
        let name = self.expect_identifier()?;
        let data_type = self.parse_data_type()?;
        let mut nullable = true;
        let mut default_value = None;
        let mut is_primary_key = false;
        let mut is_unique = false;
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
            } else if self.eat_keyword(Keyword::Default) {
                default_value = Some(self.parse_expr()?);
            } else {
                break;
            }
        }
        Ok(ColumnDef {
            node_type: AstNodeType::ColumnDef,
            location,
            name,
            data_type,
            nullable,
            default_value,
            is_primary_key,
            is_unique,
        })
    }

    fn parse_data_type(&mut self) -> DqlResult<DataType> {
        let name = match self.current().kind.clone() {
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
            return Ok(DataType::Vector(dim));
        }
        DataType::parse(&name).ok_or_else(|| self.error("unsupported data type"))
    }

    fn parse_expr(&mut self) -> DqlResult<Expr> {
        self.parse_or()
    }

    fn parse_or(&mut self) -> DqlResult<Expr> {
        let mut expr = self.parse_and()?;
        while self.eat_keyword(Keyword::Or) {
            let location = self.previous().location;
            let right = self.parse_and()?;
            expr = Expr::Binary(BinaryExpr {
                node_type: AstNodeType::BinaryOp,
                location,
                left: Box::new(expr),
                op: BinaryOperator::Or,
                right: Box::new(right),
            });
        }
        Ok(expr)
    }

    fn parse_and(&mut self) -> DqlResult<Expr> {
        let mut expr = self.parse_not()?;
        while self.eat_keyword(Keyword::And) {
            let location = self.previous().location;
            let right = self.parse_not()?;
            expr = Expr::Binary(BinaryExpr {
                node_type: AstNodeType::BinaryOp,
                location,
                left: Box::new(expr),
                op: BinaryOperator::And,
                right: Box::new(right),
            });
        }
        Ok(expr)
    }

    fn parse_not(&mut self) -> DqlResult<Expr> {
        if self.eat_keyword(Keyword::Not) {
            let location = self.previous().location;
            let expr = self.parse_not()?;
            Ok(Expr::Unary(UnaryExpr {
                node_type: AstNodeType::UnaryOp,
                location,
                op: UnaryOperator::Not,
                expr: Box::new(expr),
            }))
        } else {
            self.parse_comparison()
        }
    }

    fn parse_comparison(&mut self) -> DqlResult<Expr> {
        let mut expr = self.parse_concat()?;
        loop {
            let location = self.current().location;
            expr = if self.eat(TokenMatcher::Eq) {
                self.binary(expr, BinaryOperator::Eq, location)?
            } else if self.eat(TokenMatcher::NotEq) {
                self.binary(expr, BinaryOperator::NotEq, location)?
            } else if self.eat(TokenMatcher::Lt) {
                self.binary(expr, BinaryOperator::Lt, location)?
            } else if self.eat(TokenMatcher::Lte) {
                self.binary(expr, BinaryOperator::Lte, location)?
            } else if self.eat(TokenMatcher::Gt) {
                self.binary(expr, BinaryOperator::Gt, location)?
            } else if self.eat(TokenMatcher::Gte) {
                self.binary(expr, BinaryOperator::Gte, location)?
            } else if self.eat_keyword(Keyword::Like) {
                self.binary(expr, BinaryOperator::Like, location)?
            } else if self.eat_keyword(Keyword::Is) {
                let negated = self.eat_keyword(Keyword::Not);
                let right = self.parse_concat()?;
                Expr::Binary(BinaryExpr {
                    node_type: AstNodeType::BinaryOp,
                    location,
                    left: Box::new(expr),
                    op: if negated {
                        BinaryOperator::IsNot
                    } else {
                        BinaryOperator::Is
                    },
                    right: Box::new(right),
                })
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
                self.expect(TokenMatcher::LParen)?;
                let source = if self.matches_keyword(Keyword::Select) {
                    InListSource::Subquery(Box::new(self.parse_select()?))
                } else {
                    InListSource::ExprList(self.parse_expr_list(TokenMatcher::RParen)?)
                };
                self.expect(TokenMatcher::RParen)?;
                Expr::InList(InListExpr {
                    node_type: AstNodeType::InListExpr,
                    location,
                    expr: Box::new(expr),
                    source,
                    negated: false,
                })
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
                    self.expect(TokenMatcher::LParen)?;
                    let source = if self.matches_keyword(Keyword::Select) {
                        InListSource::Subquery(Box::new(self.parse_select()?))
                    } else {
                        InListSource::ExprList(self.parse_expr_list(TokenMatcher::RParen)?)
                    };
                    self.expect(TokenMatcher::RParen)?;
                    Expr::InList(InListExpr {
                        node_type: AstNodeType::InListExpr,
                        location,
                        expr: Box::new(expr),
                        source,
                        negated: true,
                    })
                } else if self.eat_keyword(Keyword::Like) {
                    let like = self.binary(expr.clone(), BinaryOperator::Like, location)?;
                    Expr::Unary(UnaryExpr {
                        node_type: AstNodeType::UnaryOp,
                        location,
                        op: UnaryOperator::Not,
                        expr: Box::new(like),
                    })
                } else {
                    self.pos -= 1;
                    break;
                }
            } else {
                break;
            };
        }
        Ok(expr)
    }

    fn parse_concat(&mut self) -> DqlResult<Expr> {
        let mut expr = self.parse_additive()?;
        while self.eat(TokenMatcher::Concat) {
            let location = self.previous().location;
            let right = self.parse_additive()?;
            expr = Expr::Binary(BinaryExpr {
                node_type: AstNodeType::BinaryOp,
                location,
                left: Box::new(expr),
                op: BinaryOperator::Concat,
                right: Box::new(right),
            });
        }
        Ok(expr)
    }

    fn parse_additive(&mut self) -> DqlResult<Expr> {
        let mut expr = self.parse_multiplicative()?;
        loop {
            let location = self.current().location;
            if self.eat(TokenMatcher::Plus) {
                expr = self.binary(expr, BinaryOperator::Add, location)?;
            } else if self.eat(TokenMatcher::Minus) {
                expr = self.binary(expr, BinaryOperator::Sub, location)?;
            } else {
                break;
            }
        }
        Ok(expr)
    }

    fn parse_multiplicative(&mut self) -> DqlResult<Expr> {
        let mut expr = self.parse_unary()?;
        loop {
            let location = self.current().location;
            if self.eat(TokenMatcher::Star) {
                expr = self.binary(expr, BinaryOperator::Mul, location)?;
            } else if self.eat(TokenMatcher::Slash) {
                expr = self.binary(expr, BinaryOperator::Div, location)?;
            } else if self.eat(TokenMatcher::Percent) {
                expr = self.binary(expr, BinaryOperator::Mod, location)?;
            } else {
                break;
            }
        }
        Ok(expr)
    }

    fn parse_unary(&mut self) -> DqlResult<Expr> {
        let location = self.current().location;
        if self.eat(TokenMatcher::Plus) {
            let expr = self.parse_unary()?;
            Ok(Expr::Unary(UnaryExpr {
                node_type: AstNodeType::UnaryOp,
                location,
                op: UnaryOperator::Plus,
                expr: Box::new(expr),
            }))
        } else if self.eat(TokenMatcher::Minus) {
            let expr = self.parse_unary()?;
            Ok(Expr::Unary(UnaryExpr {
                node_type: AstNodeType::UnaryOp,
                location,
                op: UnaryOperator::Minus,
                expr: Box::new(expr),
            }))
        } else {
            self.parse_postfix()
        }
    }

    fn parse_postfix(&mut self) -> DqlResult<Expr> {
        let mut expr = self.parse_primary()?;
        while self.eat(TokenMatcher::Cast) {
            let location = self.previous().location;
            let data_type = self.parse_data_type()?;
            expr = Expr::Cast(CastExpr {
                node_type: AstNodeType::CastExpr,
                location,
                expr: Box::new(expr),
                data_type,
            });
        }
        Ok(expr)
    }

    fn parse_primary(&mut self) -> DqlResult<Expr> {
        let token = self.current().clone();
        match token.kind {
            TokenKind::Integer(value) => {
                self.advance();
                Ok(Expr::Literal(LiteralExpr {
                    node_type: AstNodeType::Literal,
                    location: token.location,
                    value: ScalarValue::Int64(value),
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
            TokenKind::Identifier(_) => self.parse_identifier_expr(),
            TokenKind::LParen => {
                self.advance();
                if self.matches_keyword(Keyword::Select) {
                    let select = self.parse_select()?;
                    self.expect(TokenMatcher::RParen)?;
                    Ok(Expr::Subquery(SubqueryExpr {
                        node_type: AstNodeType::SubqueryExpr,
                        location: token.location,
                        query: Box::new(select),
                    }))
                } else {
                    let expr = self.parse_expr()?;
                    self.expect(TokenMatcher::RParen)?;
                    Ok(expr)
                }
            }
            _ => Err(self.error("unexpected token in expression")),
        }
    }

    fn parse_identifier_expr(&mut self) -> DqlResult<Expr> {
        let location = self.current().location;
        let first = self.expect_identifier()?;
        if self.eat(TokenMatcher::LParen) {
            let args = if self.matches(TokenMatcher::RParen) {
                Vec::new()
            } else {
                self.parse_expr_list(TokenMatcher::RParen)?
            };
            self.expect(TokenMatcher::RParen)?;
            return Ok(Expr::FuncCall(FuncCallExpr {
                node_type: AstNodeType::FuncCall,
                location,
                name: first,
                args,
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

    fn parse_object_name(&mut self) -> DqlResult<ObjectName> {
        let mut parts = vec![self.expect_identifier()?];
        while self.eat(TokenMatcher::Dot) {
            parts.push(self.expect_identifier()?);
        }
        Ok(ObjectName::new(parts))
    }

    fn parse_expr_list(&mut self, terminator: TokenMatcher) -> DqlResult<Vec<Expr>> {
        let mut exprs = Vec::new();
        while !self.matches(terminator) && !self.is_clause_boundary() {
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

    fn binary(
        &mut self,
        left: Expr,
        op: BinaryOperator,
        location: SourceLocation,
    ) -> DqlResult<Expr> {
        let right = self.parse_concat()?;
        Ok(Expr::Binary(BinaryExpr {
            node_type: AstNodeType::BinaryOp,
            location,
            left: Box::new(left),
            op,
            right: Box::new(right),
        }))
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
            Err(self.error("expected keyword"))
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
                | TokenKind::Keyword(Keyword::Join)
                | TokenKind::Keyword(Keyword::Inner)
                | TokenKind::Keyword(Keyword::Left)
                | TokenKind::Keyword(Keyword::Right)
                | TokenKind::Keyword(Keyword::Full)
                | TokenKind::Keyword(Keyword::Cross)
                | TokenKind::Keyword(Keyword::On)
                | TokenKind::Semicolon
                | TokenKind::Eof
                | TokenKind::RParen
        )
    }

    fn current(&self) -> &Token {
        self.tokens.get(self.pos).expect("token exists")
    }

    fn previous(&self) -> &Token {
        self.tokens
            .get(self.pos.saturating_sub(1))
            .expect("previous token exists")
    }

    fn advance(&mut self) {
        if !self.is_eof() {
            self.pos += 1;
        }
    }

    fn is_eof(&self) -> bool {
        matches!(self.current().kind, TokenKind::Eof)
    }

    fn error(&self, message: &str) -> crate::error::DqlError {
        dql_err!(
            ErrorCode::ParseError,
            "parser",
            "{} at line {}, column {}",
            message,
            self.current().location.line,
            self.current().location.column
        )
    }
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
    LParen,
    RParen,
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
            Self::LParen => matches!(kind, TokenKind::LParen),
            Self::RParen => matches!(kind, TokenKind::RParen),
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
    fn parses_complex_select() {
        let sql = "SELECT u.id, SUM(o.total) AS total_spend FROM users u INNER JOIN orders o ON u.id = o.user_id WHERE o.total >= 10 GROUP BY u.id HAVING SUM(o.total) > 100 ORDER BY total_spend DESC LIMIT 10 OFFSET 5";
        let statements = parse_sql(sql).unwrap();
        match &statements[0] {
            Statement::Select(select) => {
                assert_eq!(select.projection.len(), 2);
                assert_eq!(select.from.joins.len(), 1);
                assert!(select.where_clause.is_some());
                assert!(select.group_by.is_some());
                assert!(select.having.is_some());
                assert!(select.order_by.is_some());
                assert!(select.limit.is_some());
            }
            _ => panic!("expected select"),
        }
    }

    #[test]
    fn parses_ddl_and_dml() {
        let sql = "CREATE TABLE users (id INT PRIMARY KEY, name TEXT NOT NULL, age INT DEFAULT 18); INSERT INTO users (id, name) VALUES (1, 'ada'); UPDATE users SET age = age + 1 WHERE id = 1; DELETE FROM users WHERE id = 2;";
        let statements = parse_sql(sql).unwrap();
        assert_eq!(statements.len(), 4);
    }
}
