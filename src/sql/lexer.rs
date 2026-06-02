use crate::{
    dql_err,
    error::{DqlResult, ErrorCode},
    sql::ast::SourceLocation,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Keyword {
    Create,
    Table,
    Insert,
    Select,
    Where,
    From,
    Join,
    On,
    Group,
    By,
    Order,
    Having,
    Limit,
    Offset,
    Begin,
    Commit,
    Rollback,
    Index,
    Drop,
    Alter,
    Update,
    Delete,
    Inner,
    Left,
    Right,
    Full,
    Outer,
    Cross,
    As,
    And,
    Or,
    Not,
    Null,
    Is,
    In,
    Between,
    Like,
    Distinct,
    Asc,
    Desc,
    True,
    False,
    With,
    Recursive,
    Savepoint,
    Values,
    Into,
    Set,
    Add,
    Column,
    Default,
    Rename,
    To,
    Unique,
    Primary,
    Key,
}

#[derive(Debug, Clone, PartialEq)]
pub enum TokenKind {
    Keyword(Keyword),
    Identifier(String),
    Integer(i64),
    Float(f64),
    String(String),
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
    LBracket,
    RBracket,
    Eof,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Token {
    pub kind: TokenKind,
    pub location: SourceLocation,
}

pub fn lex(input: &str) -> DqlResult<Vec<Token>> {
    let mut lexer = Lexer::new(input);
    lexer.lex_all()
}

struct Lexer<'a> {
    input: &'a [u8],
    pos: usize,
    line: usize,
    col: usize,
}

impl<'a> Lexer<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            input: input.as_bytes(),
            pos: 0,
            line: 1,
            col: 1,
        }
    }

    fn lex_all(&mut self) -> DqlResult<Vec<Token>> {
        let mut tokens = Vec::new();
        loop {
            self.skip_whitespace();
            let location = self.location();
            let token = match self.peek() {
                None => Token {
                    kind: TokenKind::Eof,
                    location,
                },
                Some(b'(') => self.single(TokenKind::LParen),
                Some(b')') => self.single(TokenKind::RParen),
                Some(b',') => self.single(TokenKind::Comma),
                Some(b';') => self.single(TokenKind::Semicolon),
                Some(b'.') => self.single(TokenKind::Dot),
                Some(b'[') => self.single(TokenKind::LBracket),
                Some(b']') => self.single(TokenKind::RBracket),
                Some(b'+') => self.single(TokenKind::Plus),
                Some(b'-') => self.single(TokenKind::Minus),
                Some(b'*') => self.single(TokenKind::Star),
                Some(b'/') => self.single(TokenKind::Slash),
                Some(b'%') => self.single(TokenKind::Percent),
                Some(b'=') => self.single(TokenKind::Eq),
                Some(b'!') => {
                    self.bump();
                    if self.peek() == Some(b'=') {
                        self.bump();
                        Token {
                            kind: TokenKind::NotEq,
                            location,
                        }
                    } else {
                        return Err(dql_err!(ErrorCode::LexError, "lexer", "unexpected !"));
                    }
                }
                Some(b'<') => {
                    self.bump();
                    match self.peek() {
                        Some(b'=') => {
                            self.bump();
                            Token {
                                kind: TokenKind::Lte,
                                location,
                            }
                        }
                        Some(b'>') => {
                            self.bump();
                            Token {
                                kind: TokenKind::NotEq,
                                location,
                            }
                        }
                        _ => Token {
                            kind: TokenKind::Lt,
                            location,
                        },
                    }
                }
                Some(b'>') => {
                    self.bump();
                    if self.peek() == Some(b'=') {
                        self.bump();
                        Token {
                            kind: TokenKind::Gte,
                            location,
                        }
                    } else {
                        Token {
                            kind: TokenKind::Gt,
                            location,
                        }
                    }
                }
                Some(b'|') => {
                    self.bump();
                    if self.peek() == Some(b'|') {
                        self.bump();
                        Token {
                            kind: TokenKind::Concat,
                            location,
                        }
                    } else {
                        return Err(dql_err!(ErrorCode::LexError, "lexer", "unexpected |"));
                    }
                }
                Some(b':') => {
                    self.bump();
                    if self.peek() == Some(b':') {
                        self.bump();
                        Token {
                            kind: TokenKind::Cast,
                            location,
                        }
                    } else {
                        return Err(dql_err!(ErrorCode::LexError, "lexer", "unexpected :"));
                    }
                }
                Some(b'\'') => self.lex_string()?,
                Some(ch) if ch.is_ascii_digit() => self.lex_number()?,
                Some(ch) if is_ident_start(ch) => self.lex_identifier_or_keyword(),
                Some(other) => {
                    return Err(dql_err!(
                        ErrorCode::LexError,
                        "lexer",
                        "unexpected character {}",
                        other as char
                    ));
                }
            };
            let eof = matches!(token.kind, TokenKind::Eof);
            tokens.push(token);
            if eof {
                break;
            }
        }
        Ok(tokens)
    }

    fn single(&mut self, kind: TokenKind) -> Token {
        let token = Token {
            kind,
            location: self.location(),
        };
        self.bump();
        token
    }

    fn lex_string(&mut self) -> DqlResult<Token> {
        let location = self.location();
        self.bump();
        let mut value = String::new();
        loop {
            match self.peek() {
                None => {
                    return Err(dql_err!(
                        ErrorCode::LexError,
                        "lexer::string",
                        "unterminated string literal"
                    ));
                }
                Some(b'\'') => {
                    self.bump();
                    if self.peek() == Some(b'\'') {
                        value.push('\'');
                        self.bump();
                        continue;
                    }
                    break;
                }
                Some(ch) => {
                    value.push(ch as char);
                    self.bump();
                }
            }
        }
        Ok(Token {
            kind: TokenKind::String(value),
            location,
        })
    }

    fn lex_number(&mut self) -> DqlResult<Token> {
        let location = self.location();
        let start = self.pos;
        let mut has_dot = false;
        while let Some(ch) = self.peek() {
            if ch == b'.' && !has_dot {
                has_dot = true;
                self.bump();
            } else if ch.is_ascii_digit() {
                self.bump();
            } else {
                break;
            }
        }
        let text = std::str::from_utf8(&self.input[start..self.pos]).unwrap();
        if has_dot {
            let value = text.parse::<f64>().map_err(|_| {
                dql_err!(
                    ErrorCode::LexError,
                    "lexer::number",
                    "invalid float literal"
                )
            })?;
            Ok(Token {
                kind: TokenKind::Float(value),
                location,
            })
        } else {
            let value = text.parse::<i64>().map_err(|_| {
                dql_err!(
                    ErrorCode::LexError,
                    "lexer::number",
                    "invalid integer literal"
                )
            })?;
            Ok(Token {
                kind: TokenKind::Integer(value),
                location,
            })
        }
    }

    fn lex_identifier_or_keyword(&mut self) -> Token {
        let location = self.location();
        let start = self.pos;
        self.bump();
        while let Some(ch) = self.peek() {
            if is_ident_continue(ch) {
                self.bump();
            } else {
                break;
            }
        }
        let text = std::str::from_utf8(&self.input[start..self.pos]).unwrap();
        if let Some(keyword) = lookup_keyword(text) {
            Token {
                kind: TokenKind::Keyword(keyword),
                location,
            }
        } else {
            Token {
                kind: TokenKind::Identifier(text.to_string()),
                location,
            }
        }
    }

    fn skip_whitespace(&mut self) {
        loop {
            match self.peek() {
                Some(b' ' | b'\t' | b'\r') => {
                    self.bump();
                }
                Some(b'\n') => {
                    self.bump();
                }
                Some(b'-') if self.peek_n(1) == Some(b'-') => {
                    while let Some(ch) = self.peek() {
                        self.bump();
                        if ch == b'\n' {
                            break;
                        }
                    }
                }
                _ => break,
            }
        }
    }

    fn location(&self) -> SourceLocation {
        SourceLocation {
            line: self.line,
            column: self.col,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.input.get(self.pos).copied()
    }

    fn peek_n(&self, n: usize) -> Option<u8> {
        self.input.get(self.pos + n).copied()
    }

    fn bump(&mut self) {
        if let Some(ch) = self.peek() {
            self.pos += 1;
            if ch == b'\n' {
                self.line += 1;
                self.col = 1;
            } else {
                self.col += 1;
            }
        }
    }
}

fn is_ident_start(ch: u8) -> bool {
    ch.is_ascii_alphabetic() || ch == b'_'
}

fn is_ident_continue(ch: u8) -> bool {
    is_ident_start(ch) || ch.is_ascii_digit()
}

fn lookup_keyword(input: &str) -> Option<Keyword> {
    use Keyword::*;
    match input.to_ascii_uppercase().as_str() {
        "CREATE" => Some(Create),
        "TABLE" => Some(Table),
        "INSERT" => Some(Insert),
        "SELECT" => Some(Select),
        "WHERE" => Some(Where),
        "FROM" => Some(From),
        "JOIN" => Some(Join),
        "ON" => Some(On),
        "GROUP" => Some(Group),
        "BY" => Some(By),
        "ORDER" => Some(Order),
        "HAVING" => Some(Having),
        "LIMIT" => Some(Limit),
        "OFFSET" => Some(Offset),
        "BEGIN" => Some(Begin),
        "COMMIT" => Some(Commit),
        "ROLLBACK" => Some(Rollback),
        "INDEX" => Some(Index),
        "DROP" => Some(Drop),
        "ALTER" => Some(Alter),
        "UPDATE" => Some(Update),
        "DELETE" => Some(Delete),
        "INNER" => Some(Inner),
        "LEFT" => Some(Left),
        "RIGHT" => Some(Right),
        "FULL" => Some(Full),
        "OUTER" => Some(Outer),
        "CROSS" => Some(Cross),
        "AS" => Some(As),
        "AND" => Some(And),
        "OR" => Some(Or),
        "NOT" => Some(Not),
        "NULL" => Some(Null),
        "IS" => Some(Is),
        "IN" => Some(In),
        "BETWEEN" => Some(Between),
        "LIKE" => Some(Like),
        "DISTINCT" => Some(Distinct),
        "ASC" => Some(Asc),
        "DESC" => Some(Desc),
        "TRUE" => Some(True),
        "FALSE" => Some(False),
        "WITH" => Some(With),
        "RECURSIVE" => Some(Recursive),
        "SAVEPOINT" => Some(Savepoint),
        "VALUES" => Some(Values),
        "INTO" => Some(Into),
        "SET" => Some(Set),
        "ADD" => Some(Add),
        "COLUMN" => Some(Column),
        "DEFAULT" => Some(Default),
        "RENAME" => Some(Rename),
        "TO" => Some(To),
        "UNIQUE" => Some(Unique),
        "PRIMARY" => Some(Primary),
        "KEY" => Some(Key),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lexes_keywords_literals_and_operators() {
        let tokens =
            lex("SELECT a, 'x''y', 42, 3.5 FROM t WHERE a >= 10 AND b || c = 'ok';").unwrap();
        assert!(
            tokens
                .iter()
                .any(|t| matches!(t.kind, TokenKind::Keyword(Keyword::Select)))
        );
        assert!(
            tokens
                .iter()
                .any(|t| matches!(t.kind, TokenKind::String(ref s) if s == "x'y"))
        );
        assert!(
            tokens
                .iter()
                .any(|t| matches!(t.kind, TokenKind::Float(v) if (v - 3.5).abs() < f64::EPSILON))
        );
        assert!(tokens.iter().any(|t| matches!(t.kind, TokenKind::Gte)));
        assert!(tokens.iter().any(|t| matches!(t.kind, TokenKind::Concat)));
    }
}
