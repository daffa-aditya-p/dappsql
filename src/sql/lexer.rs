use crate::{
    dql_err,
    error::{DqlResult, ErrorCode},
    sql::ast::SourceLocation,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Keyword {
    Create,
    Table,
    Tables,
    Insert,
    Select,
    Where,
    From,
    Join,
    On,
    Using,
    Group,
    By,
    Order,
    Having,
    Limit,
    Offset,
    Begin,
    Transaction,
    Isolation,
    Level,
    Read,
    Committed,
    Repeatable,
    Commit,
    Rollback,
    Release,
    Index,
    Drop,
    Alter,
    Truncate,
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
    Nulls,
    First,
    Last,
    Is,
    In,
    Between,
    Like,
    ILike,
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
    Foreign,
    References,
    Key,
    Check,
    If,
    Exists,
    Case,
    When,
    Then,
    Else,
    End,
    Cast,
    Union,
    All,
    Intersect,
    Except,
    Conflict,
    Do,
    Nothing,
    Returning,
    Explain,
    Analyze,
    Vacuum,
    Checkpoint,
    Show,
    Describe,
    Over,
    Partition,
    Discard,
}

#[derive(Debug, Clone, PartialEq)]
pub enum TokenKind {
    Keyword(Keyword),
    Identifier(String),
    Integer(i64),
    Decimal(String),
    Float(f64),
    String(String),
    Parameter(usize),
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
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    line: usize,
    col: usize,
    next_qmark_param: usize,
}

impl<'a> Lexer<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            src: input,
            bytes: input.as_bytes(),
            pos: 0,
            line: 1,
            col: 1,
            next_qmark_param: 1,
        }
    }

    fn lex_all(&mut self) -> DqlResult<Vec<Token>> {
        let mut tokens = Vec::with_capacity(self.bytes.len() / 4 + 4);
        loop {
            self.skip_whitespace_and_comments()?;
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
                Some(b'?') => {
                    let idx = self.next_qmark_param;
                    self.next_qmark_param += 1;
                    self.single(TokenKind::Parameter(idx))
                }
                Some(b'$') => self.lex_dollar_param()?,
                Some(b'!') => {
                    self.bump_ascii();
                    if self.peek() == Some(b'=') {
                        self.bump_ascii();
                        Token {
                            kind: TokenKind::NotEq,
                            location,
                        }
                    } else {
                        return Err(dql_err!(
                            ErrorCode::LexError,
                            "lexer",
                            "unexpected '!' at line {}, col {}",
                            location.line,
                            location.column
                        ));
                    }
                }
                Some(b'<') => {
                    self.bump_ascii();
                    match self.peek() {
                        Some(b'=') => {
                            self.bump_ascii();
                            if self.peek() == Some(b'>') {
                                self.bump_ascii();
                                Token {
                                    kind: TokenKind::CosineDistance,
                                    location,
                                }
                            } else {
                                Token {
                                    kind: TokenKind::Lte,
                                    location,
                                }
                            }
                        }
                        Some(b'-') if self.peek_n(1) == Some(b'>') => {
                            self.bump_ascii();
                            self.bump_ascii();
                            Token {
                                kind: TokenKind::L2Distance,
                                location,
                            }
                        }
                        Some(b'>') => {
                            self.bump_ascii();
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
                    self.bump_ascii();
                    if self.peek() == Some(b'=') {
                        self.bump_ascii();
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
                    self.bump_ascii();
                    if self.peek() == Some(b'|') {
                        self.bump_ascii();
                        Token {
                            kind: TokenKind::Concat,
                            location,
                        }
                    } else {
                        return Err(dql_err!(
                            ErrorCode::LexError,
                            "lexer",
                            "unexpected '|' at line {}, col {}",
                            location.line,
                            location.column
                        ));
                    }
                }
                Some(b':') => {
                    self.bump_ascii();
                    if self.peek() == Some(b':') {
                        self.bump_ascii();
                        Token {
                            kind: TokenKind::Cast,
                            location,
                        }
                    } else {
                        return Err(dql_err!(
                            ErrorCode::LexError,
                            "lexer",
                            "unexpected ':' at line {}, col {}",
                            location.line,
                            location.column
                        ));
                    }
                }
                Some(b'\'') => self.lex_string()?,
                Some(b'"') => self.lex_quoted_identifier(b'"')?,
                Some(b'`') => self.lex_quoted_identifier(b'`')?,
                Some(ch) if ch.is_ascii_digit() => self.lex_number()?,
                Some(ch) if is_ident_start(ch) => self.lex_identifier_or_keyword(),
                Some(b) if b >= 0x80 && self.peek_char().is_some_and(is_unicode_ident_start) => {
                    self.lex_identifier_or_keyword()
                }
                Some(_) => {
                    let ch = self.peek_char().unwrap_or('?');
                    return Err(dql_err!(
                        ErrorCode::LexError,
                        "lexer",
                        "unexpected character '{}' at line {}, col {}",
                        ch,
                        location.line,
                        location.column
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
        self.bump_ascii();
        token
    }

    fn lex_dollar_param(&mut self) -> DqlResult<Token> {
        let location = self.location();
        self.bump_ascii(); // '$'
        let start = self.pos;
        while let Some(ch) = self.peek() {
            if ch.is_ascii_digit() {
                self.bump_ascii();
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err(dql_err!(
                ErrorCode::LexError,
                "lexer::param",
                "expected parameter index after '$' at line {}, col {}",
                location.line,
                location.column
            ));
        }
        let idx: usize = self.src[start..self.pos].parse().map_err(|_| {
            dql_err!(
                ErrorCode::LexError,
                "lexer::param",
                "invalid parameter index"
            )
        })?;
        if idx == 0 {
            return Err(dql_err!(
                ErrorCode::LexError,
                "lexer::param",
                "parameter index must be >= 1"
            ));
        }
        Ok(Token {
            kind: TokenKind::Parameter(idx),
            location,
        })
    }

    /// Proper UTF-8 aware string literal lexer (fixes mojibake corruption of multi-byte characters).
    fn lex_string(&mut self) -> DqlResult<Token> {
        let location = self.location();
        self.bump_ascii(); // opening '\''
        let mut value = String::new();
        loop {
            match self.peek_char() {
                None => {
                    return Err(dql_err!(
                        ErrorCode::LexError,
                        "lexer::string",
                        "unterminated string literal starting at line {}, col {}",
                        location.line,
                        location.column
                    ));
                }
                Some('\'') => {
                    self.bump_char();
                    if self.peek() == Some(b'\'') {
                        value.push('\'');
                        self.bump_ascii();
                        continue;
                    }
                    break;
                }
                Some(ch) => {
                    value.push(ch);
                    self.bump_char();
                }
            }
        }
        Ok(Token {
            kind: TokenKind::String(value),
            location,
        })
    }

    fn lex_quoted_identifier(&mut self, quote: u8) -> DqlResult<Token> {
        let location = self.location();
        let quote_char = quote as char;
        self.bump_ascii();
        let mut value = String::new();
        loop {
            match self.peek_char() {
                None => {
                    return Err(dql_err!(
                        ErrorCode::LexError,
                        "lexer::ident",
                        "unterminated quoted identifier at line {}, col {}",
                        location.line,
                        location.column
                    ));
                }
                Some(ch) if ch == quote_char => {
                    self.bump_char();
                    if self.peek() == Some(quote) {
                        value.push(quote_char);
                        self.bump_ascii();
                        continue;
                    }
                    break;
                }
                Some(ch) => {
                    value.push(ch);
                    self.bump_char();
                }
            }
        }
        Ok(Token {
            kind: TokenKind::Identifier(value),
            location,
        })
    }

    fn lex_number(&mut self) -> DqlResult<Token> {
        let location = self.location();
        let start = self.pos;
        let mut has_dot = false;
        let mut has_exp = false;
        while let Some(ch) = self.peek() {
            if ch.is_ascii_digit() {
                self.bump_ascii();
            } else {
                break;
            }
        }
        // Only consume '.' as decimal point if followed by an ASCII digit.
        if self.peek() == Some(b'.') && self.peek_n(1).is_some_and(|c| c.is_ascii_digit()) {
            has_dot = true;
            self.bump_ascii();
            while let Some(ch) = self.peek() {
                if ch.is_ascii_digit() {
                    self.bump_ascii();
                } else {
                    break;
                }
            }
        }
        // Optional scientific exponent e.g. 1e5, 2.5E-3
        if matches!(self.peek(), Some(b'e' | b'E')) {
            let next1 = self.peek_n(1);
            let valid_exp = next1.is_some_and(|c| c.is_ascii_digit())
                || (matches!(next1, Some(b'+' | b'-'))
                    && self.peek_n(2).is_some_and(|c| c.is_ascii_digit()));
            if valid_exp {
                has_exp = true;
                self.bump_ascii();
                if matches!(self.peek(), Some(b'+' | b'-')) {
                    self.bump_ascii();
                }
                while let Some(ch) = self.peek() {
                    if ch.is_ascii_digit() {
                        self.bump_ascii();
                    } else {
                        break;
                    }
                }
            }
        }
        let text = &self.src[start..self.pos];
        if has_exp {
            let value = text.parse::<f64>().map_err(|_| {
                dql_err!(
                    ErrorCode::LexError,
                    "lexer::number",
                    "invalid float literal '{}'",
                    text
                )
            })?;
            Ok(Token {
                kind: TokenKind::Float(value),
                location,
            })
        } else if has_dot {
            Ok(Token {
                kind: TokenKind::Decimal(text.to_string()),
                location,
            })
        } else if let Ok(value) = text.parse::<i64>() {
            Ok(Token {
                kind: TokenKind::Integer(value),
                location,
            })
        } else {
            Ok(Token {
                kind: TokenKind::Decimal(text.to_string()),
                location,
            })
        }
    }

    fn lex_identifier_or_keyword(&mut self) -> Token {
        let location = self.location();
        let start = self.pos;
        self.bump_char();
        while let Some(ch) = self.peek_char() {
            if is_unicode_ident_continue(ch) {
                self.bump_char();
            } else {
                break;
            }
        }
        let text = &self.src[start..self.pos];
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

    fn skip_whitespace_and_comments(&mut self) -> DqlResult<()> {
        loop {
            match self.peek() {
                Some(b' ' | b'\t' | b'\r' | b'\n') => {
                    self.bump_ascii();
                }
                Some(b'-') if self.peek_n(1) == Some(b'-') => {
                    while let Some(ch) = self.peek_char() {
                        self.bump_char();
                        if ch == '\n' {
                            break;
                        }
                    }
                }
                Some(b'/') if self.peek_n(1) == Some(b'*') => {
                    let start_loc = self.location();
                    self.bump_ascii();
                    self.bump_ascii();
                    let mut depth = 1usize;
                    while depth > 0 {
                        match self.peek_char() {
                            None => {
                                return Err(dql_err!(
                                    ErrorCode::LexError,
                                    "lexer::comment",
                                    "unterminated block comment at line {}, col {}",
                                    start_loc.line,
                                    start_loc.column
                                ));
                            }
                            Some('/') if self.peek_n(1) == Some(b'*') => {
                                self.bump_ascii();
                                self.bump_ascii();
                                depth += 1;
                            }
                            Some('*') if self.peek_n(1) == Some(b'/') => {
                                self.bump_ascii();
                                self.bump_ascii();
                                depth -= 1;
                            }
                            Some(_) => {
                                self.bump_char();
                            }
                        }
                    }
                }
                _ => break,
            }
        }
        Ok(())
    }

    #[inline]
    fn location(&self) -> SourceLocation {
        SourceLocation {
            line: self.line,
            column: self.col,
        }
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    #[inline]
    fn peek_n(&self, n: usize) -> Option<u8> {
        self.bytes.get(self.pos + n).copied()
    }

    #[inline]
    fn peek_char(&self) -> Option<char> {
        self.src[self.pos..].chars().next()
    }

    #[inline]
    fn bump_ascii(&mut self) {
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

    #[inline]
    fn bump_char(&mut self) {
        if let Some(ch) = self.peek_char() {
            self.pos += ch.len_utf8();
            if ch == '\n' {
                self.line += 1;
                self.col = 1;
            } else {
                self.col += 1;
            }
        }
    }
}

#[inline]
fn is_ident_start(ch: u8) -> bool {
    ch.is_ascii_alphabetic() || ch == b'_'
}

#[inline]
fn is_unicode_ident_start(ch: char) -> bool {
    ch.is_alphabetic() || ch == '_'
}

#[inline]
fn is_unicode_ident_continue(ch: char) -> bool {
    ch.is_alphanumeric() || ch == '_' || ch == '$'
}

fn lookup_keyword(input: &str) -> Option<Keyword> {
    use Keyword::*;
    match input.to_ascii_uppercase().as_str() {
        "CREATE" => Some(Create),
        "TABLE" => Some(Table),
        "TABLES" => Some(Tables),
        "INSERT" => Some(Insert),
        "SELECT" => Some(Select),
        "WHERE" => Some(Where),
        "FROM" => Some(From),
        "JOIN" => Some(Join),
        "ON" => Some(On),
        "USING" => Some(Using),
        "GROUP" => Some(Group),
        "BY" => Some(By),
        "ORDER" => Some(Order),
        "HAVING" => Some(Having),
        "LIMIT" => Some(Limit),
        "OFFSET" => Some(Offset),
        "BEGIN" => Some(Begin),
        "TRANSACTION" => Some(Transaction),
        "ISOLATION" => Some(Isolation),
        "LEVEL" => Some(Level),
        "READ" => Some(Read),
        "COMMITTED" => Some(Committed),
        "REPEATABLE" => Some(Repeatable),
        "COMMIT" => Some(Commit),
        "ROLLBACK" => Some(Rollback),
        "RELEASE" => Some(Release),
        "INDEX" => Some(Index),
        "DROP" => Some(Drop),
        "ALTER" => Some(Alter),
        "TRUNCATE" => Some(Truncate),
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
        "NULLS" => Some(Nulls),
        "FIRST" => Some(First),
        "LAST" => Some(Last),
        "IS" => Some(Is),
        "IN" => Some(In),
        "BETWEEN" => Some(Between),
        "LIKE" => Some(Like),
        "ILIKE" => Some(ILike),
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
        "FOREIGN" => Some(Foreign),
        "REFERENCES" => Some(References),
        "KEY" => Some(Key),
        "CHECK" => Some(Check),
        "IF" => Some(If),
        "EXISTS" => Some(Exists),
        "CASE" => Some(Case),
        "WHEN" => Some(When),
        "THEN" => Some(Then),
        "ELSE" => Some(Else),
        "END" => Some(End),
        "CAST" => Some(Cast),
        "UNION" => Some(Union),
        "ALL" => Some(All),
        "INTERSECT" => Some(Intersect),
        "EXCEPT" => Some(Except),
        "CONFLICT" => Some(Conflict),
        "DO" => Some(Do),
        "NOTHING" => Some(Nothing),
        "RETURNING" => Some(Returning),
        "EXPLAIN" => Some(Explain),
        "ANALYZE" => Some(Analyze),
        "VACUUM" => Some(Vacuum),
        "CHECKPOINT" => Some(Checkpoint),
        "SHOW" => Some(Show),
        "DESCRIBE" | "DESC_TABLE" => Some(Describe),
        "OVER" => Some(Over),
        "PARTITION" => Some(Partition),
        "DISCARD" => Some(Discard),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lexes_utf8_comments_scientific_and_operators() {
        let tokens = lex(
            "/* block /* nested */ comment */ SELECT 'halo 🚀 café', 1.5e2, \"my col\", $1 FROM t WHERE a <-> b < 0.5;",
        )
        .unwrap();
        assert!(
            tokens
                .iter()
                .any(|t| matches!(t.kind, TokenKind::String(ref s) if s == "halo 🚀 café"))
        );
        assert!(
            tokens
                .iter()
                .any(|t| matches!(t.kind, TokenKind::Float(v) if (v - 150.0).abs() < 1e-9))
        );
        assert!(
            tokens
                .iter()
                .any(|t| matches!(t.kind, TokenKind::Identifier(ref s) if s == "my col"))
        );
        assert!(
            tokens
                .iter()
                .any(|t| matches!(t.kind, TokenKind::Parameter(1)))
        );
        assert!(
            tokens
                .iter()
                .any(|t| matches!(t.kind, TokenKind::L2Distance))
        );
    }
}
