use std::fmt::{Display, Formatter};

pub type DqlResult<T> = Result<T, DqlError>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorCode {
    LexError,
    ParseError,
    CatalogError,
    SchemaError,
    TypeError,
    StorageError,
    WalError,
    TransactionError,
    SerializationConflict,
    PlannerError,
    ExecutionError,
    DivisionByZero,
    NumericOverflow,
    StringDataRightTruncation,
    InvalidDatetime,
    MathDomainError,
    InvalidConfig,
    DuplicateObject,
    UndefinedTable,
    NotFound,
    ConstraintViolation,
    NotNullViolation,
    ForeignKeyViolation,
    UniqueViolation,
    CheckViolation,
    InFailedTransaction,
    QueryCanceled,
    OutOfMemory,
    StatementTooComplex,
    AuthFailed,
    AuthDenied,
    PermissionDenied,
    ProtocolError,
    IoError,
    Unsupported,
    Internal,
}

impl ErrorCode {
    /// Standard SQLSTATE 5-character code for PostgreSQL wire protocol compatibility.
    pub fn sqlstate(self) -> &'static str {
        match self {
            Self::LexError | Self::ParseError => "42601",
            Self::CatalogError | Self::SchemaError | Self::UndefinedTable => "42P01",
            Self::TypeError => "42804",
            Self::StorageError | Self::IoError => "58030",
            Self::WalError => "58000",
            Self::TransactionError | Self::InFailedTransaction => "25P02",
            Self::SerializationConflict => "40001",
            Self::PlannerError => "42000",
            Self::ExecutionError => "XX000",
            Self::DivisionByZero => "22012",
            Self::NumericOverflow => "22003",
            Self::StringDataRightTruncation => "22001",
            Self::InvalidDatetime => "22008",
            Self::MathDomainError => "2201E",
            Self::InvalidConfig => "22023",
            Self::DuplicateObject => "42P07",
            Self::NotFound => "42703",
            Self::ConstraintViolation => "23000",
            Self::NotNullViolation => "23502",
            Self::ForeignKeyViolation => "23503",
            Self::UniqueViolation => "23505",
            Self::CheckViolation => "23514",
            Self::QueryCanceled => "57014",
            Self::OutOfMemory => "53200",
            Self::StatementTooComplex => "54001",
            Self::AuthFailed => "28P01",
            Self::AuthDenied => "28000",
            Self::PermissionDenied => "42501",
            Self::ProtocolError => "08P01",
            Self::Unsupported => "0A000",
            Self::Internal => "XX000",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DqlError {
    pub error_code: ErrorCode,
    pub message: String,
    pub operation: &'static str,
    pub source_file: &'static str,
    pub source_line: u32,
    pub cause: Option<Box<DqlError>>,
}

impl DqlError {
    /// Purpose: create a structured engine error that preserves the originating
    /// operation and source location, because low-level failures often bubble up
    /// through several layers before reaching the caller.
    pub fn new(
        error_code: ErrorCode,
        operation: &'static str,
        message: impl Into<String>,
        source_file: &'static str,
        source_line: u32,
    ) -> Self {
        Self {
            error_code,
            message: message.into(),
            operation,
            source_file,
            source_line,
            cause: None,
        }
    }

    /// Purpose: chain a lower-level cause onto an existing error so callers can
    /// inspect the original fault instead of reverse-engineering it from a top-level message.
    pub fn with_cause(mut self, cause: DqlError) -> Self {
        self.cause = Some(Box::new(cause));
        self
    }

    pub fn sqlstate(&self) -> &'static str {
        self.error_code.sqlstate()
    }
}

impl Display for DqlError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{:?} [{}]: {} ({} at {}:{})",
            self.error_code,
            self.sqlstate(),
            self.message,
            self.operation,
            self.source_file,
            self.source_line
        )?;
        if let Some(cause) = &self.cause {
            write!(f, "; caused by: {}", cause)?;
        }
        Ok(())
    }
}

impl std::error::Error for DqlError {}

#[macro_export]
macro_rules! dql_err {
    ($code:expr, $op:expr, $msg:expr) => {
        $crate::error::DqlError::new($code, $op, $msg, file!(), line!())
    };
    ($code:expr, $op:expr, $fmt:literal, $($arg:tt)*) => {
        $crate::error::DqlError::new($code, $op, format!($fmt, $($arg)*), file!(), line!())
    };
}
