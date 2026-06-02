use std::fmt::{Display, Formatter};

pub type DqlResult<T> = Result<T, DqlError>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ErrorCode {
    LexError,
    ParseError,
    CatalogError,
    SchemaError,
    TypeError,
    StorageError,
    WalError,
    TransactionError,
    PlannerError,
    ExecutionError,
    InvalidConfig,
    DuplicateObject,
    NotFound,
    ConstraintViolation,
    Unsupported,
    Internal,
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
    /// Parameters:
    /// - `error_code`: stable error classification.
    /// - `operation`: logical operation that failed.
    /// - `message`: human-readable failure context.
    /// - `source_file`: file where the error originated.
    /// - `source_line`: line where the error originated.
    /// Returns: a new `DqlError` without an inner cause.
    /// Errors: none.
    /// Complexity: O(message.len()) time and space.
    /// Thread safety: safe; allocates an owned error value.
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
    /// Parameters:
    /// - `self`: outer error.
    /// - `cause`: lower-level cause.
    /// Returns: the same error with `cause` populated.
    /// Errors: none.
    /// Complexity: O(1) time and space.
    /// Thread safety: safe; consumes and returns owned values.
    pub fn with_cause(mut self, cause: DqlError) -> Self {
        self.cause = Some(Box::new(cause));
        self
    }
}

impl Display for DqlError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{:?}: {} [{} at {}:{}]",
            self.error_code, self.message, self.operation, self.source_file, self.source_line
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
