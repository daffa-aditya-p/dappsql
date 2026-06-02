/// Purpose: centralize all database tunables so the kernel never relies on
/// magic numbers spread across subsystems.
/// Parameters: none.
/// Returns: a `DatabaseConfig` value with documented defaults.
/// Errors: none.
/// Complexity: O(1) time and space.
/// Thread safety: safe; immutable configuration values can be shared freely.
#[derive(Debug, Clone, PartialEq)]
pub struct DatabaseConfig {
    pub page_size: u32,
    pub buffer_pool_size: usize,
    pub wal_segment_size: usize,
    pub checkpoint_interval_secs: u64,
    pub max_connections: u32,
    pub lru_k: u32,
    pub vacuum_threshold: f64,
    pub analyze_threshold: f64,
}

impl Default for DatabaseConfig {
    fn default() -> Self {
        Self {
            page_size: 8_192,
            buffer_pool_size: 128 * 1024 * 1024,
            wal_segment_size: 16 * 1024 * 1024,
            checkpoint_interval_secs: 300,
            max_connections: 100,
            lru_k: 2,
            vacuum_threshold: 0.20,
            analyze_threshold: 0.10,
        }
    }
}

impl DatabaseConfig {
    /// Purpose: validate the configuration before subsystems allocate memory or
    /// open files, because configuration bugs are cheaper to reject at startup
    /// than after partial engine initialization.
    /// Parameters:
    /// - `self`: configuration to validate.
    /// Returns: `Ok(())` when all fields are internally consistent.
    /// Errors: returns `DqlError` with `InvalidConfig` when any field is out of range.
    /// Complexity: O(1) time and space.
    /// Thread safety: safe; does not mutate shared state.
    pub fn validate(&self) -> crate::error::DqlResult<()> {
        use crate::error::{DqlError, ErrorCode};

        let valid_page_sizes = [4_096, 8_192, 16_384, 32_768];
        if !valid_page_sizes.contains(&self.page_size) {
            return Err(DqlError::new(
                ErrorCode::InvalidConfig,
                "config::validate",
                format!("unsupported page size {}", self.page_size),
                file!(),
                line!(),
            ));
        }
        if self.buffer_pool_size < self.page_size as usize {
            return Err(DqlError::new(
                ErrorCode::InvalidConfig,
                "config::validate",
                "buffer pool must hold at least one page",
                file!(),
                line!(),
            ));
        }
        if self.lru_k == 0 {
            return Err(DqlError::new(
                ErrorCode::InvalidConfig,
                "config::validate",
                "lru_k must be >= 1",
                file!(),
                line!(),
            ));
        }
        Ok(())
    }
}
