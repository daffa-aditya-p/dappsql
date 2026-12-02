use crate::error::{DqlError, DqlResult, ErrorCode};

/// Purpose: centralize all database tunables so the kernel never relies on
/// magic numbers spread across subsystems.
#[derive(Debug, Clone, PartialEq)]
pub struct DatabaseConfig {
    pub page_size: u32,
    pub buffer_pool_size: usize,
    pub buffer_pool_shards: usize,
    pub wal_segment_size: usize,
    pub wal_sync_on_commit: bool,
    pub checkpoint_interval_secs: u64,
    pub max_connections: u32,
    pub lru_k: u32,
    pub vector_batch_size: usize,
    pub btree_order: usize,
    /// Per-operator memory budget (bytes) before Sort spills sorted runs to disk.
    pub work_mem: usize,
    /// Hard per-query memory ceiling (bytes) for join/result materialization to prevent server OOM (0 = unlimited).
    pub max_query_memory: usize,
    /// Number of worker threads for morsel-driven parallel scans (0 = auto-detect CPU cores).
    pub parallel_workers: usize,
    /// Maximum cached compiled query plans in the LRU plan cache.
    pub plan_cache_capacity: usize,
    pub vacuum_threshold: f64,
    pub analyze_threshold: f64,
}

impl Default for DatabaseConfig {
    fn default() -> Self {
        Self {
            page_size: 8_192,
            buffer_pool_size: 128 * 1024 * 1024,
            buffer_pool_shards: 32,
            wal_segment_size: 16 * 1024 * 1024,
            wal_sync_on_commit: true,
            checkpoint_interval_secs: 300,
            max_connections: 256,
            lru_k: 2,
            vector_batch_size: 2048,
            btree_order: 64,
            work_mem: 64 * 1024 * 1024,
            max_query_memory: 256 * 1024 * 1024,
            parallel_workers: 0,
            plan_cache_capacity: 512,
            vacuum_threshold: 0.20,
            analyze_threshold: 0.10,
        }
    }
}

impl DatabaseConfig {
    /// Returns the number of page frames that fit inside the configured buffer pool.
    pub fn buffer_pool_frames(&self) -> usize {
        (self.buffer_pool_size / self.page_size as usize).max(1)
    }

    /// Returns effective worker count for parallel morsel-driven execution.
    pub fn effective_workers(&self) -> usize {
        if self.parallel_workers > 0 {
            self.parallel_workers
        } else {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
        }
    }

    /// Validate all tunables before opening storage or allocating frame pools.
    pub fn validate(&self) -> DqlResult<()> {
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
        if self.buffer_pool_shards == 0 || !self.buffer_pool_shards.is_power_of_two() {
            return Err(DqlError::new(
                ErrorCode::InvalidConfig,
                "config::validate",
                "buffer_pool_shards must be a non-zero power of two",
                file!(),
                line!(),
            ));
        }
        if self.wal_segment_size < 64 * 1024 {
            return Err(DqlError::new(
                ErrorCode::InvalidConfig,
                "config::validate",
                "wal_segment_size must be at least 64 KiB",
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
        if self.vector_batch_size == 0 || self.vector_batch_size > 65_536 {
            return Err(DqlError::new(
                ErrorCode::InvalidConfig,
                "config::validate",
                "vector_batch_size must be between 1 and 65536",
                file!(),
                line!(),
            ));
        }
        if self.btree_order < 4 {
            return Err(DqlError::new(
                ErrorCode::InvalidConfig,
                "config::validate",
                "btree_order must be >= 4",
                file!(),
                line!(),
            ));
        }
        if self.work_mem < 4 * 1024 {
            return Err(DqlError::new(
                ErrorCode::InvalidConfig,
                "config::validate",
                "work_mem must be at least 4 KiB",
                file!(),
                line!(),
            ));
        }
        Ok(())
    }
}
