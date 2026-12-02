mod external_sort;
mod window;

use std::{
    cmp::Ordering,
    collections::BinaryHeap,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering as AtomicOrdering},
    },
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use crate::{
    checksum::{FxHashMap, FxHashSet},
    dql_err,
    error::{DqlResult, ErrorCode},
    planner::{
        AggregateCall, AggregateFunction, BoundExpr, BoundOrderItem, IndexBounds, OutputColumn,
        PhysicalPlan, TypedExpr,
    },
    sql::ast::{BinaryOperator, JoinType, SetOperator, SortDirection, UnaryOperator},
    types::{CompositeKey, DataType, Row, ScalarValue, SqlKey, civil_from_days},
};

pub const DEFAULT_BATCH_SIZE: usize = 2048;
pub const DEFAULT_WORK_MEM: usize = 64 * 1024 * 1024;
pub const DEFAULT_MAX_QUERY_MEMORY: usize = 256 * 1024 * 1024;

/// Execution tuning & safety knobs propagated from `DatabaseConfig` / `Session` into the executor.
#[derive(Debug, Clone)]
pub struct ExecOptions {
    pub batch_size: usize,
    pub work_mem: usize,
    /// Per-query memory guard in bytes (0 = unlimited). Prevents join/materialization OOM kills.
    pub max_query_memory: usize,
    /// Cooperative cancellation flag set by PostgreSQL wire `CancelRequest`.
    pub cancel: Option<Arc<AtomicBool>>,
    /// Hard wall-clock deadline set by `SET statement_timeout = ...`.
    pub deadline: Option<Instant>,
}

impl Default for ExecOptions {
    fn default() -> Self {
        Self {
            batch_size: DEFAULT_BATCH_SIZE,
            work_mem: DEFAULT_WORK_MEM,
            max_query_memory: DEFAULT_MAX_QUERY_MEMORY,
            cancel: None,
            deadline: None,
        }
    }
}

impl ExecOptions {
    #[inline]
    pub fn check_cancel(&self) -> DqlResult<()> {
        if let Some(flag) = &self.cancel
            && flag.load(AtomicOrdering::Relaxed)
        {
            return Err(dql_err!(
                ErrorCode::QueryCanceled,
                "executor::cancel",
                "canceling statement due to user request"
            ));
        }
        if let Some(deadline) = self.deadline
            && Instant::now() >= deadline
        {
            return Err(dql_err!(
                ErrorCode::QueryCanceled,
                "executor::timeout",
                "canceling statement due to statement timeout"
            ));
        }
        Ok(())
    }

    #[inline]
    pub fn check_memory(&self, estimated_bytes: usize) -> DqlResult<()> {
        if self.max_query_memory > 0 && estimated_bytes > self.max_query_memory {
            return Err(dql_err!(
                ErrorCode::OutOfMemory,
                "executor::memory_limit",
                "query memory limit exceeded ({} bytes > {} bytes max_query_memory)",
                estimated_bytes,
                self.max_query_memory
            ));
        }
        Ok(())
    }
}

/// Columnar vector storing typed values contiguously in memory with a validity mask (`true` = non-null).
/// Contiguous arrays allow LLVM to auto-vectorize scans, filters, and numeric aggregations using AVX2/NEON.
#[derive(Debug, Clone)]
pub enum ColumnVector {
    Int8 {
        values: Vec<i8>,
        valid: Vec<bool>,
    },
    Int16 {
        values: Vec<i16>,
        valid: Vec<bool>,
    },
    Int32 {
        values: Vec<i32>,
        valid: Vec<bool>,
    },
    Int64 {
        values: Vec<i64>,
        valid: Vec<bool>,
    },
    Float32 {
        values: Vec<f32>,
        valid: Vec<bool>,
    },
    Float64 {
        values: Vec<f64>,
        valid: Vec<bool>,
    },
    Decimal {
        mantissas: Vec<i128>,
        scales: Vec<u8>,
        valid: Vec<bool>,
    },
    Bool {
        values: Vec<bool>,
        valid: Vec<bool>,
    },
    Text {
        values: Vec<String>,
        valid: Vec<bool>,
    },
    Bytes {
        values: Vec<Vec<u8>>,
        valid: Vec<bool>,
    },
    Date {
        values: Vec<i32>,
        valid: Vec<bool>,
    },
    Timestamp {
        values: Vec<i64>,
        valid: Vec<bool>,
    },
    Uuid {
        values: Vec<[u8; 16]>,
        valid: Vec<bool>,
    },
    Vector {
        values: Vec<Vec<f32>>,
        valid: Vec<bool>,
    },
}

impl ColumnVector {
    pub fn with_capacity(dt: &DataType, cap: usize) -> Self {
        match dt {
            DataType::Int8 => Self::Int8 {
                values: Vec::with_capacity(cap),
                valid: Vec::with_capacity(cap),
            },
            DataType::Int16 => Self::Int16 {
                values: Vec::with_capacity(cap),
                valid: Vec::with_capacity(cap),
            },
            DataType::Int32 => Self::Int32 {
                values: Vec::with_capacity(cap),
                valid: Vec::with_capacity(cap),
            },
            DataType::Int64 => Self::Int64 {
                values: Vec::with_capacity(cap),
                valid: Vec::with_capacity(cap),
            },
            DataType::Float32 => Self::Float32 {
                values: Vec::with_capacity(cap),
                valid: Vec::with_capacity(cap),
            },
            DataType::Float64 => Self::Float64 {
                values: Vec::with_capacity(cap),
                valid: Vec::with_capacity(cap),
            },
            DataType::Decimal(_, _) => Self::Decimal {
                mantissas: Vec::with_capacity(cap),
                scales: Vec::with_capacity(cap),
                valid: Vec::with_capacity(cap),
            },
            DataType::Bool => Self::Bool {
                values: Vec::with_capacity(cap),
                valid: Vec::with_capacity(cap),
            },
            DataType::Text => Self::Text {
                values: Vec::with_capacity(cap),
                valid: Vec::with_capacity(cap),
            },
            DataType::Bytes => Self::Bytes {
                values: Vec::with_capacity(cap),
                valid: Vec::with_capacity(cap),
            },
            DataType::Date => Self::Date {
                values: Vec::with_capacity(cap),
                valid: Vec::with_capacity(cap),
            },
            DataType::Timestamp => Self::Timestamp {
                values: Vec::with_capacity(cap),
                valid: Vec::with_capacity(cap),
            },
            DataType::Uuid => Self::Uuid {
                values: Vec::with_capacity(cap),
                valid: Vec::with_capacity(cap),
            },
            DataType::Vector(_) => Self::Vector {
                values: Vec::with_capacity(cap),
                valid: Vec::with_capacity(cap),
            },
        }
    }

    pub fn data_type(&self) -> DataType {
        match self {
            Self::Int8 { .. } => DataType::Int8,
            Self::Int16 { .. } => DataType::Int16,
            Self::Int32 { .. } => DataType::Int32,
            Self::Int64 { .. } => DataType::Int64,
            Self::Float32 { .. } => DataType::Float32,
            Self::Float64 { .. } => DataType::Float64,
            Self::Decimal { .. } => DataType::Decimal(0, 0),
            Self::Bool { .. } => DataType::Bool,
            Self::Text { .. } => DataType::Text,
            Self::Bytes { .. } => DataType::Bytes,
            Self::Date { .. } => DataType::Date,
            Self::Timestamp { .. } => DataType::Timestamp,
            Self::Uuid { .. } => DataType::Uuid,
            Self::Vector { values, .. } => {
                DataType::Vector(values.first().map(|v| v.len()).unwrap_or(0))
            }
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::Int8 { valid, .. }
            | Self::Int16 { valid, .. }
            | Self::Int32 { valid, .. }
            | Self::Int64 { valid, .. }
            | Self::Float32 { valid, .. }
            | Self::Float64 { valid, .. }
            | Self::Decimal { valid, .. }
            | Self::Bool { valid, .. }
            | Self::Text { valid, .. }
            | Self::Bytes { valid, .. }
            | Self::Date { valid, .. }
            | Self::Timestamp { valid, .. }
            | Self::Uuid { valid, .. }
            | Self::Vector { valid, .. } => valid.len(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn push_scalar(&mut self, value: ScalarValue) {
        match (self, value) {
            (Self::Int8 { values, valid }, ScalarValue::Int8(v)) => {
                values.push(v);
                valid.push(true);
            }
            (Self::Int8 { values, valid }, ScalarValue::Null) => {
                values.push(0);
                valid.push(false);
            }
            (Self::Int16 { values, valid }, ScalarValue::Int16(v)) => {
                values.push(v);
                valid.push(true);
            }
            (Self::Int16 { values, valid }, ScalarValue::Null) => {
                values.push(0);
                valid.push(false);
            }
            (Self::Int32 { values, valid }, ScalarValue::Int32(v)) => {
                values.push(v);
                valid.push(true);
            }
            (Self::Int32 { values, valid }, ScalarValue::Null) => {
                values.push(0);
                valid.push(false);
            }
            (Self::Int64 { values, valid }, ScalarValue::Int64(v)) => {
                values.push(v);
                valid.push(true);
            }
            (Self::Int64 { values, valid }, v) if v.as_i64().is_some() => {
                values.push(v.as_i64().unwrap());
                valid.push(true);
            }
            (Self::Int64 { values, valid }, ScalarValue::Null) => {
                values.push(0);
                valid.push(false);
            }
            (Self::Float32 { values, valid }, ScalarValue::Float32(v)) => {
                values.push(v);
                valid.push(true);
            }
            (Self::Float32 { values, valid }, ScalarValue::Null) => {
                values.push(0.0);
                valid.push(false);
            }
            (Self::Float64 { values, valid }, ScalarValue::Float64(v)) => {
                values.push(v);
                valid.push(true);
            }
            (Self::Float64 { values, valid }, v) if v.as_f64().is_some() => {
                values.push(v.as_f64().unwrap());
                valid.push(true);
            }
            (Self::Float64 { values, valid }, ScalarValue::Null) => {
                values.push(0.0);
                valid.push(false);
            }
            (
                Self::Decimal {
                    mantissas,
                    scales,
                    valid,
                },
                ScalarValue::Decimal(m, s),
            ) => {
                mantissas.push(m);
                scales.push(s);
                valid.push(true);
            }
            (
                Self::Decimal {
                    mantissas,
                    scales,
                    valid,
                },
                ScalarValue::Null,
            ) => {
                mantissas.push(0);
                scales.push(0);
                valid.push(false);
            }
            (
                Self::Decimal {
                    mantissas,
                    scales,
                    valid,
                },
                v,
            ) => {
                if let Some((m, s)) = v.as_decimal() {
                    mantissas.push(m);
                    scales.push(s);
                    valid.push(true);
                } else {
                    mantissas.push(0);
                    scales.push(0);
                    valid.push(false);
                }
            }
            (Self::Bool { values, valid }, ScalarValue::Bool(v)) => {
                values.push(v);
                valid.push(true);
            }
            (Self::Bool { values, valid }, ScalarValue::Null) => {
                values.push(false);
                valid.push(false);
            }
            (Self::Text { values, valid }, ScalarValue::Text(v)) => {
                values.push(v);
                valid.push(true);
            }
            (Self::Text { values, valid }, ScalarValue::Null) => {
                values.push(String::new());
                valid.push(false);
            }
            (Self::Text { values, valid }, other) => {
                values.push(other.to_string());
                valid.push(true);
            }
            (Self::Bytes { values, valid }, ScalarValue::Bytes(v)) => {
                values.push(v);
                valid.push(true);
            }
            (Self::Bytes { values, valid }, ScalarValue::Null) => {
                values.push(Vec::new());
                valid.push(false);
            }
            (Self::Date { values, valid }, ScalarValue::Date(v)) => {
                values.push(v);
                valid.push(true);
            }
            (Self::Date { values, valid }, ScalarValue::Null) => {
                values.push(0);
                valid.push(false);
            }
            (Self::Timestamp { values, valid }, ScalarValue::Timestamp(v)) => {
                values.push(v);
                valid.push(true);
            }
            (Self::Timestamp { values, valid }, ScalarValue::Null) => {
                values.push(0);
                valid.push(false);
            }
            (Self::Uuid { values, valid }, ScalarValue::Uuid(v)) => {
                values.push(v);
                valid.push(true);
            }
            (Self::Uuid { values, valid }, ScalarValue::Null) => {
                values.push([0u8; 16]);
                valid.push(false);
            }
            (Self::Vector { values, valid }, ScalarValue::Vector(v)) => {
                values.push(v);
                valid.push(true);
            }
            (Self::Vector { values, valid }, ScalarValue::Null) => {
                values.push(Vec::new());
                valid.push(false);
            }
            // Fallback coercion if value type slightly differs (e.g. Int32 -> Int16/Int8/Float32)
            (Self::Int64 { values, valid }, v) => {
                values.push(v.as_i64().unwrap_or(0));
                valid.push(!v.is_null());
            }
            (Self::Float64 { values, valid }, v) => {
                values.push(v.as_f64().unwrap_or(0.0));
                valid.push(!v.is_null());
            }
            (Self::Int32 { values, valid }, v) => {
                values.push(v.as_i64().unwrap_or(0) as i32);
                valid.push(!v.is_null());
            }
            (Self::Int16 { values, valid }, v) => {
                values.push(v.as_i64().unwrap_or(0) as i16);
                valid.push(!v.is_null());
            }
            (Self::Int8 { values, valid }, v) => {
                values.push(v.as_i64().unwrap_or(0) as i8);
                valid.push(!v.is_null());
            }
            (Self::Float32 { values, valid }, v) => {
                values.push(v.as_f64().unwrap_or(0.0) as f32);
                valid.push(!v.is_null());
            }
            (Self::Bool { values, valid }, v) => {
                values.push(false);
                valid.push(!v.is_null());
            }
            (Self::Bytes { values, valid }, _) => {
                values.push(Vec::new());
                valid.push(false);
            }
            (Self::Date { values, valid }, v) => {
                values.push(v.as_i64().unwrap_or(0) as i32);
                valid.push(!v.is_null());
            }
            (Self::Timestamp { values, valid }, v) => {
                values.push(v.as_i64().unwrap_or(0));
                valid.push(!v.is_null());
            }
            (Self::Uuid { values, valid }, _) => {
                values.push([0u8; 16]);
                valid.push(false);
            }
            (Self::Vector { values, valid }, _) => {
                values.push(Vec::new());
                valid.push(false);
            }
        }
    }

    #[inline]
    pub fn get_scalar(&self, row: usize) -> ScalarValue {
        match self {
            Self::Int8 { values, valid } => {
                if valid[row] {
                    ScalarValue::Int8(values[row])
                } else {
                    ScalarValue::Null
                }
            }
            Self::Int16 { values, valid } => {
                if valid[row] {
                    ScalarValue::Int16(values[row])
                } else {
                    ScalarValue::Null
                }
            }
            Self::Int32 { values, valid } => {
                if valid[row] {
                    ScalarValue::Int32(values[row])
                } else {
                    ScalarValue::Null
                }
            }
            Self::Int64 { values, valid } => {
                if valid[row] {
                    ScalarValue::Int64(values[row])
                } else {
                    ScalarValue::Null
                }
            }
            Self::Float32 { values, valid } => {
                if valid[row] {
                    ScalarValue::Float32(values[row])
                } else {
                    ScalarValue::Null
                }
            }
            Self::Float64 { values, valid } => {
                if valid[row] {
                    ScalarValue::Float64(values[row])
                } else {
                    ScalarValue::Null
                }
            }
            Self::Decimal {
                mantissas,
                scales,
                valid,
            } => {
                if valid[row] {
                    ScalarValue::Decimal(mantissas[row], scales[row])
                } else {
                    ScalarValue::Null
                }
            }
            Self::Bool { values, valid } => {
                if valid[row] {
                    ScalarValue::Bool(values[row])
                } else {
                    ScalarValue::Null
                }
            }
            Self::Text { values, valid } => {
                if valid[row] {
                    ScalarValue::Text(values[row].clone())
                } else {
                    ScalarValue::Null
                }
            }
            Self::Bytes { values, valid } => {
                if valid[row] {
                    ScalarValue::Bytes(values[row].clone())
                } else {
                    ScalarValue::Null
                }
            }
            Self::Date { values, valid } => {
                if valid[row] {
                    ScalarValue::Date(values[row])
                } else {
                    ScalarValue::Null
                }
            }
            Self::Timestamp { values, valid } => {
                if valid[row] {
                    ScalarValue::Timestamp(values[row])
                } else {
                    ScalarValue::Null
                }
            }
            Self::Uuid { values, valid } => {
                if valid[row] {
                    ScalarValue::Uuid(values[row])
                } else {
                    ScalarValue::Null
                }
            }
            Self::Vector { values, valid } => {
                if valid[row] {
                    ScalarValue::Vector(values[row].clone())
                } else {
                    ScalarValue::Null
                }
            }
        }
    }

    /// Gather rows according to a selection vector (compact materialization).
    pub fn take(&self, sel: &[u32]) -> Self {
        match self {
            Self::Int8 { values, valid } => Self::Int8 {
                values: sel.iter().map(|&i| values[i as usize]).collect(),
                valid: sel.iter().map(|&i| valid[i as usize]).collect(),
            },
            Self::Int16 { values, valid } => Self::Int16 {
                values: sel.iter().map(|&i| values[i as usize]).collect(),
                valid: sel.iter().map(|&i| valid[i as usize]).collect(),
            },
            Self::Int32 { values, valid } => Self::Int32 {
                values: sel.iter().map(|&i| values[i as usize]).collect(),
                valid: sel.iter().map(|&i| valid[i as usize]).collect(),
            },
            Self::Int64 { values, valid } => Self::Int64 {
                values: sel.iter().map(|&i| values[i as usize]).collect(),
                valid: sel.iter().map(|&i| valid[i as usize]).collect(),
            },
            Self::Float32 { values, valid } => Self::Float32 {
                values: sel.iter().map(|&i| values[i as usize]).collect(),
                valid: sel.iter().map(|&i| valid[i as usize]).collect(),
            },
            Self::Float64 { values, valid } => Self::Float64 {
                values: sel.iter().map(|&i| values[i as usize]).collect(),
                valid: sel.iter().map(|&i| valid[i as usize]).collect(),
            },
            Self::Decimal {
                mantissas,
                scales,
                valid,
            } => Self::Decimal {
                mantissas: sel.iter().map(|&i| mantissas[i as usize]).collect(),
                scales: sel.iter().map(|&i| scales[i as usize]).collect(),
                valid: sel.iter().map(|&i| valid[i as usize]).collect(),
            },
            Self::Bool { values, valid } => Self::Bool {
                values: sel.iter().map(|&i| values[i as usize]).collect(),
                valid: sel.iter().map(|&i| valid[i as usize]).collect(),
            },
            Self::Text { values, valid } => Self::Text {
                values: sel.iter().map(|&i| values[i as usize].clone()).collect(),
                valid: sel.iter().map(|&i| valid[i as usize]).collect(),
            },
            Self::Bytes { values, valid } => Self::Bytes {
                values: sel.iter().map(|&i| values[i as usize].clone()).collect(),
                valid: sel.iter().map(|&i| valid[i as usize]).collect(),
            },
            Self::Date { values, valid } => Self::Date {
                values: sel.iter().map(|&i| values[i as usize]).collect(),
                valid: sel.iter().map(|&i| valid[i as usize]).collect(),
            },
            Self::Timestamp { values, valid } => Self::Timestamp {
                values: sel.iter().map(|&i| values[i as usize]).collect(),
                valid: sel.iter().map(|&i| valid[i as usize]).collect(),
            },
            Self::Uuid { values, valid } => Self::Uuid {
                values: sel.iter().map(|&i| values[i as usize]).collect(),
                valid: sel.iter().map(|&i| valid[i as usize]).collect(),
            },
            Self::Vector { values, valid } => Self::Vector {
                values: sel.iter().map(|&i| values[i as usize].clone()).collect(),
                valid: sel.iter().map(|&i| valid[i as usize]).collect(),
            },
        }
    }
}

/// Vectorized Columnar DataBatch (up to `DEFAULT_BATCH_SIZE` rows) with late-materialization Selection Vector.
#[derive(Debug, Clone)]
pub struct DataBatch {
    pub columns: Vec<ColumnVector>,
    pub num_rows: usize,
    pub selection: Option<Vec<u32>>,
}

impl DataBatch {
    pub fn empty(schema: &[OutputColumn]) -> Self {
        Self {
            columns: schema
                .iter()
                .map(|c| ColumnVector::with_capacity(&c.data_type, 0))
                .collect(),
            num_rows: 0,
            selection: None,
        }
    }

    pub fn from_rows(schema: &[OutputColumn], rows: &[Row]) -> Self {
        let mut columns: Vec<ColumnVector> = schema
            .iter()
            .map(|c| ColumnVector::with_capacity(&c.data_type, rows.len()))
            .collect();
        for row in rows {
            for (col, val) in columns.iter_mut().zip(row.iter()) {
                col.push_scalar(val.clone());
            }
        }
        Self {
            columns,
            num_rows: rows.len(),
            selection: None,
        }
    }

    #[inline]
    pub fn active_len(&self) -> usize {
        self.selection
            .as_ref()
            .map(|s| s.len())
            .unwrap_or(self.num_rows)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.active_len() == 0
    }

    /// Materialize the selection vector so rows are contiguous `0..active_len()`.
    pub fn compact(&self) -> Self {
        let Some(sel) = &self.selection else {
            return self.clone();
        };
        let columns = self.columns.iter().map(|c| c.take(sel)).collect();
        Self {
            columns,
            num_rows: sel.len(),
            selection: None,
        }
    }

    pub fn to_rows(&self) -> Vec<Row> {
        let n = self.active_len();
        let ncols = self.columns.len();
        let mut rows = Vec::with_capacity(n);
        match &self.selection {
            None => {
                for r in 0..self.num_rows {
                    let mut row = Vec::with_capacity(ncols);
                    for col in &self.columns {
                        row.push(col.get_scalar(r));
                    }
                    rows.push(row);
                }
            }
            Some(sel) => {
                for &idx in sel {
                    let r = idx as usize;
                    let mut row = Vec::with_capacity(ncols);
                    for col in &self.columns {
                        row.push(col.get_scalar(r));
                    }
                    rows.push(row);
                }
            }
        }
        rows
    }

    #[inline]
    pub fn get_row(&self, raw_idx: usize) -> Row {
        let mut row = Vec::with_capacity(self.columns.len());
        for col in &self.columns {
            row.push(col.get_scalar(raw_idx));
        }
        row
    }
}

/// Abstract table data source decoupling the Vectorized Executor from underlying storage
/// (supports real disk/buffer-pool/MVCC/B+Tree storage as well as in-memory test fixtures).
pub trait TableDataSource {
    fn seq_scan(
        &self,
        table_id: u32,
        projection: &[usize],
        batch_size: usize,
    ) -> DqlResult<Vec<DataBatch>>;

    fn index_scan(
        &self,
        table_id: u32,
        index_name: &str,
        bounds: &IndexBounds,
        projection: &[usize],
        batch_size: usize,
    ) -> DqlResult<Vec<DataBatch>>;

    fn nextval(&self, name: &str) -> DqlResult<i64> {
        Err(dql_err!(
            ErrorCode::Unsupported,
            "executor::nextval",
            "sequence '{}' unavailable in this execution context",
            name
        ))
    }

    fn currval(&self, name: &str) -> DqlResult<i64> {
        Err(dql_err!(
            ErrorCode::Unsupported,
            "executor::currval",
            "sequence '{}' unavailable in this execution context",
            name
        ))
    }

    fn setval(&self, name: &str, _value: i64, _is_called: bool) -> DqlResult<i64> {
        Err(dql_err!(
            ErrorCode::Unsupported,
            "executor::setval",
            "sequence '{}' unavailable in this execution context",
            name
        ))
    }

    fn current_user(&self) -> &str {
        crate::auth::DEFAULT_ROOT_USER
    }

    fn last_insert_id(&self) -> i64 {
        0
    }

    fn check_cancel(&self) -> DqlResult<()> {
        Ok(())
    }
}

/// Execute a `PhysicalPlan` using the Vectorized Batch Engine with default `work_mem`.
pub fn execute_plan(
    plan: &PhysicalPlan,
    source: &dyn TableDataSource,
    batch_size: usize,
) -> DqlResult<Vec<DataBatch>> {
    execute_plan_with_options(
        plan,
        source,
        ExecOptions {
            batch_size,
            ..Default::default()
        },
    )
}

/// Execute a `PhysicalPlan` using the Vectorized Batch Engine with explicit `ExecOptions`
/// (batch size, `work_mem` spill threshold, per-query memory limit, cancellation & timeout).
pub fn execute_plan_with_options(
    plan: &PhysicalPlan,
    source: &dyn TableDataSource,
    opts: ExecOptions,
) -> DqlResult<Vec<DataBatch>> {
    execute_plan_ref(plan, source, &opts)
}

fn execute_plan_ref(
    plan: &PhysicalPlan,
    source: &dyn TableDataSource,
    opts: &ExecOptions,
) -> DqlResult<Vec<DataBatch>> {
    opts.check_cancel()?;
    source.check_cancel()?;
    let batch_size = opts.batch_size;
    match plan {
        PhysicalPlan::Values { rows, schema, .. } => {
            let dummy = DataBatch {
                columns: Vec::new(),
                num_rows: 1,
                selection: None,
            };
            let mut out_rows = Vec::with_capacity(rows.len());
            for row_exprs in rows {
                let mut vals = Vec::with_capacity(row_exprs.len());
                for expr in row_exprs {
                    vals.push(eval_scalar_expr(&expr.expr, &dummy, 0, source, batch_size)?);
                }
                out_rows.push(vals);
            }
            Ok(vec![DataBatch::from_rows(schema, &out_rows)])
        }

        PhysicalPlan::SeqScan {
            table_id,
            projection,
            predicate,
            ..
        } => {
            let batches = source.seq_scan(*table_id, projection, batch_size)?;
            if let Some(pred) = predicate {
                let mut filtered = Vec::with_capacity(batches.len());
                for batch in batches {
                    opts.check_cancel()?;
                    let b = apply_vectorized_filter(batch, &pred.expr, source, batch_size)?;
                    if !b.is_empty() {
                        filtered.push(b);
                    }
                }
                Ok(filtered)
            } else {
                Ok(batches)
            }
        }

        PhysicalPlan::IndexScan {
            index_name,
            table_id,
            projection,
            bounds,
            residual_predicate,
            ..
        } => {
            let batches =
                source.index_scan(*table_id, index_name, bounds, projection, batch_size)?;
            if let Some(pred) = residual_predicate {
                let mut filtered = Vec::with_capacity(batches.len());
                for batch in batches {
                    opts.check_cancel()?;
                    let b = apply_vectorized_filter(batch, &pred.expr, source, batch_size)?;
                    if !b.is_empty() {
                        filtered.push(b);
                    }
                }
                Ok(filtered)
            } else {
                Ok(batches)
            }
        }

        PhysicalPlan::CteScan { plan, .. } => execute_plan_ref(plan, source, opts),

        PhysicalPlan::Filter {
            input, predicate, ..
        } => {
            let batches = execute_plan_ref(input, source, opts)?;
            let mut out = Vec::with_capacity(batches.len());
            for batch in batches {
                opts.check_cancel()?;
                let b = apply_vectorized_filter(batch, &predicate.expr, source, batch_size)?;
                if !b.is_empty() {
                    out.push(b);
                }
            }
            Ok(out)
        }

        PhysicalPlan::Project {
            input,
            expressions,
            schema,
            ..
        } => {
            let batches = execute_plan_ref(input, source, opts)?;
            let mut out = Vec::with_capacity(batches.len());
            for batch in batches {
                if batch.is_empty() {
                    continue;
                }
                opts.check_cancel()?;
                let projected =
                    eval_project_batch(&batch, expressions, schema, source, batch_size)?;
                if !projected.is_empty() {
                    out.push(projected);
                }
            }
            Ok(out)
        }

        PhysicalPlan::HashJoin {
            left,
            right,
            join_type,
            build_left,
            left_keys,
            right_keys,
            residual_condition,
            early_limit,
            schema,
            ..
        } => {
            let left_batches = execute_plan_ref(left, source, opts)?;
            let right_batches = execute_plan_ref(right, source, opts)?;
            execute_hash_join(
                &left_batches,
                &right_batches,
                left.schema(),
                right.schema(),
                *join_type,
                *build_left,
                left_keys,
                right_keys,
                residual_condition.as_ref(),
                *early_limit,
                schema,
                source,
                opts,
            )
        }

        PhysicalPlan::NestedLoopJoin {
            left,
            right,
            join_type,
            condition,
            early_limit,
            schema,
            ..
        } => {
            let left_batches = execute_plan_ref(left, source, opts)?;
            let right_batches = execute_plan_ref(right, source, opts)?;
            execute_nested_loop_join(
                &left_batches,
                &right_batches,
                left.schema(),
                right.schema(),
                *join_type,
                condition.as_ref(),
                *early_limit,
                schema,
                source,
                opts,
            )
        }

        PhysicalPlan::HashAggregate {
            input,
            group_keys,
            aggregates,
            having,
            schema,
            ..
        } => {
            // K3: Streaming Aggregation directly over NestedLoopJoin (zero intermediate row materialization!).
            // Prevents OOM on non-equi / cross join aggregates like `SELECT COUNT(*) FROM r a, r b WHERE a.v + b.v < 0`.
            if let PhysicalPlan::NestedLoopJoin {
                left,
                right,
                join_type,
                condition,
                early_limit: None,
                schema: join_schema,
                ..
            } = input.as_ref()
            {
                let left_batches = execute_plan_ref(left, source, opts)?;
                let right_batches = execute_plan_ref(right, source, opts)?;
                return execute_aggregate_over_nlj(
                    &left_batches,
                    &right_batches,
                    left.schema(),
                    right.schema(),
                    *join_type,
                    condition.as_ref(),
                    join_schema,
                    group_keys,
                    aggregates,
                    having.as_ref(),
                    schema,
                    source,
                    opts,
                );
            }
            let batches = execute_plan_ref(input, source, opts)?;
            execute_hash_aggregate(
                &batches,
                group_keys,
                aggregates,
                having.as_ref(),
                schema,
                source,
                batch_size,
            )
        }

        PhysicalPlan::Window {
            input,
            windows,
            schema,
            ..
        } => {
            let batches = execute_plan_ref(input, source, opts)?;
            window::execute_window(&batches, windows, schema, source, batch_size)
        }

        PhysicalPlan::Distinct { input, schema, .. } => {
            let batches = execute_plan_ref(input, source, opts)?;
            let mut seen: FxHashSet<CompositeKey> = FxHashSet::default();
            let mut unique_rows = Vec::new();
            for batch in batches {
                opts.check_cancel()?;
                for row in batch.to_rows() {
                    let key = CompositeKey(row.iter().map(ScalarValue::to_key).collect());
                    if seen.insert(key) {
                        unique_rows.push(row);
                    }
                }
            }
            Ok(chunk_rows(schema, unique_rows, batch_size))
        }

        PhysicalPlan::Sort {
            input,
            items,
            schema,
            ..
        } => {
            let batches = execute_plan_ref(input, source, opts)?;
            opts.check_cancel()?;
            external_sort::execute_sort(&batches, items, schema, source, batch_size, opts.work_mem)
        }

        PhysicalPlan::TopN {
            input,
            items,
            limit,
            offset,
            schema,
            ..
        } => {
            let batches = execute_plan_ref(input, source, opts)?;
            let max_keep = limit.saturating_add(*offset);
            if max_keep == 0 {
                return Ok(Vec::new());
            }
            opts.check_cancel()?;
            execute_top_n(&batches, items, *limit, *offset, schema, source, batch_size)
        }

        PhysicalPlan::Limit {
            input,
            limit,
            offset,
            schema,
            ..
        } => {
            let batches = execute_plan_ref(input, source, opts)?;
            let mut skipped = 0usize;
            let mut remaining = limit.unwrap_or(usize::MAX);
            let mut out_rows = Vec::new();
            for batch in batches {
                if remaining == 0 {
                    break;
                }
                let rows = batch.to_rows();
                for row in rows {
                    if skipped < *offset {
                        skipped += 1;
                        continue;
                    }
                    if remaining == 0 {
                        break;
                    }
                    out_rows.push(row);
                    remaining -= 1;
                }
            }
            Ok(chunk_rows(schema, out_rows, batch_size))
        }

        PhysicalPlan::SetOp {
            op,
            left,
            right,
            schema,
            ..
        } => {
            let left_rows = flatten_batches(&execute_plan_ref(left, source, opts)?);
            let right_rows = flatten_batches(&execute_plan_ref(right, source, opts)?);
            let result = match op {
                SetOperator::UnionAll => {
                    let mut out = left_rows;
                    out.extend(right_rows);
                    out
                }
                SetOperator::Union => {
                    let mut seen: FxHashSet<CompositeKey> = FxHashSet::default();
                    let mut out = Vec::new();
                    for row in left_rows.into_iter().chain(right_rows) {
                        let k = CompositeKey(row.iter().map(ScalarValue::to_key).collect());
                        if seen.insert(k) {
                            out.push(row);
                        }
                    }
                    out
                }
                SetOperator::Intersect => {
                    let right_set: FxHashSet<CompositeKey> = right_rows
                        .iter()
                        .map(|r| CompositeKey(r.iter().map(ScalarValue::to_key).collect()))
                        .collect();
                    let mut seen: FxHashSet<CompositeKey> = FxHashSet::default();
                    let mut out = Vec::new();
                    for row in left_rows {
                        let k = CompositeKey(row.iter().map(ScalarValue::to_key).collect());
                        if right_set.contains(&k) && seen.insert(k) {
                            out.push(row);
                        }
                    }
                    out
                }
                SetOperator::Except => {
                    let right_set: FxHashSet<CompositeKey> = right_rows
                        .iter()
                        .map(|r| CompositeKey(r.iter().map(ScalarValue::to_key).collect()))
                        .collect();
                    let mut seen: FxHashSet<CompositeKey> = FxHashSet::default();
                    let mut out = Vec::new();
                    for row in left_rows {
                        let k = CompositeKey(row.iter().map(ScalarValue::to_key).collect());
                        if !right_set.contains(&k) && seen.insert(k) {
                            out.push(row);
                        }
                    }
                    out
                }
            };
            Ok(chunk_rows(schema, result, batch_size))
        }
    }
}

pub fn flatten_batches(batches: &[DataBatch]) -> Vec<Row> {
    let total: usize = batches.iter().map(|b| b.active_len()).sum();
    let mut out = Vec::with_capacity(total);
    for b in batches {
        out.extend(b.to_rows());
    }
    out
}

pub fn chunk_rows(schema: &[OutputColumn], rows: Vec<Row>, batch_size: usize) -> Vec<DataBatch> {
    if rows.is_empty() {
        return Vec::new();
    }
    let chunk_sz = batch_size.max(1);
    rows.chunks(chunk_sz)
        .map(|chunk| DataBatch::from_rows(schema, chunk))
        .collect()
}

// =============================================================================
// VECTORIZED FAST FILTER ENGINE (Selection Vector + AVX2-friendly tight loops)
// =============================================================================

fn apply_vectorized_filter(
    mut batch: DataBatch,
    pred: &BoundExpr,
    source: &dyn TableDataSource,
    batch_size: usize,
) -> DqlResult<DataBatch> {
    if batch.is_empty() {
        return Ok(batch);
    }

    // Specialized zero-allocation vectorized fast path for `col OP literal` on typed contiguous arrays!
    if let Some(new_sel) = try_fast_column_filter(&batch, pred) {
        batch.selection = Some(new_sel);
        return Ok(batch);
    }

    // Compound AND: refine selection vector sequentially!
    if let BoundExpr::Binary {
        left,
        op: BinaryOperator::And,
        right,
    } = pred
    {
        let b1 = apply_vectorized_filter(batch, left, source, batch_size)?;
        return apply_vectorized_filter(b1, right, source, batch_size);
    }

    // General row-evaluated selection vector filter (still avoids copying row data!)
    let mut out_sel = Vec::with_capacity(batch.active_len());
    match &batch.selection {
        None => {
            for r in 0..batch.num_rows {
                if eval_bool(&batch, pred, r, source, batch_size)? {
                    out_sel.push(r as u32);
                }
            }
        }
        Some(sel) => {
            for &idx in sel {
                if eval_bool(&batch, pred, idx as usize, source, batch_size)? {
                    out_sel.push(idx);
                }
            }
        }
    }
    batch.selection = Some(out_sel);
    Ok(batch)
}

/// Tight columnar loop over `&[i32]`, `&[i64]`, `&[f64]`, `&[String]`, `&[bool]` — zero ScalarValue boxing!
fn try_fast_column_filter(batch: &DataBatch, pred: &BoundExpr) -> Option<Vec<u32>> {
    let BoundExpr::Binary { left, op, right } = pred else {
        return None;
    };
    let (col_idx, eff_op, lit) = match (left.as_ref(), right.as_ref()) {
        (BoundExpr::Column(c), BoundExpr::Literal(v)) => (*c, *op, v),
        (BoundExpr::Literal(v), BoundExpr::Column(c)) => {
            let flipped = match op {
                BinaryOperator::Eq => BinaryOperator::Eq,
                BinaryOperator::NotEq => BinaryOperator::NotEq,
                BinaryOperator::Lt => BinaryOperator::Gt,
                BinaryOperator::Lte => BinaryOperator::Gte,
                BinaryOperator::Gt => BinaryOperator::Lt,
                BinaryOperator::Gte => BinaryOperator::Lte,
                _ => return None,
            };
            (*c, flipped, v)
        }
        _ => return None,
    };
    if lit.is_null() {
        return None;
    }
    if !matches!(
        eff_op,
        BinaryOperator::Eq
            | BinaryOperator::NotEq
            | BinaryOperator::Lt
            | BinaryOperator::Lte
            | BinaryOperator::Gt
            | BinaryOperator::Gte
    ) {
        return None;
    }

    let col = batch.columns.get(col_idx)?;
    let mut out = Vec::with_capacity(batch.active_len() / 2 + 1);

    macro_rules! filter_num_col {
        ($values:expr, $valid:expr, $target:expr) => {{
            let target = $target;
            match &batch.selection {
                None => match eff_op {
                    BinaryOperator::Eq => {
                        for i in 0..batch.num_rows {
                            if $valid[i] && $values[i] == target {
                                out.push(i as u32);
                            }
                        }
                    }
                    BinaryOperator::NotEq => {
                        for i in 0..batch.num_rows {
                            if $valid[i] && $values[i] != target {
                                out.push(i as u32);
                            }
                        }
                    }
                    BinaryOperator::Lt => {
                        for i in 0..batch.num_rows {
                            if $valid[i] && $values[i] < target {
                                out.push(i as u32);
                            }
                        }
                    }
                    BinaryOperator::Lte => {
                        for i in 0..batch.num_rows {
                            if $valid[i] && $values[i] <= target {
                                out.push(i as u32);
                            }
                        }
                    }
                    BinaryOperator::Gt => {
                        for i in 0..batch.num_rows {
                            if $valid[i] && $values[i] > target {
                                out.push(i as u32);
                            }
                        }
                    }
                    BinaryOperator::Gte => {
                        for i in 0..batch.num_rows {
                            if $valid[i] && $values[i] >= target {
                                out.push(i as u32);
                            }
                        }
                    }
                    _ => unreachable!(),
                },
                Some(sel) => match eff_op {
                    BinaryOperator::Eq => {
                        for &idx in sel {
                            let i = idx as usize;
                            if $valid[i] && $values[i] == target {
                                out.push(idx);
                            }
                        }
                    }
                    BinaryOperator::NotEq => {
                        for &idx in sel {
                            let i = idx as usize;
                            if $valid[i] && $values[i] != target {
                                out.push(idx);
                            }
                        }
                    }
                    BinaryOperator::Lt => {
                        for &idx in sel {
                            let i = idx as usize;
                            if $valid[i] && $values[i] < target {
                                out.push(idx);
                            }
                        }
                    }
                    BinaryOperator::Lte => {
                        for &idx in sel {
                            let i = idx as usize;
                            if $valid[i] && $values[i] <= target {
                                out.push(idx);
                            }
                        }
                    }
                    BinaryOperator::Gt => {
                        for &idx in sel {
                            let i = idx as usize;
                            if $valid[i] && $values[i] > target {
                                out.push(idx);
                            }
                        }
                    }
                    BinaryOperator::Gte => {
                        for &idx in sel {
                            let i = idx as usize;
                            if $valid[i] && $values[i] >= target {
                                out.push(idx);
                            }
                        }
                    }
                    _ => unreachable!(),
                },
            }
            Some(out)
        }};
    }

    match col {
        ColumnVector::Int32 { values, valid } => {
            let t = lit.as_i64()?;
            if t < i32::MIN as i64 || t > i32::MAX as i64 {
                return None;
            }
            filter_num_col!(values, valid, t as i32)
        }
        ColumnVector::Int64 { values, valid } => {
            let t = lit.as_i64()?;
            filter_num_col!(values, valid, t)
        }
        ColumnVector::Float64 { values, valid } => {
            let t = lit.as_f64()?;
            if t.is_nan() {
                return None;
            }
            filter_num_col!(values, valid, t)
        }
        ColumnVector::Text { values, valid } => {
            let ScalarValue::Text(target) = lit else {
                return None;
            };
            let target_str = target.as_str();
            let check = |s: &str| match eff_op {
                BinaryOperator::Eq => s == target_str,
                BinaryOperator::NotEq => s != target_str,
                BinaryOperator::Lt => s < target_str,
                BinaryOperator::Lte => s <= target_str,
                BinaryOperator::Gt => s > target_str,
                BinaryOperator::Gte => s >= target_str,
                _ => false,
            };
            match &batch.selection {
                None => {
                    for i in 0..batch.num_rows {
                        if valid[i] && check(values[i].as_str()) {
                            out.push(i as u32);
                        }
                    }
                }
                Some(sel) => {
                    for &idx in sel {
                        let i = idx as usize;
                        if valid[i] && check(values[i].as_str()) {
                            out.push(idx);
                        }
                    }
                }
            }
            Some(out)
        }
        _ => None,
    }
}

fn eval_project_batch(
    batch: &DataBatch,
    expressions: &[TypedExpr],
    schema: &[OutputColumn],
    source: &dyn TableDataSource,
    batch_size: usize,
) -> DqlResult<DataBatch> {
    let n = batch.active_len();
    let mut columns = Vec::with_capacity(expressions.len());

    for (expr, out_col) in expressions.iter().zip(schema.iter()) {
        // Zero-copy pass-through when projecting a raw column directly!
        if let BoundExpr::Column(cidx) = expr.expr
            && let Some(src_col) = batch.columns.get(cidx)
        {
            let col = match &batch.selection {
                None => src_col.clone(),
                Some(sel) => src_col.take(sel),
            };
            columns.push(col);
            continue;
        }
        let mut col = ColumnVector::with_capacity(&out_col.data_type, n);
        match &batch.selection {
            None => {
                for r in 0..batch.num_rows {
                    let v = eval_scalar_expr(&expr.expr, batch, r, source, batch_size)?;
                    col.push_scalar(v);
                }
            }
            Some(sel) => {
                for &idx in sel {
                    let v = eval_scalar_expr(&expr.expr, batch, idx as usize, source, batch_size)?;
                    col.push_scalar(v);
                }
            }
        }
        columns.push(col);
    }

    Ok(DataBatch {
        columns,
        num_rows: n,
        selection: None,
    })
}

// =============================================================================
// VECTORIZED FXHASH JOIN (Supports INNER, LEFT, RIGHT, FULL + Multi-Key + Residual)
// =============================================================================

#[allow(clippy::too_many_arguments)]
fn execute_hash_join(
    left_batches: &[DataBatch],
    right_batches: &[DataBatch],
    left_schema: &[OutputColumn],
    right_schema: &[OutputColumn],
    join_type: JoinType,
    build_left: bool,
    left_keys: &[TypedExpr],
    right_keys: &[TypedExpr],
    residual: Option<&TypedExpr>,
    early_limit: Option<usize>,
    out_schema: &[OutputColumn],
    source: &dyn TableDataSource,
    opts: &ExecOptions,
) -> DqlResult<Vec<DataBatch>> {
    let batch_size = opts.batch_size;
    if early_limit == Some(0) {
        return Ok(Vec::new());
    }
    // Ultra-fast zero-boxing columnar path for single integer-key INNER joins without residual!
    if join_type == JoinType::Inner
        && residual.is_none()
        && left_keys.len() == 1
        && right_keys.len() == 1
        && let (BoundExpr::Column(lcol), BoundExpr::Column(rcol)) =
            (&left_keys[0].expr, &right_keys[0].expr)
        && let Some(res) = try_fast_int_columnar_inner_join(
            left_batches,
            right_batches,
            *lcol,
            *rcol,
            build_left,
            early_limit,
            out_schema,
            opts,
        )?
    {
        return Ok(res);
    }

    // General path: extract keys & rows directly from batches (zero per-row DataBatch allocations!).
    let (left_rows, left_key_list) =
        extract_rows_and_keys(left_batches, left_keys, source, batch_size)?;
    let (right_rows, right_key_list) =
        extract_rows_and_keys(right_batches, right_keys, source, batch_size)?;

    let left_width = left_schema.len();
    let right_width = right_schema.len();
    let total_width = (left_width + right_width).max(1);
    let est_row_bytes = total_width * 40 + 24;
    let null_left = vec![ScalarValue::Null; left_width];
    let null_right = vec![ScalarValue::Null; right_width];

    let mut out_rows: Vec<Row> = Vec::new();
    let mut ops_tick: usize = 0;

    if build_left {
        let mut ht: FxHashMap<&CompositeKey, Vec<usize>> = FxHashMap::default();
        let mut left_matched = vec![false; left_rows.len()];

        for (li, key) in left_key_list.iter().enumerate() {
            if !key.has_null() {
                ht.entry(key).or_default().push(li);
            }
        }

        'outer_bl: for (ri, rrow) in right_rows.iter().enumerate() {
            let key = &right_key_list[ri];
            let mut r_matched = false;

            if !key.has_null()
                && let Some(matches) = ht.get(key)
            {
                for &li in matches {
                    ops_tick = ops_tick.wrapping_add(1);
                    if (ops_tick & 4095) == 0 {
                        opts.check_cancel()?;
                    }
                    let mut combined = Vec::with_capacity(left_width + right_width);
                    combined.extend_from_slice(&left_rows[li]);
                    combined.extend_from_slice(rrow);
                    if check_residual(&combined, residual, out_schema, source, batch_size)? {
                        left_matched[li] = true;
                        r_matched = true;
                        out_rows.push(combined);
                        if let Some(lim) = early_limit
                            && out_rows.len() >= lim
                        {
                            break 'outer_bl;
                        }
                        if (out_rows.len() & 1023) == 0 {
                            opts.check_memory(out_rows.len().saturating_mul(est_row_bytes))?;
                        }
                    }
                }
            }

            if !r_matched && matches!(join_type, JoinType::Right | JoinType::Full) {
                let mut combined = Vec::with_capacity(left_width + right_width);
                combined.extend_from_slice(&null_left);
                combined.extend_from_slice(rrow);
                out_rows.push(combined);
                if let Some(lim) = early_limit
                    && out_rows.len() >= lim
                {
                    break 'outer_bl;
                }
                if (out_rows.len() & 1023) == 0 {
                    opts.check_memory(out_rows.len().saturating_mul(est_row_bytes))?;
                }
            }
        }

        if matches!(join_type, JoinType::Left | JoinType::Full)
            && early_limit.is_none_or(|lim| out_rows.len() < lim)
        {
            for (li, matched) in left_matched.into_iter().enumerate() {
                if !matched {
                    let mut combined = Vec::with_capacity(left_width + right_width);
                    combined.extend_from_slice(&left_rows[li]);
                    combined.extend_from_slice(&null_right);
                    out_rows.push(combined);
                    if let Some(lim) = early_limit
                        && out_rows.len() >= lim
                    {
                        break;
                    }
                    if (out_rows.len() & 1023) == 0 {
                        opts.check_memory(out_rows.len().saturating_mul(est_row_bytes))?;
                    }
                }
            }
        }
    } else {
        let mut ht: FxHashMap<&CompositeKey, Vec<usize>> = FxHashMap::default();
        let mut right_matched = vec![false; right_rows.len()];

        for (ri, key) in right_key_list.iter().enumerate() {
            if !key.has_null() {
                ht.entry(key).or_default().push(ri);
            }
        }

        'outer_br: for (li, lrow) in left_rows.iter().enumerate() {
            let key = &left_key_list[li];
            let mut l_matched = false;

            if !key.has_null()
                && let Some(matches) = ht.get(key)
            {
                for &ri in matches {
                    ops_tick = ops_tick.wrapping_add(1);
                    if (ops_tick & 4095) == 0 {
                        opts.check_cancel()?;
                    }
                    let mut combined = Vec::with_capacity(left_width + right_width);
                    combined.extend_from_slice(lrow);
                    combined.extend_from_slice(&right_rows[ri]);
                    if check_residual(&combined, residual, out_schema, source, batch_size)? {
                        right_matched[ri] = true;
                        l_matched = true;
                        out_rows.push(combined);
                        if let Some(lim) = early_limit
                            && out_rows.len() >= lim
                        {
                            break 'outer_br;
                        }
                        if (out_rows.len() & 1023) == 0 {
                            opts.check_memory(out_rows.len().saturating_mul(est_row_bytes))?;
                        }
                    }
                }
            }

            if !l_matched && matches!(join_type, JoinType::Left | JoinType::Full) {
                let mut combined = Vec::with_capacity(left_width + right_width);
                combined.extend_from_slice(lrow);
                combined.extend_from_slice(&null_right);
                out_rows.push(combined);
                if let Some(lim) = early_limit
                    && out_rows.len() >= lim
                {
                    break 'outer_br;
                }
                if (out_rows.len() & 1023) == 0 {
                    opts.check_memory(out_rows.len().saturating_mul(est_row_bytes))?;
                }
            }
        }

        if matches!(join_type, JoinType::Right | JoinType::Full)
            && early_limit.is_none_or(|lim| out_rows.len() < lim)
        {
            for (ri, matched) in right_matched.into_iter().enumerate() {
                if !matched {
                    let mut combined = Vec::with_capacity(left_width + right_width);
                    combined.extend_from_slice(&null_left);
                    combined.extend_from_slice(&right_rows[ri]);
                    out_rows.push(combined);
                    if let Some(lim) = early_limit
                        && out_rows.len() >= lim
                    {
                        break;
                    }
                    if (out_rows.len() & 1023) == 0 {
                        opts.check_memory(out_rows.len().saturating_mul(est_row_bytes))?;
                    }
                }
            }
        }
    }

    Ok(chunk_rows(out_schema, out_rows, batch_size))
}

fn extract_rows_and_keys(
    batches: &[DataBatch],
    keys: &[TypedExpr],
    source: &dyn TableDataSource,
    batch_size: usize,
) -> DqlResult<(Vec<Row>, Vec<CompositeKey>)> {
    let total: usize = batches.iter().map(|b| b.active_len()).sum();
    let mut rows = Vec::with_capacity(total);
    let mut out_keys = Vec::with_capacity(total);
    for batch in batches {
        match &batch.selection {
            None => {
                for r in 0..batch.num_rows {
                    out_keys.push(eval_join_key(keys, batch, r, source, batch_size)?);
                    rows.push(batch.get_row(r));
                }
            }
            Some(sel) => {
                for &idx in sel {
                    let r = idx as usize;
                    out_keys.push(eval_join_key(keys, batch, r, source, batch_size)?);
                    rows.push(batch.get_row(r));
                }
            }
        }
    }
    Ok((rows, out_keys))
}

/// Zero-boxing columnar integer hash join: builds `FxHashMap<i64, (u32, u32)>` (with chained overflow)
/// directly on integer column vectors and materializes columnar output batches!
#[allow(clippy::too_many_arguments)]
fn try_fast_int_columnar_inner_join(
    left_batches: &[DataBatch],
    right_batches: &[DataBatch],
    lcol: usize,
    rcol: usize,
    build_left: bool,
    early_limit: Option<usize>,
    out_schema: &[OutputColumn],
    opts: &ExecOptions,
) -> DqlResult<Option<Vec<DataBatch>>> {
    let batch_size = opts.batch_size;
    if left_batches.is_empty() || right_batches.is_empty() {
        return Ok(Some(Vec::new()));
    }
    let is_int_col =
        |cv: &ColumnVector| matches!(cv, ColumnVector::Int32 { .. } | ColumnVector::Int64 { .. });
    let Some(lc) = left_batches[0].columns.get(lcol) else {
        return Ok(None);
    };
    let Some(rc) = right_batches[0].columns.get(rcol) else {
        return Ok(None);
    };
    if !is_int_col(lc) || !is_int_col(rc) {
        return Ok(None);
    }

    // Compact batches once if they carry selection vectors so direct indexing is branchless.
    let left_compact: Vec<DataBatch> = left_batches
        .iter()
        .filter(|b| !b.is_empty())
        .map(DataBatch::compact)
        .collect();
    let right_compact: Vec<DataBatch> = right_batches
        .iter()
        .filter(|b| !b.is_empty())
        .map(DataBatch::compact)
        .collect();
    if left_compact.is_empty() || right_compact.is_empty() {
        return Ok(Some(Vec::new()));
    }

    // Build flat hash table: head pointer per key + linked next array (ZERO Vec allocation per key!)
    #[inline]
    fn get_i64(col: &ColumnVector, row: usize) -> Option<i64> {
        match col {
            ColumnVector::Int32 { values, valid } => {
                if valid[row] {
                    Some(values[row] as i64)
                } else {
                    None
                }
            }
            ColumnVector::Int64 { values, valid } => {
                if valid[row] {
                    Some(values[row])
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    let (build_batches, build_col, probe_batches, probe_col) = if build_left {
        (&left_compact, lcol, &right_compact, rcol)
    } else {
        (&right_compact, rcol, &left_compact, lcol)
    };

    let build_total: usize = build_batches.iter().map(|b| b.num_rows).sum();
    let mut head: FxHashMap<i64, u32> = FxHashMap::default();
    head.reserve(build_total);
    let mut build_coords: Vec<(u32, u32)> = Vec::with_capacity(build_total);
    let mut next_link: Vec<u32> = Vec::with_capacity(build_total);
    const NONE_IDX: u32 = u32::MAX;

    for (bi, b) in build_batches.iter().enumerate() {
        let col = &b.columns[build_col];
        for r in 0..b.num_rows {
            if let Some(k) = get_i64(col, r) {
                let entry_idx = build_coords.len() as u32;
                build_coords.push((bi as u32, r as u32));
                let prev = head.insert(k, entry_idx).unwrap_or(NONE_IDX);
                next_link.push(prev);
            }
        }
    }

    // Probe and collect matched coordinate pairs `(left_coord, right_coord)`.
    let mut left_coords: Vec<(u32, u32)> = Vec::with_capacity(batch_size);
    let mut right_coords: Vec<(u32, u32)> = Vec::with_capacity(batch_size);
    let mut out_batches: Vec<DataBatch> = Vec::new();
    let mut emitted_rows: usize = 0;
    let est_row_bytes = out_schema.len().max(1) * 24;
    let mut ops_tick: usize = 0;

    'probe: for (pbi, pb) in probe_batches.iter().enumerate() {
        let col = &pb.columns[probe_col];
        for pr in 0..pb.num_rows {
            ops_tick = ops_tick.wrapping_add(1);
            if (ops_tick & 4095) == 0 {
                opts.check_cancel()?;
            }
            if let Some(k) = get_i64(col, pr) {
                let mut cur = head.get(&k).copied().unwrap_or(NONE_IDX);
                while cur != NONE_IDX {
                    let bc = build_coords[cur as usize];
                    let pc = (pbi as u32, pr as u32);
                    if build_left {
                        left_coords.push(bc);
                        right_coords.push(pc);
                    } else {
                        left_coords.push(pc);
                        right_coords.push(bc);
                    }
                    emitted_rows += 1;
                    if left_coords.len() >= batch_size {
                        opts.check_memory(emitted_rows.saturating_mul(est_row_bytes))?;
                        out_batches.push(materialize_joined_batch(
                            &left_compact,
                            &right_compact,
                            &left_coords,
                            &right_coords,
                            out_schema,
                        ));
                        left_coords.clear();
                        right_coords.clear();
                    }
                    if let Some(lim) = early_limit
                        && emitted_rows >= lim
                    {
                        break 'probe;
                    }
                    cur = next_link[cur as usize];
                }
            }
        }
    }

    if !left_coords.is_empty() {
        opts.check_memory(emitted_rows.saturating_mul(est_row_bytes))?;
        out_batches.push(materialize_joined_batch(
            &left_compact,
            &right_compact,
            &left_coords,
            &right_coords,
            out_schema,
        ));
    }

    Ok(Some(out_batches))
}

/// Column-by-column gather from `(batch_idx, row_idx)` coordinate arrays — cache-friendly & zero ScalarValue boxing!
fn materialize_joined_batch(
    left_batches: &[DataBatch],
    right_batches: &[DataBatch],
    left_coords: &[(u32, u32)],
    right_coords: &[(u32, u32)],
    out_schema: &[OutputColumn],
) -> DataBatch {
    let left_ncols = left_batches[0].columns.len();
    let n = left_coords.len();
    let mut columns = Vec::with_capacity(out_schema.len());

    for col_idx in 0..left_ncols {
        columns.push(gather_column_multi(left_batches, col_idx, left_coords));
    }
    let right_ncols = right_batches[0].columns.len();
    for col_idx in 0..right_ncols {
        columns.push(gather_column_multi(right_batches, col_idx, right_coords));
    }

    DataBatch {
        columns,
        num_rows: n,
        selection: None,
    }
}

fn gather_column_multi(
    batches: &[DataBatch],
    col_idx: usize,
    coords: &[(u32, u32)],
) -> ColumnVector {
    let n = coords.len();
    match &batches[0].columns[col_idx] {
        ColumnVector::Int32 { .. } => {
            let mut values = Vec::with_capacity(n);
            let mut valid = Vec::with_capacity(n);
            for &(bi, ri) in coords {
                if let ColumnVector::Int32 {
                    values: vs,
                    valid: vl,
                } = &batches[bi as usize].columns[col_idx]
                {
                    values.push(vs[ri as usize]);
                    valid.push(vl[ri as usize]);
                }
            }
            ColumnVector::Int32 { values, valid }
        }
        ColumnVector::Int64 { .. } => {
            let mut values = Vec::with_capacity(n);
            let mut valid = Vec::with_capacity(n);
            for &(bi, ri) in coords {
                if let ColumnVector::Int64 {
                    values: vs,
                    valid: vl,
                } = &batches[bi as usize].columns[col_idx]
                {
                    values.push(vs[ri as usize]);
                    valid.push(vl[ri as usize]);
                }
            }
            ColumnVector::Int64 { values, valid }
        }
        ColumnVector::Float64 { .. } => {
            let mut values = Vec::with_capacity(n);
            let mut valid = Vec::with_capacity(n);
            for &(bi, ri) in coords {
                if let ColumnVector::Float64 {
                    values: vs,
                    valid: vl,
                } = &batches[bi as usize].columns[col_idx]
                {
                    values.push(vs[ri as usize]);
                    valid.push(vl[ri as usize]);
                }
            }
            ColumnVector::Float64 { values, valid }
        }
        ColumnVector::Text { .. } => {
            let mut values = Vec::with_capacity(n);
            let mut valid = Vec::with_capacity(n);
            for &(bi, ri) in coords {
                if let ColumnVector::Text {
                    values: vs,
                    valid: vl,
                } = &batches[bi as usize].columns[col_idx]
                {
                    values.push(vs[ri as usize].clone());
                    valid.push(vl[ri as usize]);
                }
            }
            ColumnVector::Text { values, valid }
        }
        other => {
            let mut col = ColumnVector::with_capacity(&other.data_type(), n);
            for &(bi, ri) in coords {
                col.push_scalar(batches[bi as usize].columns[col_idx].get_scalar(ri as usize));
            }
            col
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn execute_nested_loop_join(
    left_batches: &[DataBatch],
    right_batches: &[DataBatch],
    left_schema: &[OutputColumn],
    right_schema: &[OutputColumn],
    join_type: JoinType,
    condition: Option<&TypedExpr>,
    early_limit: Option<usize>,
    out_schema: &[OutputColumn],
    source: &dyn TableDataSource,
    opts: &ExecOptions,
) -> DqlResult<Vec<DataBatch>> {
    let batch_size = opts.batch_size;
    if early_limit == Some(0) {
        return Ok(Vec::new());
    }
    let left_rows = flatten_batches(left_batches);
    let right_rows = flatten_batches(right_batches);
    let left_width = left_schema.len();
    let right_width = right_schema.len();
    let total_width = (left_width + right_width).max(1);
    let est_row_bytes = total_width * 40 + 24;
    let null_left = vec![ScalarValue::Null; left_width];
    let null_right = vec![ScalarValue::Null; right_width];

    let mut right_matched = vec![false; right_rows.len()];
    let mut out_rows = Vec::new();
    let mut scratch = vec![ScalarValue::Null; left_width + right_width];
    let mut ops_tick: usize = 0;

    'outer: for lrow in &left_rows {
        let mut l_matched = false;
        scratch[..left_width].clone_from_slice(lrow);
        for (ri, rrow) in right_rows.iter().enumerate() {
            ops_tick = ops_tick.wrapping_add(1);
            if (ops_tick & 4095) == 0 {
                opts.check_cancel()?;
            }
            scratch[left_width..].clone_from_slice(rrow);
            if check_residual(&scratch, condition, out_schema, source, batch_size)? {
                l_matched = true;
                right_matched[ri] = true;
                out_rows.push(scratch.clone());
                if let Some(lim) = early_limit
                    && out_rows.len() >= lim
                {
                    break 'outer;
                }
                if (out_rows.len() & 1023) == 0 {
                    opts.check_memory(out_rows.len().saturating_mul(est_row_bytes))?;
                }
            }
        }
        if !l_matched && matches!(join_type, JoinType::Left | JoinType::Full) {
            let mut combined = Vec::with_capacity(left_width + right_width);
            combined.extend_from_slice(lrow);
            combined.extend_from_slice(&null_right);
            out_rows.push(combined);
            if let Some(lim) = early_limit
                && out_rows.len() >= lim
            {
                break 'outer;
            }
            if (out_rows.len() & 1023) == 0 {
                opts.check_memory(out_rows.len().saturating_mul(est_row_bytes))?;
            }
        }
    }

    if matches!(join_type, JoinType::Right | JoinType::Full)
        && early_limit.is_none_or(|lim| out_rows.len() < lim)
    {
        for (ri, matched) in right_matched.into_iter().enumerate() {
            if !matched {
                let mut combined = Vec::with_capacity(left_width + right_width);
                combined.extend_from_slice(&null_left);
                combined.extend_from_slice(&right_rows[ri]);
                out_rows.push(combined);
                if let Some(lim) = early_limit
                    && out_rows.len() >= lim
                {
                    break;
                }
                if (out_rows.len() & 1023) == 0 {
                    opts.check_memory(out_rows.len().saturating_mul(est_row_bytes))?;
                }
            }
        }
    }

    Ok(chunk_rows(out_schema, out_rows, batch_size))
}

/// Fused streaming `HashAggregate` directly over `NestedLoopJoin`: evaluates the join predicate
/// and feeds matching rows straight into aggregate accumulators using a single reusable scratch row
/// buffer — O(1) intermediate join memory even for 10M+ non-equi join pairs (K3)!
#[allow(clippy::too_many_arguments)]
fn execute_aggregate_over_nlj(
    left_batches: &[DataBatch],
    right_batches: &[DataBatch],
    left_schema: &[OutputColumn],
    right_schema: &[OutputColumn],
    join_type: JoinType,
    condition: Option<&TypedExpr>,
    join_schema: &[OutputColumn],
    group_keys: &[TypedExpr],
    aggregates: &[AggregateCall],
    having: Option<&TypedExpr>,
    out_schema: &[OutputColumn],
    source: &dyn TableDataSource,
    opts: &ExecOptions,
) -> DqlResult<Vec<DataBatch>> {
    let batch_size = opts.batch_size;
    let left_rows = flatten_batches(left_batches);
    let right_rows = flatten_batches(right_batches);
    let left_width = left_schema.len();
    let right_width = right_schema.len();
    let null_left = vec![ScalarValue::Null; left_width];
    let null_right = vec![ScalarValue::Null; right_width];

    let mut right_matched = if matches!(join_type, JoinType::Right | JoinType::Full) {
        vec![false; right_rows.len()]
    } else {
        Vec::new()
    };

    let mut scratch = vec![ScalarValue::Null; left_width + right_width];
    let mut arg_buf: Vec<ScalarValue> = Vec::with_capacity(2);
    let mut ops_tick: usize = 0;

    if group_keys.is_empty() {
        let mut states: Vec<AggState> = aggregates.iter().map(AggState::from_call).collect();
        let all_count_star = aggregates
            .iter()
            .all(|c| c.func == AggregateFunction::CountStar && !c.distinct);

        let mut feed_row = |row: &[ScalarValue], states: &mut [AggState]| -> DqlResult<()> {
            if all_count_star {
                for st in states.iter_mut() {
                    if let AggState::CountStar(c) = st {
                        *c += 1;
                    }
                }
                return Ok(());
            }
            for (agg_idx, call) in aggregates.iter().enumerate() {
                arg_buf.clear();
                for arg in &call.args {
                    arg_buf.push(eval_scalar_row(
                        &arg.expr,
                        row,
                        join_schema,
                        source,
                        batch_size,
                    )?);
                }
                states[agg_idx].update(&arg_buf)?;
            }
            Ok(())
        };

        for lrow in &left_rows {
            let mut l_matched = false;
            scratch[..left_width].clone_from_slice(lrow);
            for (ri, rrow) in right_rows.iter().enumerate() {
                ops_tick = ops_tick.wrapping_add(1);
                if (ops_tick & 4095) == 0 {
                    opts.check_cancel()?;
                }
                scratch[left_width..].clone_from_slice(rrow);
                if check_residual(&scratch, condition, join_schema, source, batch_size)? {
                    l_matched = true;
                    if !right_matched.is_empty() {
                        right_matched[ri] = true;
                    }
                    feed_row(&scratch, &mut states)?;
                }
            }
            if !l_matched && matches!(join_type, JoinType::Left | JoinType::Full) {
                scratch[left_width..].clone_from_slice(&null_right);
                feed_row(&scratch, &mut states)?;
            }
        }
        if matches!(join_type, JoinType::Right | JoinType::Full) {
            scratch[..left_width].clone_from_slice(&null_left);
            for (ri, matched) in right_matched.into_iter().enumerate() {
                if !matched {
                    scratch[left_width..].clone_from_slice(&right_rows[ri]);
                    feed_row(&scratch, &mut states)?;
                }
            }
        }

        let row: Row = states.into_iter().map(AggState::finalize).collect();
        let batch = DataBatch::from_rows(out_schema, &[row]);
        if let Some(h) = having
            && !eval_bool(&batch, &h.expr, 0, source, batch_size)?
        {
            return Ok(Vec::new());
        }
        return Ok(vec![batch]);
    }

    // Grouped streaming aggregate over NLJ
    let mut groups: FxHashMap<CompositeKey, (Vec<ScalarValue>, Vec<AggState>)> =
        FxHashMap::default();
    let mut group_order: Vec<CompositeKey> = Vec::new();
    let est_group_bytes = (group_keys.len() + aggregates.len()).max(1) * 48 + 64;

    let mut feed_grouped = |row: &[ScalarValue]| -> DqlResult<()> {
        let mut gvals = Vec::with_capacity(group_keys.len());
        let mut gkeys = Vec::with_capacity(group_keys.len());
        for gk in group_keys {
            let v = eval_scalar_row(&gk.expr, row, join_schema, source, batch_size)?;
            gkeys.push(v.to_key());
            gvals.push(v);
        }
        let ck = CompositeKey(gkeys);
        let states = if let Some((_, st)) = groups.get_mut(&ck) {
            st
        } else {
            if (group_order.len() & 1023) == 0 {
                opts.check_memory(group_order.len().saturating_mul(est_group_bytes))?;
            }
            group_order.push(ck.clone());
            let init: Vec<AggState> = aggregates.iter().map(AggState::from_call).collect();
            &mut groups.entry(ck).or_insert((gvals, init)).1
        };
        for (agg_idx, call) in aggregates.iter().enumerate() {
            arg_buf.clear();
            for arg in &call.args {
                arg_buf.push(eval_scalar_row(
                    &arg.expr,
                    row,
                    join_schema,
                    source,
                    batch_size,
                )?);
            }
            states[agg_idx].update(&arg_buf)?;
        }
        Ok(())
    };

    for lrow in &left_rows {
        let mut l_matched = false;
        scratch[..left_width].clone_from_slice(lrow);
        for (ri, rrow) in right_rows.iter().enumerate() {
            ops_tick = ops_tick.wrapping_add(1);
            if (ops_tick & 4095) == 0 {
                opts.check_cancel()?;
            }
            scratch[left_width..].clone_from_slice(rrow);
            if check_residual(&scratch, condition, join_schema, source, batch_size)? {
                l_matched = true;
                if !right_matched.is_empty() {
                    right_matched[ri] = true;
                }
                feed_grouped(&scratch)?;
            }
        }
        if !l_matched && matches!(join_type, JoinType::Left | JoinType::Full) {
            scratch[left_width..].clone_from_slice(&null_right);
            feed_grouped(&scratch)?;
        }
    }
    if matches!(join_type, JoinType::Right | JoinType::Full) {
        scratch[..left_width].clone_from_slice(&null_left);
        for (ri, matched) in right_matched.into_iter().enumerate() {
            if !matched {
                scratch[left_width..].clone_from_slice(&right_rows[ri]);
                feed_grouped(&scratch)?;
            }
        }
    }

    let mut out_rows = Vec::with_capacity(group_order.len());
    for ck in group_order {
        if let Some((gvals, states)) = groups.remove(&ck) {
            let mut row = Vec::with_capacity(gvals.len() + states.len());
            row.extend(gvals);
            for st in states {
                row.push(st.finalize());
            }
            if let Some(h) = having {
                let b = DataBatch::from_rows(out_schema, std::slice::from_ref(&row));
                if !eval_bool(&b, &h.expr, 0, source, batch_size)? {
                    continue;
                }
            }
            out_rows.push(row);
        }
    }
    Ok(chunk_rows(out_schema, out_rows, batch_size))
}

fn eval_join_key(
    keys: &[TypedExpr],
    batch: &DataBatch,
    row: usize,
    source: &dyn TableDataSource,
    batch_size: usize,
) -> DqlResult<CompositeKey> {
    let mut vals = Vec::with_capacity(keys.len());
    for k in keys {
        vals.push(eval_scalar_expr(&k.expr, batch, row, source, batch_size)?.to_key());
    }
    Ok(CompositeKey(vals))
}

/// Zero-allocation expression evaluator directly over a single `&[ScalarValue]` row
/// (eliminates per-pair `DataBatch` allocations in nested-loop join predicates and streaming aggs!).
fn eval_scalar_row(
    expr: &BoundExpr,
    row: &[ScalarValue],
    schema: &[OutputColumn],
    source: &dyn TableDataSource,
    batch_size: usize,
) -> DqlResult<ScalarValue> {
    match expr {
        BoundExpr::Column(idx) => Ok(row[*idx].clone()),
        BoundExpr::Literal(v) => Ok(v.clone()),
        BoundExpr::Unary { op, expr } => {
            let v = eval_scalar_row(expr, row, schema, source, batch_size)?;
            match op {
                UnaryOperator::Plus => Ok(v),
                UnaryOperator::Minus => negate(v),
                UnaryOperator::Not => match v {
                    ScalarValue::Bool(b) => Ok(ScalarValue::Bool(!b)),
                    ScalarValue::Null => Ok(ScalarValue::Null),
                    _ => Err(dql_err!(
                        ErrorCode::TypeError,
                        "executor::not",
                        "NOT requires boolean operand"
                    )),
                },
            }
        }
        BoundExpr::Binary { left, op, right } => match op {
            BinaryOperator::And => {
                let l = eval_scalar_row(left, row, schema, source, batch_size)?;
                if matches!(l, ScalarValue::Bool(false)) {
                    return Ok(ScalarValue::Bool(false));
                }
                let r = eval_scalar_row(right, row, schema, source, batch_size)?;
                match (l, r) {
                    (ScalarValue::Bool(a), ScalarValue::Bool(b)) => Ok(ScalarValue::Bool(a && b)),
                    (ScalarValue::Bool(false), _) | (_, ScalarValue::Bool(false)) => {
                        Ok(ScalarValue::Bool(false))
                    }
                    _ => Ok(ScalarValue::Null),
                }
            }
            BinaryOperator::Or => {
                let l = eval_scalar_row(left, row, schema, source, batch_size)?;
                if matches!(l, ScalarValue::Bool(true)) {
                    return Ok(ScalarValue::Bool(true));
                }
                let r = eval_scalar_row(right, row, schema, source, batch_size)?;
                match (l, r) {
                    (ScalarValue::Bool(a), ScalarValue::Bool(b)) => Ok(ScalarValue::Bool(a || b)),
                    (ScalarValue::Bool(true), _) | (_, ScalarValue::Bool(true)) => {
                        Ok(ScalarValue::Bool(true))
                    }
                    _ => Ok(ScalarValue::Null),
                }
            }
            _ => {
                let l = eval_scalar_row(left, row, schema, source, batch_size)?;
                let r = eval_scalar_row(right, row, schema, source, batch_size)?;
                eval_binary(*op, l, r)
            }
        },
        BoundExpr::Cast {
            expr,
            data_type,
            max_len,
        } => {
            let v = eval_scalar_row(expr, row, schema, source, batch_size)?;
            cast_with_max_len(v, data_type, *max_len)
        }
        _ => {
            let batch = DataBatch::from_rows(schema, &[row.to_vec()]);
            eval_scalar_expr(expr, &batch, 0, source, batch_size)
        }
    }
}

fn check_residual(
    combined_row: &[ScalarValue],
    residual: Option<&TypedExpr>,
    schema: &[OutputColumn],
    source: &dyn TableDataSource,
    batch_size: usize,
) -> DqlResult<bool> {
    let Some(cond) = residual else {
        return Ok(true);
    };
    match eval_scalar_row(&cond.expr, combined_row, schema, source, batch_size)? {
        ScalarValue::Bool(v) => Ok(v),
        ScalarValue::Null => Ok(false),
        other => Err(dql_err!(
            ErrorCode::TypeError,
            "executor::check_residual",
            "expected boolean join condition, got {:?}",
            other.data_type()
        )),
    }
}

// =============================================================================
// SINGLE-PASS STREAMING FXHASH AGGREGATE (O(num_groups) memory + Vectorized Global Fast Path)
// =============================================================================

#[derive(Debug, Clone)]
enum AggState {
    CountStar(i64),
    Count {
        count: i64,
        distinct: Option<FxHashSet<SqlKey>>,
    },
    SumInt {
        sum: i64,
        has_val: bool,
        distinct: Option<FxHashSet<SqlKey>>,
    },
    SumFloat {
        sum: f64,
        has_val: bool,
        distinct: Option<FxHashSet<SqlKey>>,
    },
    SumDecimal {
        mantissa: i128,
        scale: u8,
        has_val: bool,
        distinct: Option<FxHashSet<SqlKey>>,
    },
    Avg {
        sum: f64,
        count: u64,
        distinct: Option<FxHashSet<SqlKey>>,
    },
    AvgDecimal {
        mantissa: i128,
        scale: u8,
        count: u64,
        distinct: Option<FxHashSet<SqlKey>>,
    },
    Min(Option<ScalarValue>),
    Max(Option<ScalarValue>),
    StringAgg {
        parts: Vec<String>,
        delim: String,
    },
}

impl AggState {
    fn from_call(call: &AggregateCall) -> Self {
        let distinct_set = if call.distinct {
            Some(FxHashSet::default())
        } else {
            None
        };
        match call.func {
            AggregateFunction::CountStar => Self::CountStar(0),
            AggregateFunction::Count => Self::Count {
                count: 0,
                distinct: distinct_set,
            },
            AggregateFunction::Sum => {
                if call.output_type.is_decimal() {
                    Self::SumDecimal {
                        mantissa: 0,
                        scale: 0,
                        has_val: false,
                        distinct: distinct_set,
                    }
                } else if call.output_type.is_float() {
                    Self::SumFloat {
                        sum: 0.0,
                        has_val: false,
                        distinct: distinct_set,
                    }
                } else {
                    Self::SumInt {
                        sum: 0,
                        has_val: false,
                        distinct: distinct_set,
                    }
                }
            }
            AggregateFunction::Avg => {
                if call.output_type.is_decimal() {
                    Self::AvgDecimal {
                        mantissa: 0,
                        scale: 0,
                        count: 0,
                        distinct: distinct_set,
                    }
                } else {
                    Self::Avg {
                        sum: 0.0,
                        count: 0,
                        distinct: distinct_set,
                    }
                }
            }
            AggregateFunction::Min => Self::Min(None),
            AggregateFunction::Max => Self::Max(None),
            AggregateFunction::StringAgg => Self::StringAgg {
                parts: Vec::new(),
                delim: ",".to_string(),
            },
        }
    }

    fn update(&mut self, args: &[ScalarValue]) -> DqlResult<()> {
        match self {
            Self::CountStar(c) => {
                *c += 1;
            }
            Self::Count { count, distinct } => {
                let val = args.first().unwrap_or(&ScalarValue::Null);
                if !val.is_null() {
                    if let Some(set) = distinct
                        && !set.insert(val.to_key())
                    {
                        return Ok(());
                    }
                    *count += 1;
                }
            }
            Self::SumInt {
                sum,
                has_val,
                distinct,
            } => {
                let val = args.first().unwrap_or(&ScalarValue::Null);
                if !val.is_null() {
                    if let Some(set) = distinct
                        && !set.insert(val.to_key())
                    {
                        return Ok(());
                    }
                    let n = val.as_i64().ok_or_else(|| {
                        dql_err!(
                            ErrorCode::TypeError,
                            "agg::sum",
                            "SUM requires numeric input"
                        )
                    })?;
                    *sum = sum.checked_add(n).ok_or_else(|| {
                        dql_err!(
                            ErrorCode::NumericOverflow,
                            "agg::sum",
                            "SUM integer overflow"
                        )
                    })?;
                    *has_val = true;
                }
            }
            Self::SumFloat {
                sum,
                has_val,
                distinct,
            } => {
                let val = args.first().unwrap_or(&ScalarValue::Null);
                if !val.is_null() {
                    if let Some(set) = distinct
                        && !set.insert(val.to_key())
                    {
                        return Ok(());
                    }
                    let n = val.as_f64().ok_or_else(|| {
                        dql_err!(
                            ErrorCode::TypeError,
                            "agg::sum",
                            "SUM requires numeric input"
                        )
                    })?;
                    *sum += n;
                    *has_val = true;
                }
            }
            Self::SumDecimal {
                mantissa,
                scale,
                has_val,
                distinct,
            } => {
                let val = args.first().unwrap_or(&ScalarValue::Null);
                if !val.is_null() {
                    if let Some(set) = distinct
                        && !set.insert(val.to_key())
                    {
                        return Ok(());
                    }
                    let (m, s) = val.as_decimal().ok_or_else(|| {
                        dql_err!(
                            ErrorCode::TypeError,
                            "agg::sum",
                            "SUM requires numeric input"
                        )
                    })?;
                    if !*has_val {
                        *mantissa = m;
                        *scale = s;
                        *has_val = true;
                    } else {
                        let (nm, ns) = crate::types::decimal_add(*mantissa, *scale, m, s)?;
                        *mantissa = nm;
                        *scale = ns;
                    }
                }
            }
            Self::Avg {
                sum,
                count,
                distinct,
            } => {
                let val = args.first().unwrap_or(&ScalarValue::Null);
                if !val.is_null() {
                    if let Some(set) = distinct
                        && !set.insert(val.to_key())
                    {
                        return Ok(());
                    }
                    let n = val.as_f64().ok_or_else(|| {
                        dql_err!(
                            ErrorCode::TypeError,
                            "agg::avg",
                            "AVG requires numeric input"
                        )
                    })?;
                    *sum += n;
                    *count += 1;
                }
            }
            Self::AvgDecimal {
                mantissa,
                scale,
                count,
                distinct,
            } => {
                let val = args.first().unwrap_or(&ScalarValue::Null);
                if !val.is_null() {
                    if let Some(set) = distinct
                        && !set.insert(val.to_key())
                    {
                        return Ok(());
                    }
                    let (m, s) = val.as_decimal().ok_or_else(|| {
                        dql_err!(
                            ErrorCode::TypeError,
                            "agg::avg",
                            "AVG requires numeric input"
                        )
                    })?;
                    if *count == 0 {
                        *mantissa = m;
                        *scale = s;
                    } else {
                        let (nm, ns) = crate::types::decimal_add(*mantissa, *scale, m, s)?;
                        *mantissa = nm;
                        *scale = ns;
                    }
                    *count += 1;
                }
            }
            Self::Min(best) => {
                let val = args.first().unwrap_or(&ScalarValue::Null);
                if !val.is_null() {
                    let replace = match best {
                        None => true,
                        Some(cur) => val.compare(cur)? == Ordering::Less,
                    };
                    if replace {
                        *best = Some(val.clone());
                    }
                }
            }
            Self::Max(best) => {
                let val = args.first().unwrap_or(&ScalarValue::Null);
                if !val.is_null() {
                    let replace = match best {
                        None => true,
                        Some(cur) => val.compare(cur)? == Ordering::Greater,
                    };
                    if replace {
                        *best = Some(val.clone());
                    }
                }
            }
            Self::StringAgg { parts, delim } => {
                let val = args.first().unwrap_or(&ScalarValue::Null);
                if let Some(d) = args.get(1)
                    && !d.is_null()
                {
                    *delim = d.to_string();
                }
                if !val.is_null() {
                    parts.push(val.to_string());
                }
            }
        }
        Ok(())
    }

    fn finalize(self) -> ScalarValue {
        match self {
            Self::CountStar(c) => ScalarValue::Int64(c),
            Self::Count { count, .. } => ScalarValue::Int64(count),
            Self::SumInt { sum, has_val, .. } => {
                if has_val {
                    ScalarValue::Int64(sum)
                } else {
                    ScalarValue::Null
                }
            }
            Self::SumFloat { sum, has_val, .. } => {
                if has_val {
                    ScalarValue::Float64(sum)
                } else {
                    ScalarValue::Null
                }
            }
            Self::SumDecimal {
                mantissa,
                scale,
                has_val,
                ..
            } => {
                if has_val {
                    ScalarValue::Decimal(mantissa, scale)
                } else {
                    ScalarValue::Null
                }
            }
            Self::Avg { sum, count, .. } => {
                if count > 0 {
                    ScalarValue::Float64(sum / count as f64)
                } else {
                    ScalarValue::Null
                }
            }
            Self::AvgDecimal {
                mantissa,
                scale,
                count,
                ..
            } => {
                if count > 0 {
                    crate::types::decimal_div(mantissa, scale, count as i128, 0)
                        .map(|(m, s)| ScalarValue::Decimal(m, s))
                        .unwrap_or(ScalarValue::Null)
                } else {
                    ScalarValue::Null
                }
            }
            Self::Min(v) | Self::Max(v) => v.unwrap_or(ScalarValue::Null),
            Self::StringAgg { parts, delim } => {
                if parts.is_empty() {
                    ScalarValue::Null
                } else {
                    ScalarValue::Text(parts.join(&delim))
                }
            }
        }
    }
}

fn execute_hash_aggregate(
    batches: &[DataBatch],
    group_keys: &[TypedExpr],
    aggregates: &[AggregateCall],
    having: Option<&TypedExpr>,
    schema: &[OutputColumn],
    source: &dyn TableDataSource,
    batch_size: usize,
) -> DqlResult<Vec<DataBatch>> {
    // Fast vectorized ungrouped global aggregate path (e.g. `SELECT COUNT(*), SUM(total), AVG(total) FROM orders`)
    if group_keys.is_empty() {
        let mut states: Vec<AggState> = aggregates.iter().map(AggState::from_call).collect();
        for batch in batches {
            if batch.is_empty() {
                continue;
            }
            for (agg_idx, call) in aggregates.iter().enumerate() {
                if !try_vectorized_global_agg(batch, call, &mut states[agg_idx]) {
                    // Fallback per-row for complex expressions or DISTINCT
                    match &batch.selection {
                        None => {
                            for r in 0..batch.num_rows {
                                let mut vals = Vec::with_capacity(call.args.len());
                                for arg in &call.args {
                                    vals.push(eval_scalar_expr(
                                        &arg.expr, batch, r, source, batch_size,
                                    )?);
                                }
                                states[agg_idx].update(&vals)?;
                            }
                        }
                        Some(sel) => {
                            for &idx in sel {
                                let r = idx as usize;
                                let mut vals = Vec::with_capacity(call.args.len());
                                for arg in &call.args {
                                    vals.push(eval_scalar_expr(
                                        &arg.expr, batch, r, source, batch_size,
                                    )?);
                                }
                                states[agg_idx].update(&vals)?;
                            }
                        }
                    }
                }
            }
        }
        let row: Row = states.into_iter().map(AggState::finalize).collect();
        let batch = DataBatch::from_rows(schema, &[row]);
        if let Some(h) = having
            && !eval_bool(&batch, &h.expr, 0, source, batch_size)?
        {
            return Ok(Vec::new());
        }
        return Ok(vec![batch]);
    }

    // Ultra-fast vectorized path for single integer group key (e.g. `GROUP BY region`) with simple column aggs!
    if group_keys.len() == 1
        && let BoundExpr::Column(gcol) = group_keys[0].expr
        && let Some(res) = try_fast_int_group_by(
            batches, gcol, aggregates, having, schema, source, batch_size,
        )?
    {
        return Ok(res);
    }

    // Grouped HashAggregate using FxHashMap (`CompositeKey -> (group_values, Vec<AggState>)`)
    let mut groups: FxHashMap<CompositeKey, (Vec<ScalarValue>, Vec<AggState>)> =
        FxHashMap::default();
    let mut group_order: Vec<CompositeKey> = Vec::new();
    let mut scratch_vals: Vec<ScalarValue> = Vec::with_capacity(2);

    for batch in batches {
        if batch.is_empty() {
            continue;
        }
        let mut process_row = |r: usize| -> DqlResult<()> {
            let mut gvals = Vec::with_capacity(group_keys.len());
            let mut gkeys = Vec::with_capacity(group_keys.len());
            for gk in group_keys {
                let v = eval_scalar_expr(&gk.expr, batch, r, source, batch_size)?;
                gkeys.push(v.to_key());
                gvals.push(v);
            }
            let ck = CompositeKey(gkeys);
            let states = if let Some((_, st)) = groups.get_mut(&ck) {
                st
            } else {
                group_order.push(ck.clone());
                let init: Vec<AggState> = aggregates.iter().map(AggState::from_call).collect();
                &mut groups.entry(ck).or_insert((gvals, init)).1
            };
            for (agg_idx, call) in aggregates.iter().enumerate() {
                scratch_vals.clear();
                for arg in &call.args {
                    scratch_vals.push(eval_scalar_expr(&arg.expr, batch, r, source, batch_size)?);
                }
                states[agg_idx].update(&scratch_vals)?;
            }
            Ok(())
        };

        match &batch.selection {
            None => {
                for r in 0..batch.num_rows {
                    process_row(r)?;
                }
            }
            Some(sel) => {
                for &idx in sel {
                    process_row(idx as usize)?;
                }
            }
        }
    }

    let mut out_rows = Vec::with_capacity(group_order.len());
    for ck in group_order {
        if let Some((gvals, states)) = groups.remove(&ck) {
            let mut row = Vec::with_capacity(gvals.len() + states.len());
            row.extend(gvals);
            for st in states {
                row.push(st.finalize());
            }
            if let Some(h) = having {
                let b = DataBatch::from_rows(schema, std::slice::from_ref(&row));
                if !eval_bool(&b, &h.expr, 0, source, batch_size)? {
                    continue;
                }
            }
            out_rows.push(row);
        }
    }

    Ok(chunk_rows(schema, out_rows, batch_size))
}

#[derive(Clone, Copy)]
enum FastAggSpec {
    CountStar,
    SumInt32(usize),
    SumInt64(usize),
    SumFloat64(usize),
    AvgFloat64(usize),
    AvgInt32(usize),
}

fn try_fast_int_group_by(
    batches: &[DataBatch],
    gcol: usize,
    aggregates: &[AggregateCall],
    having: Option<&TypedExpr>,
    schema: &[OutputColumn],
    source: &dyn TableDataSource,
    batch_size: usize,
) -> DqlResult<Option<Vec<DataBatch>>> {
    let Some(first) = batches.iter().find(|b| !b.is_empty()) else {
        return Ok(Some(Vec::new()));
    };
    let is_i32 = matches!(first.columns.get(gcol), Some(ColumnVector::Int32 { .. }));
    let is_i64 = matches!(first.columns.get(gcol), Some(ColumnVector::Int64 { .. }));
    if !is_i32 && !is_i64 {
        return Ok(None);
    }

    // Verify every aggregate can run in the zero-boxing columnar fast path.
    let mut specs = Vec::with_capacity(aggregates.len());
    for call in aggregates {
        if call.distinct {
            return Ok(None);
        }
        match call.func {
            AggregateFunction::CountStar => specs.push(FastAggSpec::CountStar),
            AggregateFunction::Sum => {
                let Some(BoundExpr::Column(cidx)) = call.args.first().map(|a| &a.expr) else {
                    return Ok(None);
                };
                match first.columns.get(*cidx) {
                    Some(ColumnVector::Int32 { .. }) => specs.push(FastAggSpec::SumInt32(*cidx)),
                    Some(ColumnVector::Int64 { .. }) => specs.push(FastAggSpec::SumInt64(*cidx)),
                    Some(ColumnVector::Float64 { .. }) => {
                        specs.push(FastAggSpec::SumFloat64(*cidx))
                    }
                    _ => return Ok(None),
                }
            }
            AggregateFunction::Avg => {
                let Some(BoundExpr::Column(cidx)) = call.args.first().map(|a| &a.expr) else {
                    return Ok(None);
                };
                match first.columns.get(*cidx) {
                    Some(ColumnVector::Float64 { .. }) => {
                        specs.push(FastAggSpec::AvgFloat64(*cidx))
                    }
                    Some(ColumnVector::Int32 { .. }) => specs.push(FastAggSpec::AvgInt32(*cidx)),
                    _ => return Ok(None),
                }
            }
            _ => return Ok(None),
        }
    }

    // Flat group table: `FxHashMap<i64, usize>` -> group_slot -> compact Vec<AggState>
    let mut key_to_slot: FxHashMap<i64, usize> = FxHashMap::default();
    let mut group_keys_out: Vec<Option<i64>> = Vec::new();
    let mut null_slot: Option<usize> = None;
    let mut all_states: Vec<Vec<AggState>> = Vec::new();

    for batch in batches {
        if batch.is_empty() {
            continue;
        }
        let mut update_row = |r: usize| {
            let key_opt: Option<i64> = match &batch.columns[gcol] {
                ColumnVector::Int32 { values, valid } => {
                    if valid[r] {
                        Some(values[r] as i64)
                    } else {
                        None
                    }
                }
                ColumnVector::Int64 { values, valid } => {
                    if valid[r] {
                        Some(values[r])
                    } else {
                        None
                    }
                }
                _ => None,
            };
            let slot = match key_opt {
                Some(k) => {
                    if let Some(&s) = key_to_slot.get(&k) {
                        s
                    } else {
                        let s = all_states.len();
                        key_to_slot.insert(k, s);
                        group_keys_out.push(Some(k));
                        all_states.push(aggregates.iter().map(AggState::from_call).collect());
                        s
                    }
                }
                None => {
                    if let Some(s) = null_slot {
                        s
                    } else {
                        let s = all_states.len();
                        null_slot = Some(s);
                        group_keys_out.push(None);
                        all_states.push(aggregates.iter().map(AggState::from_call).collect());
                        s
                    }
                }
            };
            let states = &mut all_states[slot];
            for (ai, &spec) in specs.iter().enumerate() {
                match (spec, &mut states[ai]) {
                    (FastAggSpec::CountStar, AggState::CountStar(c)) => *c += 1,
                    (FastAggSpec::SumInt32(ci), AggState::SumInt { sum, has_val, .. }) => {
                        if let ColumnVector::Int32 { values, valid } = &batch.columns[ci]
                            && valid[r]
                        {
                            *sum += values[r] as i64;
                            *has_val = true;
                        }
                    }
                    (FastAggSpec::SumInt64(ci), AggState::SumInt { sum, has_val, .. }) => {
                        if let ColumnVector::Int64 { values, valid } = &batch.columns[ci]
                            && valid[r]
                        {
                            *sum = sum.wrapping_add(values[r]);
                            *has_val = true;
                        }
                    }
                    (FastAggSpec::SumFloat64(ci), AggState::SumFloat { sum, has_val, .. }) => {
                        if let ColumnVector::Float64 { values, valid } = &batch.columns[ci]
                            && valid[r]
                        {
                            *sum += values[r];
                            *has_val = true;
                        }
                    }
                    (FastAggSpec::AvgFloat64(ci), AggState::Avg { sum, count, .. }) => {
                        if let ColumnVector::Float64 { values, valid } = &batch.columns[ci]
                            && valid[r]
                        {
                            *sum += values[r];
                            *count += 1;
                        }
                    }
                    (FastAggSpec::AvgInt32(ci), AggState::Avg { sum, count, .. }) => {
                        if let ColumnVector::Int32 { values, valid } = &batch.columns[ci]
                            && valid[r]
                        {
                            *sum += values[r] as f64;
                            *count += 1;
                        }
                    }
                    _ => {}
                }
            }
        };

        match &batch.selection {
            None => {
                for r in 0..batch.num_rows {
                    update_row(r);
                }
            }
            Some(sel) => {
                for &idx in sel {
                    update_row(idx as usize);
                }
            }
        }
    }

    let mut out_rows = Vec::with_capacity(all_states.len());
    for (k_opt, states) in group_keys_out.into_iter().zip(all_states) {
        let mut row = Vec::with_capacity(1 + states.len());
        row.push(match k_opt {
            None => ScalarValue::Null,
            Some(v) if is_i32 => ScalarValue::Int32(v as i32),
            Some(v) => ScalarValue::Int64(v),
        });
        for st in states {
            row.push(st.finalize());
        }
        if let Some(h) = having {
            let b = DataBatch::from_rows(schema, std::slice::from_ref(&row));
            if !eval_bool(&b, &h.expr, 0, source, batch_size)? {
                continue;
            }
        }
        out_rows.push(row);
    }

    Ok(Some(chunk_rows(schema, out_rows, batch_size)))
}

/// Tight columnar aggregation kernel over contiguous typed vectors (zero ScalarValue allocation!).
fn try_vectorized_global_agg(
    batch: &DataBatch,
    call: &AggregateCall,
    state: &mut AggState,
) -> bool {
    if call.distinct {
        return false;
    }
    match state {
        AggState::CountStar(c) => {
            *c += batch.active_len() as i64;
            true
        }
        AggState::SumInt { sum, has_val, .. } => {
            let Some(BoundExpr::Column(cidx)) = call.args.first().map(|a| &a.expr) else {
                return false;
            };
            match batch.columns.get(*cidx) {
                Some(ColumnVector::Int32 { values, valid }) => {
                    let mut local: i64 = 0;
                    let mut any = false;
                    match &batch.selection {
                        None => {
                            for i in 0..batch.num_rows {
                                if valid[i] {
                                    local += values[i] as i64;
                                    any = true;
                                }
                            }
                        }
                        Some(sel) => {
                            for &idx in sel {
                                let i = idx as usize;
                                if valid[i] {
                                    local += values[i] as i64;
                                    any = true;
                                }
                            }
                        }
                    }
                    *sum += local;
                    *has_val |= any;
                    true
                }
                Some(ColumnVector::Int64 { values, valid }) => {
                    let mut local: i64 = 0;
                    let mut any = false;
                    match &batch.selection {
                        None => {
                            for i in 0..batch.num_rows {
                                if valid[i] {
                                    let Some(next) = local.checked_add(values[i]) else {
                                        return false;
                                    };
                                    local = next;
                                    any = true;
                                }
                            }
                        }
                        Some(sel) => {
                            for &idx in sel {
                                let i = idx as usize;
                                if valid[i] {
                                    let Some(next) = local.checked_add(values[i]) else {
                                        return false;
                                    };
                                    local = next;
                                    any = true;
                                }
                            }
                        }
                    }
                    let Some(total) = sum.checked_add(local) else {
                        return false;
                    };
                    *sum = total;
                    *has_val |= any;
                    true
                }
                _ => false,
            }
        }
        AggState::SumFloat { sum, has_val, .. } => {
            let Some(BoundExpr::Column(cidx)) = call.args.first().map(|a| &a.expr) else {
                return false;
            };
            match batch.columns.get(*cidx) {
                Some(ColumnVector::Float64 { values, valid }) => {
                    let mut local = 0.0_f64;
                    let mut any = false;
                    match &batch.selection {
                        None => {
                            for i in 0..batch.num_rows {
                                if valid[i] {
                                    local += values[i];
                                    any = true;
                                }
                            }
                        }
                        Some(sel) => {
                            for &idx in sel {
                                let i = idx as usize;
                                if valid[i] {
                                    local += values[i];
                                    any = true;
                                }
                            }
                        }
                    }
                    *sum += local;
                    *has_val |= any;
                    true
                }
                _ => false,
            }
        }
        AggState::Avg { sum, count, .. } => {
            let Some(BoundExpr::Column(cidx)) = call.args.first().map(|a| &a.expr) else {
                return false;
            };
            match batch.columns.get(*cidx) {
                Some(ColumnVector::Float64 { values, valid }) => {
                    let mut local_sum = 0.0_f64;
                    let mut local_cnt = 0u64;
                    match &batch.selection {
                        None => {
                            for i in 0..batch.num_rows {
                                if valid[i] {
                                    local_sum += values[i];
                                    local_cnt += 1;
                                }
                            }
                        }
                        Some(sel) => {
                            for &idx in sel {
                                let i = idx as usize;
                                if valid[i] {
                                    local_sum += values[i];
                                    local_cnt += 1;
                                }
                            }
                        }
                    }
                    *sum += local_sum;
                    *count += local_cnt;
                    true
                }
                Some(ColumnVector::Int32 { values, valid }) => {
                    let mut local_sum = 0.0_f64;
                    let mut local_cnt = 0u64;
                    match &batch.selection {
                        None => {
                            for i in 0..batch.num_rows {
                                if valid[i] {
                                    local_sum += values[i] as f64;
                                    local_cnt += 1;
                                }
                            }
                        }
                        Some(sel) => {
                            for &idx in sel {
                                let i = idx as usize;
                                if valid[i] {
                                    local_sum += values[i] as f64;
                                    local_cnt += 1;
                                }
                            }
                        }
                    }
                    *sum += local_sum;
                    *count += local_cnt;
                    true
                }
                _ => false,
            }
        }
        AggState::Count { count, .. } => {
            let Some(BoundExpr::Column(cidx)) = call.args.first().map(|a| &a.expr) else {
                return false;
            };
            let Some(col) = batch.columns.get(*cidx) else {
                return false;
            };
            let valid: &[bool] = match col {
                ColumnVector::Int8 { valid, .. }
                | ColumnVector::Int16 { valid, .. }
                | ColumnVector::Int32 { valid, .. }
                | ColumnVector::Int64 { valid, .. }
                | ColumnVector::Float32 { valid, .. }
                | ColumnVector::Float64 { valid, .. }
                | ColumnVector::Decimal { valid, .. }
                | ColumnVector::Bool { valid, .. }
                | ColumnVector::Text { valid, .. }
                | ColumnVector::Bytes { valid, .. }
                | ColumnVector::Date { valid, .. }
                | ColumnVector::Timestamp { valid, .. }
                | ColumnVector::Uuid { valid, .. }
                | ColumnVector::Vector { valid, .. } => valid,
            };
            let mut local = 0i64;
            match &batch.selection {
                None => {
                    for &v in valid.iter().take(batch.num_rows) {
                        local += i64::from(v);
                    }
                }
                Some(sel) => {
                    for &idx in sel {
                        local += i64::from(valid[idx as usize]);
                    }
                }
            }
            *count += local;
            true
        }
        AggState::Min(best) => {
            let Some(BoundExpr::Column(cidx)) = call.args.first().map(|a| &a.expr) else {
                return false;
            };
            match batch.columns.get(*cidx) {
                Some(ColumnVector::Float64 { values, valid }) => {
                    let mut local: Option<f64> = match best {
                        Some(ScalarValue::Float64(v)) => Some(*v),
                        _ => None,
                    };
                    match &batch.selection {
                        None => {
                            for i in 0..batch.num_rows {
                                if valid[i] {
                                    let v = values[i];
                                    local = Some(match local {
                                        Some(cur) if cur <= v => cur,
                                        _ => v,
                                    });
                                }
                            }
                        }
                        Some(sel) => {
                            for &idx in sel {
                                let i = idx as usize;
                                if valid[i] {
                                    let v = values[i];
                                    local = Some(match local {
                                        Some(cur) if cur <= v => cur,
                                        _ => v,
                                    });
                                }
                            }
                        }
                    }
                    if let Some(v) = local {
                        *best = Some(ScalarValue::Float64(v));
                    }
                    true
                }
                Some(ColumnVector::Int64 { values, valid }) => {
                    let mut local: Option<i64> = match best {
                        Some(ScalarValue::Int64(v)) => Some(*v),
                        _ => None,
                    };
                    match &batch.selection {
                        None => {
                            for i in 0..batch.num_rows {
                                if valid[i] {
                                    let v = values[i];
                                    local = Some(local.map_or(v, |c| c.min(v)));
                                }
                            }
                        }
                        Some(sel) => {
                            for &idx in sel {
                                let i = idx as usize;
                                if valid[i] {
                                    let v = values[i];
                                    local = Some(local.map_or(v, |c| c.min(v)));
                                }
                            }
                        }
                    }
                    if let Some(v) = local {
                        *best = Some(ScalarValue::Int64(v));
                    }
                    true
                }
                Some(ColumnVector::Int32 { values, valid }) => {
                    let mut local: Option<i32> = match best {
                        Some(ScalarValue::Int32(v)) => Some(*v),
                        _ => None,
                    };
                    match &batch.selection {
                        None => {
                            for i in 0..batch.num_rows {
                                if valid[i] {
                                    let v = values[i];
                                    local = Some(local.map_or(v, |c| c.min(v)));
                                }
                            }
                        }
                        Some(sel) => {
                            for &idx in sel {
                                let i = idx as usize;
                                if valid[i] {
                                    let v = values[i];
                                    local = Some(local.map_or(v, |c| c.min(v)));
                                }
                            }
                        }
                    }
                    if let Some(v) = local {
                        *best = Some(ScalarValue::Int32(v));
                    }
                    true
                }
                _ => false,
            }
        }
        AggState::Max(best) => {
            let Some(BoundExpr::Column(cidx)) = call.args.first().map(|a| &a.expr) else {
                return false;
            };
            match batch.columns.get(*cidx) {
                Some(ColumnVector::Float64 { values, valid }) => {
                    let mut local: Option<f64> = match best {
                        Some(ScalarValue::Float64(v)) => Some(*v),
                        _ => None,
                    };
                    match &batch.selection {
                        None => {
                            for i in 0..batch.num_rows {
                                if valid[i] {
                                    let v = values[i];
                                    local = Some(match local {
                                        Some(cur) if cur >= v => cur,
                                        _ => v,
                                    });
                                }
                            }
                        }
                        Some(sel) => {
                            for &idx in sel {
                                let i = idx as usize;
                                if valid[i] {
                                    let v = values[i];
                                    local = Some(match local {
                                        Some(cur) if cur >= v => cur,
                                        _ => v,
                                    });
                                }
                            }
                        }
                    }
                    if let Some(v) = local {
                        *best = Some(ScalarValue::Float64(v));
                    }
                    true
                }
                Some(ColumnVector::Int64 { values, valid }) => {
                    let mut local: Option<i64> = match best {
                        Some(ScalarValue::Int64(v)) => Some(*v),
                        _ => None,
                    };
                    match &batch.selection {
                        None => {
                            for i in 0..batch.num_rows {
                                if valid[i] {
                                    let v = values[i];
                                    local = Some(local.map_or(v, |c| c.max(v)));
                                }
                            }
                        }
                        Some(sel) => {
                            for &idx in sel {
                                let i = idx as usize;
                                if valid[i] {
                                    let v = values[i];
                                    local = Some(local.map_or(v, |c| c.max(v)));
                                }
                            }
                        }
                    }
                    if let Some(v) = local {
                        *best = Some(ScalarValue::Int64(v));
                    }
                    true
                }
                Some(ColumnVector::Int32 { values, valid }) => {
                    let mut local: Option<i32> = match best {
                        Some(ScalarValue::Int32(v)) => Some(*v),
                        _ => None,
                    };
                    match &batch.selection {
                        None => {
                            for i in 0..batch.num_rows {
                                if valid[i] {
                                    let v = values[i];
                                    local = Some(local.map_or(v, |c| c.max(v)));
                                }
                            }
                        }
                        Some(sel) => {
                            for &idx in sel {
                                let i = idx as usize;
                                if valid[i] {
                                    let v = values[i];
                                    local = Some(local.map_or(v, |c| c.max(v)));
                                }
                            }
                        }
                    }
                    if let Some(v) = local {
                        *best = Some(ScalarValue::Int32(v));
                    }
                    true
                }
                _ => false,
            }
        }
        _ => false,
    }
}

// =============================================================================
// TOP-N BOUNDED HEAP OPERATOR (O(N log K) for ORDER BY ... LIMIT K)
// =============================================================================

struct TopNEntry {
    sort_keys: Vec<ScalarValue>,
    row: Row,
    directions: Vec<(SortDirection, bool)>,
}

impl PartialEq for TopNEntry {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for TopNEntry {}
impl PartialOrd for TopNEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for TopNEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        for ((a, b), &(dir, nulls_first)) in self
            .sort_keys
            .iter()
            .zip(other.sort_keys.iter())
            .zip(self.directions.iter())
        {
            let ord = a
                .compare_directed(b, dir == SortDirection::Desc, nulls_first)
                .unwrap_or(Ordering::Equal);
            if ord != Ordering::Equal {
                return ord;
            }
        }
        Ordering::Equal
    }
}

fn execute_top_n(
    batches: &[DataBatch],
    items: &[BoundOrderItem],
    limit: usize,
    offset: usize,
    schema: &[OutputColumn],
    source: &dyn TableDataSource,
    batch_size: usize,
) -> DqlResult<Vec<DataBatch>> {
    let cap = limit.saturating_add(offset);
    let directions: Vec<(SortDirection, bool)> =
        items.iter().map(|i| (i.direction, i.nulls_first)).collect();
    // Max-heap keeps the WORST of the top-K at top so we can pop it in O(log K) whenever a better row arrives!
    let mut heap: BinaryHeap<TopNEntry> = BinaryHeap::with_capacity(cap + 1);

    for batch in batches {
        if batch.is_empty() {
            continue;
        }
        let mut push_row = |r: usize| -> DqlResult<()> {
            let mut sort_keys = Vec::with_capacity(items.len());
            for item in items {
                sort_keys.push(eval_scalar_expr(
                    &item.expr.expr,
                    batch,
                    r,
                    source,
                    batch_size,
                )?);
            }
            let entry = TopNEntry {
                sort_keys,
                row: batch.get_row(r),
                directions: directions.clone(),
            };
            if heap.len() < cap {
                heap.push(entry);
            } else if let Some(worst) = heap.peek()
                && entry < *worst
            {
                heap.pop();
                heap.push(entry);
            }
            Ok(())
        };

        match &batch.selection {
            None => {
                for r in 0..batch.num_rows {
                    push_row(r)?;
                }
            }
            Some(sel) => {
                for &idx in sel {
                    push_row(idx as usize)?;
                }
            }
        }
    }

    let sorted: Vec<TopNEntry> = heap.into_sorted_vec();
    let rows: Vec<Row> = sorted
        .into_iter()
        .skip(offset)
        .take(limit)
        .map(|e| e.row)
        .collect();
    Ok(chunk_rows(schema, rows, batch_size))
}

pub(crate) fn compare_sort_keys(
    left: &[ScalarValue],
    right: &[ScalarValue],
    items: &[BoundOrderItem],
) -> DqlResult<Ordering> {
    for ((l, r), item) in left.iter().zip(right.iter()).zip(items.iter()) {
        let ord = l.compare_directed(r, item.direction == SortDirection::Desc, item.nulls_first)?;
        if ord != Ordering::Equal {
            return Ok(ord);
        }
    }
    Ok(Ordering::Equal)
}

// =============================================================================
// EXPRESSION EVALUATOR (Full SQL 3-Valued NULL Logic + Built-in Functions)
// =============================================================================

pub fn eval_bool(
    batch: &DataBatch,
    expr: &BoundExpr,
    row: usize,
    source: &dyn TableDataSource,
    batch_size: usize,
) -> DqlResult<bool> {
    match eval_scalar_expr(expr, batch, row, source, batch_size)? {
        ScalarValue::Bool(v) => Ok(v),
        ScalarValue::Null => Ok(false),
        other => Err(dql_err!(
            ErrorCode::TypeError,
            "executor::eval_bool",
            "expected boolean expression, got {:?}",
            other.data_type()
        )),
    }
}

pub fn eval_scalar_expr(
    expr: &BoundExpr,
    batch: &DataBatch,
    row: usize,
    source: &dyn TableDataSource,
    batch_size: usize,
) -> DqlResult<ScalarValue> {
    match expr {
        BoundExpr::Column(idx) => Ok(batch.columns[*idx].get_scalar(row)),
        BoundExpr::OuterColumn { depth, col_idx } => Err(dql_err!(
            ErrorCode::Internal,
            "executor::outer_column",
            "unbound correlated outer column reference (depth={}, col={})",
            depth,
            col_idx
        )),
        BoundExpr::Literal(v) => Ok(v.clone()),
        BoundExpr::Wildcard => Ok(ScalarValue::Int64(1)),
        BoundExpr::Unary { op, expr } => {
            let val = eval_scalar_expr(expr, batch, row, source, batch_size)?;
            match op {
                UnaryOperator::Not => match val {
                    ScalarValue::Null => Ok(ScalarValue::Null), // SQL 3-valued logic: NOT NULL == NULL!
                    ScalarValue::Bool(b) => Ok(ScalarValue::Bool(!b)),
                    _ => Err(dql_err!(
                        ErrorCode::TypeError,
                        "executor::not",
                        "NOT requires boolean operand"
                    )),
                },
                UnaryOperator::Plus => Ok(val),
                UnaryOperator::Minus => negate(val),
            }
        }
        BoundExpr::Binary { left, op, right } => {
            // Short-circuit 3-valued boolean logic for AND / OR!
            match op {
                BinaryOperator::And => {
                    let lv = eval_scalar_expr(left, batch, row, source, batch_size)?;
                    if matches!(lv, ScalarValue::Bool(false)) {
                        return Ok(ScalarValue::Bool(false)); // FALSE AND NULL == FALSE!
                    }
                    let rv = eval_scalar_expr(right, batch, row, source, batch_size)?;
                    return match (lv, rv) {
                        (ScalarValue::Bool(false), _) | (_, ScalarValue::Bool(false)) => {
                            Ok(ScalarValue::Bool(false))
                        }
                        (ScalarValue::Bool(true), ScalarValue::Bool(true)) => {
                            Ok(ScalarValue::Bool(true))
                        }
                        (ScalarValue::Null, _) | (_, ScalarValue::Null) => Ok(ScalarValue::Null),
                        _ => Err(dql_err!(
                            ErrorCode::TypeError,
                            "executor::and",
                            "AND requires boolean operands"
                        )),
                    };
                }
                BinaryOperator::Or => {
                    let lv = eval_scalar_expr(left, batch, row, source, batch_size)?;
                    if matches!(lv, ScalarValue::Bool(true)) {
                        return Ok(ScalarValue::Bool(true)); // TRUE OR NULL == TRUE!
                    }
                    let rv = eval_scalar_expr(right, batch, row, source, batch_size)?;
                    return match (lv, rv) {
                        (ScalarValue::Bool(true), _) | (_, ScalarValue::Bool(true)) => {
                            Ok(ScalarValue::Bool(true))
                        }
                        (ScalarValue::Bool(false), ScalarValue::Bool(false)) => {
                            Ok(ScalarValue::Bool(false))
                        }
                        (ScalarValue::Null, _) | (_, ScalarValue::Null) => Ok(ScalarValue::Null),
                        _ => Err(dql_err!(
                            ErrorCode::TypeError,
                            "executor::or",
                            "OR requires boolean operands"
                        )),
                    };
                }
                _ => {}
            }
            let lv = eval_scalar_expr(left, batch, row, source, batch_size)?;
            let rv = eval_scalar_expr(right, batch, row, source, batch_size)?;
            eval_binary(*op, lv, rv)
        }
        BoundExpr::FuncCall { name, args, .. } => {
            // Special lazy handling for COALESCE, MySQL IFNULL(a, b), and MySQL IF(cond, a, b)
            if name == "COALESCE" || name == "IFNULL" {
                if name == "IFNULL" && args.len() != 2 {
                    return Err(dql_err!(
                        ErrorCode::ExecutionError,
                        "fn::ifnull",
                        "IFNULL requires exactly 2 arguments"
                    ));
                }
                for arg in args {
                    let v = eval_scalar_expr(arg, batch, row, source, batch_size)?;
                    if !v.is_null() {
                        return Ok(v);
                    }
                }
                return Ok(ScalarValue::Null);
            }
            if name == "IF" {
                if args.len() != 3 {
                    return Err(dql_err!(
                        ErrorCode::ExecutionError,
                        "fn::if",
                        "IF requires exactly 3 arguments"
                    ));
                }
                let cond_val = eval_scalar_expr(&args[0], batch, row, source, batch_size)?;
                let truthy = match cond_val {
                    ScalarValue::Bool(b) => b,
                    ScalarValue::Null => false,
                    ScalarValue::Int8(n) => n != 0,
                    ScalarValue::Int16(n) => n != 0,
                    ScalarValue::Int32(n) => n != 0,
                    ScalarValue::Int64(n) => n != 0,
                    ScalarValue::Float32(f) => f != 0.0,
                    ScalarValue::Float64(f) => f != 0.0,
                    ScalarValue::Decimal(m, _) => m != 0,
                    other => {
                        return Err(dql_err!(
                            ErrorCode::TypeError,
                            "fn::if",
                            "IF condition expected boolean/numeric, got {:?}",
                            other.data_type()
                        ));
                    }
                };
                return if truthy {
                    eval_scalar_expr(&args[1], batch, row, source, batch_size)
                } else {
                    eval_scalar_expr(&args[2], batch, row, source, batch_size)
                };
            }
            let mut vals = Vec::with_capacity(args.len());
            for arg in args {
                vals.push(eval_scalar_expr(arg, batch, row, source, batch_size)?);
            }
            if name == "CURRENT_USER" {
                return Ok(ScalarValue::Text(source.current_user().to_string()));
            }
            if name == "LAST_INSERT_ID" {
                return Ok(ScalarValue::Int64(source.last_insert_id()));
            }
            if name == "NEXTVAL" {
                let seq_name = vals
                    .first()
                    .and_then(|v| match v {
                        ScalarValue::Text(s) => Some(s.as_str()),
                        _ => None,
                    })
                    .ok_or_else(|| {
                        dql_err!(
                            ErrorCode::TypeError,
                            "executor::nextval",
                            "nextval() expects a text sequence name"
                        )
                    })?;
                return Ok(ScalarValue::Int64(source.nextval(seq_name)?));
            }
            if name == "CURRVAL" {
                let seq_name = vals
                    .first()
                    .and_then(|v| match v {
                        ScalarValue::Text(s) => Some(s.as_str()),
                        _ => None,
                    })
                    .ok_or_else(|| {
                        dql_err!(
                            ErrorCode::TypeError,
                            "executor::currval",
                            "currval() expects a text sequence name"
                        )
                    })?;
                return Ok(ScalarValue::Int64(source.currval(seq_name)?));
            }
            if name == "SETVAL" {
                if vals.len() < 2 || vals.len() > 3 {
                    return Err(dql_err!(
                        ErrorCode::TypeError,
                        "executor::setval",
                        "setval() expects 2 or 3 arguments (name, value [, is_called])"
                    ));
                }
                let seq_name = match &vals[0] {
                    ScalarValue::Text(s) => s.as_str(),
                    _ => {
                        return Err(dql_err!(
                            ErrorCode::TypeError,
                            "executor::setval",
                            "setval() first argument must be a text sequence name"
                        ));
                    }
                };
                let new_val = vals[1].as_i64().ok_or_else(|| {
                    dql_err!(
                        ErrorCode::TypeError,
                        "executor::setval",
                        "setval() second argument must be an integer"
                    )
                })?;
                let is_called = match vals.get(2) {
                    Some(ScalarValue::Bool(b)) => *b,
                    None => true,
                    _ => {
                        return Err(dql_err!(
                            ErrorCode::TypeError,
                            "executor::setval",
                            "setval() third argument must be a boolean"
                        ));
                    }
                };
                return Ok(ScalarValue::Int64(
                    source.setval(seq_name, new_val, is_called)?,
                ));
            }
            eval_function(name, &vals)
        }
        BoundExpr::Cast {
            expr,
            data_type,
            max_len,
        } => {
            let val = eval_scalar_expr(expr, batch, row, source, batch_size)?;
            cast_with_max_len(val, data_type, *max_len)
        }
        BoundExpr::Between {
            expr,
            low,
            high,
            negated,
        } => {
            let val = eval_scalar_expr(expr, batch, row, source, batch_size)?;
            let lo = eval_scalar_expr(low, batch, row, source, batch_size)?;
            let hi = eval_scalar_expr(high, batch, row, source, batch_size)?;
            if val.is_null() || lo.is_null() || hi.is_null() {
                return Ok(ScalarValue::Null);
            }
            let in_range =
                val.compare(&lo)? != Ordering::Less && val.compare(&hi)? != Ordering::Greater;
            Ok(ScalarValue::Bool(if *negated {
                !in_range
            } else {
                in_range
            }))
        }
        BoundExpr::InList {
            expr,
            list,
            negated,
        } => {
            let needle = eval_scalar_expr(expr, batch, row, source, batch_size)?;
            if needle.is_null() {
                return Ok(ScalarValue::Null);
            }
            let mut has_null = false;
            for item in list {
                let cand = eval_scalar_expr(item, batch, row, source, batch_size)?;
                if cand.is_null() {
                    has_null = true;
                } else if needle.compare(&cand)? == Ordering::Equal {
                    return Ok(ScalarValue::Bool(!*negated));
                }
            }
            if has_null {
                Ok(ScalarValue::Null)
            } else {
                Ok(ScalarValue::Bool(*negated))
            }
        }
        BoundExpr::InSubquery {
            expr,
            subquery,
            negated,
        } => {
            let needle = eval_scalar_expr(expr, batch, row, source, batch_size)?;
            let sub_batches = eval_subquery_for_row(subquery, batch, row, source, batch_size)?;
            let sub_rows = flatten_batches(&sub_batches);
            if sub_rows.is_empty() {
                return Ok(ScalarValue::Bool(*negated));
            }
            if needle.is_null() {
                return Ok(ScalarValue::Null);
            }
            let mut has_null = false;
            for srow in sub_rows {
                let cand = srow.into_iter().next().unwrap_or(ScalarValue::Null);
                if cand.is_null() {
                    has_null = true;
                } else if needle.compare(&cand)? == Ordering::Equal {
                    return Ok(ScalarValue::Bool(!*negated));
                }
            }
            if has_null {
                Ok(ScalarValue::Null)
            } else {
                Ok(ScalarValue::Bool(*negated))
            }
        }
        BoundExpr::ScalarSubquery(subquery) => {
            let sub_batches = eval_subquery_for_row(subquery, batch, row, source, batch_size)?;
            let sub_rows = flatten_batches(&sub_batches);
            if sub_rows.len() > 1 {
                return Err(dql_err!(
                    ErrorCode::ExecutionError,
                    "executor::scalar_subquery",
                    "scalar subquery returned more than one row"
                ));
            }
            Ok(sub_rows
                .into_iter()
                .next()
                .and_then(|r| r.into_iter().next())
                .unwrap_or(ScalarValue::Null))
        }
        BoundExpr::Exists { subquery, negated } => {
            let batches = eval_subquery_for_row(subquery, batch, row, source, batch_size)?;
            let exists = batches.iter().any(|b| !b.is_empty());
            Ok(ScalarValue::Bool(if *negated { !exists } else { exists }))
        }
        BoundExpr::Case {
            operand,
            when_clauses,
            else_clause,
        } => {
            if let Some(op_expr) = operand {
                let target = eval_scalar_expr(op_expr, batch, row, source, batch_size)?;
                if !target.is_null() {
                    for (w, t) in when_clauses {
                        let wv = eval_scalar_expr(w, batch, row, source, batch_size)?;
                        if !wv.is_null() && target.compare(&wv)? == Ordering::Equal {
                            return eval_scalar_expr(t, batch, row, source, batch_size);
                        }
                    }
                }
            } else {
                for (w, t) in when_clauses {
                    if eval_bool(batch, w, row, source, batch_size)? {
                        return eval_scalar_expr(t, batch, row, source, batch_size);
                    }
                }
            }
            if let Some(el) = else_clause {
                eval_scalar_expr(el, batch, row, source, batch_size)
            } else {
                Ok(ScalarValue::Null)
            }
        }
    }
}

fn eval_subquery_for_row(
    subquery: &PhysicalPlan,
    batch: &DataBatch,
    row: usize,
    source: &dyn TableDataSource,
    batch_size: usize,
) -> DqlResult<Vec<DataBatch>> {
    if subquery.has_outer_refs() {
        let outer_row: Vec<ScalarValue> = batch
            .columns
            .iter()
            .map(|col| col.get_scalar(row))
            .collect();
        let instantiated = subquery.bind_outer_row(&outer_row);
        execute_plan(&instantiated, source, batch_size)
    } else {
        execute_plan(subquery, source, batch_size)
    }
}

fn eval_binary(
    op: BinaryOperator,
    left: ScalarValue,
    right: ScalarValue,
) -> DqlResult<ScalarValue> {
    // Handle `IS` / `IS NOT` (works on NULL and booleans!)
    match op {
        BinaryOperator::Is => {
            let eq = match (&left, &right) {
                (ScalarValue::Null, ScalarValue::Null) => true,
                (ScalarValue::Bool(a), ScalarValue::Bool(b)) => a == b,
                _ => false,
            };
            return Ok(ScalarValue::Bool(eq));
        }
        BinaryOperator::IsNot => {
            let eq = match (&left, &right) {
                (ScalarValue::Null, ScalarValue::Null) => true,
                (ScalarValue::Bool(a), ScalarValue::Bool(b)) => a == b,
                _ => false,
            };
            return Ok(ScalarValue::Bool(!eq));
        }
        _ => {}
    }

    if left.is_null() || right.is_null() {
        return Ok(ScalarValue::Null);
    }

    match op {
        BinaryOperator::Add => numeric_binop(left, right, BinArith::Add),
        BinaryOperator::Sub => numeric_binop(left, right, BinArith::Sub),
        BinaryOperator::Mul => numeric_binop(left, right, BinArith::Mul),
        BinaryOperator::Div => numeric_binop(left, right, BinArith::Div),
        BinaryOperator::Mod => numeric_binop(left, right, BinArith::Mod),
        BinaryOperator::Concat => Ok(ScalarValue::Text(format!("{}{}", left, right))),
        BinaryOperator::L2Distance => vector_l2_distance(&left, &right),
        BinaryOperator::CosineDistance => vector_cosine_distance(&left, &right),
        BinaryOperator::Eq => Ok(ScalarValue::Bool(left.compare(&right)? == Ordering::Equal)),
        BinaryOperator::NotEq => Ok(ScalarValue::Bool(left.compare(&right)? != Ordering::Equal)),
        BinaryOperator::Lt => Ok(ScalarValue::Bool(left.compare(&right)? == Ordering::Less)),
        BinaryOperator::Lte => Ok(ScalarValue::Bool(matches!(
            left.compare(&right)?,
            Ordering::Less | Ordering::Equal
        ))),
        BinaryOperator::Gt => Ok(ScalarValue::Bool(
            left.compare(&right)? == Ordering::Greater,
        )),
        BinaryOperator::Gte => Ok(ScalarValue::Bool(matches!(
            left.compare(&right)?,
            Ordering::Greater | Ordering::Equal
        ))),
        BinaryOperator::Like => Ok(ScalarValue::Bool(like_match(
            &left.to_string(),
            &right.to_string(),
            false,
        ))),
        BinaryOperator::ILike => Ok(ScalarValue::Bool(like_match(
            &left.to_string(),
            &right.to_string(),
            true,
        ))),
        BinaryOperator::And | BinaryOperator::Or | BinaryOperator::Is | BinaryOperator::IsNot => {
            unreachable!()
        }
    }
}

#[derive(Clone, Copy)]
enum BinArith {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
}

fn int_width_rank(v: &ScalarValue) -> Option<u8> {
    match v {
        ScalarValue::Int8(_) => Some(1),
        ScalarValue::Int16(_) => Some(2),
        ScalarValue::Int32(_) => Some(3),
        ScalarValue::Int64(_) => Some(4),
        _ => None,
    }
}

fn wrap_int_with_rank(res: i64, rank: u8, op_name: &'static str) -> DqlResult<ScalarValue> {
    match rank {
        1 => i8::try_from(res).map(ScalarValue::Int8).map_err(|_| {
            dql_err!(
                ErrorCode::NumericOverflow,
                op_name,
                "smallint/tinyint (int8) out of range"
            )
        }),
        2 => i16::try_from(res).map(ScalarValue::Int16).map_err(|_| {
            dql_err!(
                ErrorCode::NumericOverflow,
                op_name,
                "smallint (int16) out of range"
            )
        }),
        3 => i32::try_from(res).map(ScalarValue::Int32).map_err(|_| {
            dql_err!(
                ErrorCode::NumericOverflow,
                op_name,
                "integer (int32) out of range"
            )
        }),
        _ => Ok(ScalarValue::Int64(res)),
    }
}

fn numeric_binop(left: ScalarValue, right: ScalarValue, op: BinArith) -> DqlResult<ScalarValue> {
    if let (Some(lr), Some(rr)) = (int_width_rank(&left), int_width_rank(&right)) {
        let rank = lr.max(rr);
        let a = left.as_i64().unwrap();
        let b = right.as_i64().unwrap();
        let (res, op_name) = match op {
            BinArith::Add => (
                a.checked_add(b).ok_or_else(|| {
                    dql_err!(
                        ErrorCode::NumericOverflow,
                        "executor::add",
                        "integer overflow"
                    )
                })?,
                "executor::add",
            ),
            BinArith::Sub => (
                a.checked_sub(b).ok_or_else(|| {
                    dql_err!(
                        ErrorCode::NumericOverflow,
                        "executor::sub",
                        "integer overflow"
                    )
                })?,
                "executor::sub",
            ),
            BinArith::Mul => (
                a.checked_mul(b).ok_or_else(|| {
                    dql_err!(
                        ErrorCode::NumericOverflow,
                        "executor::mul",
                        "integer overflow"
                    )
                })?,
                "executor::mul",
            ),
            BinArith::Div => {
                if b == 0 {
                    return Err(dql_err!(
                        ErrorCode::DivisionByZero,
                        "executor::div",
                        "division by zero"
                    ));
                }
                (
                    a.checked_div(b).ok_or_else(|| {
                        dql_err!(
                            ErrorCode::NumericOverflow,
                            "executor::div",
                            "integer overflow"
                        )
                    })?,
                    "executor::div",
                )
            }
            BinArith::Mod => {
                if b == 0 {
                    return Err(dql_err!(
                        ErrorCode::DivisionByZero,
                        "executor::mod",
                        "modulo by zero"
                    ));
                }
                (
                    a.checked_rem(b).ok_or_else(|| {
                        dql_err!(
                            ErrorCode::NumericOverflow,
                            "executor::mod",
                            "integer overflow"
                        )
                    })?,
                    "executor::mod",
                )
            }
        };
        return wrap_int_with_rank(res, rank, op_name);
    }

    let any_float = matches!(
        (&left, &right),
        (ScalarValue::Float32(_) | ScalarValue::Float64(_), _)
            | (_, ScalarValue::Float32(_) | ScalarValue::Float64(_))
    );
    let any_decimal = matches!(
        (&left, &right),
        (ScalarValue::Decimal(_, _), _) | (_, ScalarValue::Decimal(_, _))
    );
    if any_decimal
        && !any_float
        && let (Some((m1, s1)), Some((m2, s2))) = (left.as_decimal(), right.as_decimal())
    {
        let (m, s) = match op {
            BinArith::Add => crate::types::decimal_add(m1, s1, m2, s2)?,
            BinArith::Sub => crate::types::decimal_sub(m1, s1, m2, s2)?,
            BinArith::Mul => crate::types::decimal_mul(m1, s1, m2, s2)?,
            BinArith::Div => crate::types::decimal_div(m1, s1, m2, s2)?,
            BinArith::Mod => crate::types::decimal_rem(m1, s1, m2, s2)?,
        };
        return Ok(ScalarValue::Decimal(m, s));
    }

    if let (Some(a), Some(b)) = (left.as_f64(), right.as_f64()) {
        let res = match op {
            BinArith::Add => a + b,
            BinArith::Sub => a - b,
            BinArith::Mul => a * b,
            BinArith::Div => {
                if b == 0.0 {
                    return Err(dql_err!(
                        ErrorCode::DivisionByZero,
                        "executor::div",
                        "division by zero"
                    ));
                }
                a / b
            }
            BinArith::Mod => {
                if b == 0.0 {
                    return Err(dql_err!(
                        ErrorCode::DivisionByZero,
                        "executor::mod",
                        "modulo by zero"
                    ));
                }
                a % b
            }
        };
        return Ok(ScalarValue::Float64(res));
    }

    Err(dql_err!(
        ErrorCode::TypeError,
        "executor::numeric_binop",
        "arithmetic requires numeric operands, got {:?} and {:?}",
        left.data_type(),
        right.data_type()
    ))
}

fn negate(value: ScalarValue) -> DqlResult<ScalarValue> {
    match value {
        ScalarValue::Int8(v) => v.checked_neg().map(ScalarValue::Int8).ok_or_else(|| {
            dql_err!(
                ErrorCode::NumericOverflow,
                "executor::negate",
                "int8 overflow"
            )
        }),
        ScalarValue::Int16(v) => v.checked_neg().map(ScalarValue::Int16).ok_or_else(|| {
            dql_err!(
                ErrorCode::NumericOverflow,
                "executor::negate",
                "int16 overflow"
            )
        }),
        ScalarValue::Int32(v) => v.checked_neg().map(ScalarValue::Int32).ok_or_else(|| {
            dql_err!(
                ErrorCode::NumericOverflow,
                "executor::negate",
                "int32 overflow"
            )
        }),
        ScalarValue::Int64(v) => v.checked_neg().map(ScalarValue::Int64).ok_or_else(|| {
            dql_err!(
                ErrorCode::NumericOverflow,
                "executor::negate",
                "int64 overflow"
            )
        }),
        ScalarValue::Float32(v) => Ok(ScalarValue::Float32(-v)),
        ScalarValue::Float64(v) => Ok(ScalarValue::Float64(-v)),
        ScalarValue::Decimal(m, s) => m
            .checked_neg()
            .map(|nm| ScalarValue::Decimal(nm, s))
            .ok_or_else(|| {
                dql_err!(
                    ErrorCode::NumericOverflow,
                    "executor::negate",
                    "numeric overflow"
                )
            }),
        ScalarValue::Null => Ok(ScalarValue::Null),
        _ => Err(dql_err!(
            ErrorCode::TypeError,
            "executor::negate",
            "negation requires numeric input"
        )),
    }
}

/// Explicit `CAST(x AS VARCHAR(n))` truncates text to at most `n` Unicode characters
/// (matching PostgreSQL standard SQL explicit cast semantics).
fn cast_with_max_len(
    val: ScalarValue,
    data_type: &DataType,
    max_len: Option<u32>,
) -> DqlResult<ScalarValue> {
    let mut casted = val.cast_to(data_type)?;
    if *data_type == DataType::Text
        && let (Some(limit), ScalarValue::Text(s)) = (max_len, &mut casted)
    {
        let max_chars = limit as usize;
        if s.chars().count() > max_chars {
            *s = s.chars().take(max_chars).collect();
        }
    }
    Ok(casted)
}

fn eval_function(name: &str, args: &[ScalarValue]) -> DqlResult<ScalarValue> {
    match name {
        "__LIKE_ESCAPE" | "__ILIKE_ESCAPE" => {
            if args.len() != 3 {
                return Err(dql_err!(
                    ErrorCode::ExecutionError,
                    "fn::like_escape",
                    "LIKE ESCAPE requires 3 arguments"
                ));
            }
            if args.iter().any(ScalarValue::is_null) {
                return Ok(ScalarValue::Null);
            }
            let esc_str = args[2].to_string();
            let mut chars = esc_str.chars();
            let esc_char = match (chars.next(), chars.next()) {
                (None, _) => None, // Empty ESCAPE '' disables escaping (PostgreSQL standard)
                (Some(c), None) => Some(c),
                _ => {
                    return Err(dql_err!(
                        ErrorCode::ExecutionError,
                        "fn::like_escape",
                        "invalid escape string: escape string must be empty or one character"
                    ));
                }
            };
            Ok(ScalarValue::Bool(like_match_with_escape(
                &args[0].to_string(),
                &args[1].to_string(),
                esc_char,
                name == "__ILIKE_ESCAPE",
            )))
        }
        "VERSION" => Ok(ScalarValue::Text(
            concat!(
                "DappsQL ",
                env!("CARGO_PKG_VERSION"),
                " (Rust Vectorized MVCC + ARIES + Sharded Engine)"
            )
            .to_string(),
        )),
        "NOW" | "CURRENT_TIMESTAMP" => Ok(ScalarValue::Timestamp(
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_micros() as i64,
        )),
        "CURRENT_DATE" => {
            let secs = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs();
            Ok(ScalarValue::Date((secs / 86_400) as i32))
        }
        "NULLIF" => {
            if args.len() < 2 {
                return Err(dql_err!(
                    ErrorCode::ExecutionError,
                    "fn::nullif",
                    "NULLIF requires 2 arguments"
                ));
            }
            if args[0].is_null() || args[1].is_null() {
                return Ok(args[0].clone());
            }
            if args[0].compare(&args[1])? == Ordering::Equal {
                Ok(ScalarValue::Null)
            } else {
                Ok(args[0].clone())
            }
        }
        "GREATEST" => {
            let mut best: Option<ScalarValue> = None;
            for a in args {
                if a.is_null() {
                    continue;
                }
                match &best {
                    None => best = Some(a.clone()),
                    Some(cur) => {
                        if a.compare(cur)? == Ordering::Greater {
                            best = Some(a.clone());
                        }
                    }
                }
            }
            Ok(best.unwrap_or(ScalarValue::Null))
        }
        "LEAST" => {
            let mut best: Option<ScalarValue> = None;
            for a in args {
                if a.is_null() {
                    continue;
                }
                match &best {
                    None => best = Some(a.clone()),
                    Some(cur) => {
                        if a.compare(cur)? == Ordering::Less {
                            best = Some(a.clone());
                        }
                    }
                }
            }
            Ok(best.unwrap_or(ScalarValue::Null))
        }
        "CONCAT" => {
            let mut out = String::new();
            for a in args {
                if !a.is_null() {
                    out.push_str(&a.to_string());
                }
            }
            Ok(ScalarValue::Text(out))
        }
        "CONCAT_WS" => {
            let Some(sep_val) = args.first() else {
                return Err(dql_err!(
                    ErrorCode::ExecutionError,
                    "fn::concat_ws",
                    "CONCAT_WS requires at least 1 argument"
                ));
            };
            if sep_val.is_null() {
                return Ok(ScalarValue::Null);
            }
            let sep = sep_val.to_string();
            let mut out = String::new();
            let mut first = true;
            for a in &args[1..] {
                if a.is_null() {
                    continue;
                }
                if !first {
                    out.push_str(&sep);
                }
                out.push_str(&a.to_string());
                first = false;
            }
            Ok(ScalarValue::Text(out))
        }
        "LENGTH" | "CHAR_LENGTH" => {
            let Some(v) = args.first() else {
                return Err(dql_err!(
                    ErrorCode::ExecutionError,
                    "fn::length",
                    "LENGTH requires 1 arg"
                ));
            };
            if v.is_null() {
                return Ok(ScalarValue::Null);
            }
            Ok(ScalarValue::Int64(v.to_string().chars().count() as i64))
        }
        "UPPER" => {
            let Some(v) = args.first() else {
                return Err(dql_err!(
                    ErrorCode::ExecutionError,
                    "fn::upper",
                    "UPPER requires 1 arg"
                ));
            };
            if v.is_null() {
                return Ok(ScalarValue::Null);
            }
            Ok(ScalarValue::Text(v.to_string().to_uppercase()))
        }
        "LOWER" => {
            let Some(v) = args.first() else {
                return Err(dql_err!(
                    ErrorCode::ExecutionError,
                    "fn::lower",
                    "LOWER requires 1 arg"
                ));
            };
            if v.is_null() {
                return Ok(ScalarValue::Null);
            }
            Ok(ScalarValue::Text(v.to_string().to_lowercase()))
        }
        "TRIM" => {
            let Some(v) = args.first() else {
                return Err(dql_err!(
                    ErrorCode::ExecutionError,
                    "fn::trim",
                    "TRIM requires 1 or 2 args"
                ));
            };
            if v.is_null() {
                return Ok(ScalarValue::Null);
            }
            let s = v.to_string();
            if let Some(chars_val) = args.get(1) {
                if chars_val.is_null() {
                    return Ok(ScalarValue::Null);
                }
                let chars = chars_val.to_string();
                Ok(ScalarValue::Text(
                    s.trim_matches(|c| chars.contains(c)).to_string(),
                ))
            } else {
                Ok(ScalarValue::Text(s.trim().to_string()))
            }
        }
        "LTRIM" => {
            let Some(v) = args.first() else {
                return Err(dql_err!(
                    ErrorCode::ExecutionError,
                    "fn::ltrim",
                    "LTRIM requires 1 or 2 args"
                ));
            };
            if v.is_null() {
                return Ok(ScalarValue::Null);
            }
            let s = v.to_string();
            if let Some(chars_val) = args.get(1) {
                if chars_val.is_null() {
                    return Ok(ScalarValue::Null);
                }
                let chars = chars_val.to_string();
                Ok(ScalarValue::Text(
                    s.trim_start_matches(|c| chars.contains(c)).to_string(),
                ))
            } else {
                Ok(ScalarValue::Text(s.trim_start().to_string()))
            }
        }
        "RTRIM" => {
            let Some(v) = args.first() else {
                return Err(dql_err!(
                    ErrorCode::ExecutionError,
                    "fn::rtrim",
                    "RTRIM requires 1 or 2 args"
                ));
            };
            if v.is_null() {
                return Ok(ScalarValue::Null);
            }
            let s = v.to_string();
            if let Some(chars_val) = args.get(1) {
                if chars_val.is_null() {
                    return Ok(ScalarValue::Null);
                }
                let chars = chars_val.to_string();
                Ok(ScalarValue::Text(
                    s.trim_end_matches(|c| chars.contains(c)).to_string(),
                ))
            } else {
                Ok(ScalarValue::Text(s.trim_end().to_string()))
            }
        }
        "SUBSTR" | "SUBSTRING" => {
            if args.len() < 2 {
                return Err(dql_err!(
                    ErrorCode::ExecutionError,
                    "fn::substr",
                    "SUBSTR requires 2 or 3 args"
                ));
            }
            if args[0].is_null() || args[1].is_null() {
                return Ok(ScalarValue::Null);
            }
            let text = args[0].to_string();
            // SQL/PostgreSQL standard 1-indexed SUBSTRING handling start <= 0 accurately:
            // e.g. SUBSTRING('hello', 0, 3) -> window [0, 3) clamped to [1, 3) -> 'he' (2 chars).
            let start = args[1].as_i64().unwrap_or(1);
            let skip = (start.max(1) - 1) as usize;
            if let Some(len_val) = args.get(2) {
                if len_val.is_null() {
                    return Ok(ScalarValue::Null);
                }
                let len = len_val.as_i64().unwrap_or(0);
                if len < 0 {
                    return Err(dql_err!(
                        ErrorCode::ExecutionError,
                        "fn::substr",
                        "negative substring length not allowed"
                    ));
                }
                let end = start.saturating_add(len);
                let lo = start.max(1);
                let take = if end <= lo { 0 } else { (end - lo) as usize };
                Ok(ScalarValue::Text(
                    text.chars().skip(skip).take(take).collect(),
                ))
            } else {
                Ok(ScalarValue::Text(text.chars().skip(skip).collect()))
            }
        }
        "REPLACE" => {
            if args.len() < 3 {
                return Err(dql_err!(
                    ErrorCode::ExecutionError,
                    "fn::replace",
                    "REPLACE requires 3 args"
                ));
            }
            if args.iter().any(ScalarValue::is_null) {
                return Ok(ScalarValue::Null);
            }
            Ok(ScalarValue::Text(
                args[0]
                    .to_string()
                    .replace(&args[1].to_string(), &args[2].to_string()),
            ))
        }
        "LEFT" => {
            if args.len() < 2 {
                return Err(dql_err!(
                    ErrorCode::ExecutionError,
                    "fn::left",
                    "LEFT requires 2 args"
                ));
            }
            if args[0].is_null() || args[1].is_null() {
                return Ok(ScalarValue::Null);
            }
            let s = args[0].to_string();
            let n = args[1].as_i64().unwrap_or(0);
            if n >= 0 {
                Ok(ScalarValue::Text(s.chars().take(n as usize).collect()))
            } else {
                // PostgreSQL standard: LEFT(s, -k) returns all but the last |k| characters!
                let chars: Vec<char> = s.chars().collect();
                let drop_tail = n.unsigned_abs() as usize;
                let keep = chars.len().saturating_sub(drop_tail);
                Ok(ScalarValue::Text(chars[..keep].iter().collect()))
            }
        }
        "RIGHT" => {
            if args.len() < 2 {
                return Err(dql_err!(
                    ErrorCode::ExecutionError,
                    "fn::right",
                    "RIGHT requires 2 args"
                ));
            }
            if args[0].is_null() || args[1].is_null() {
                return Ok(ScalarValue::Null);
            }
            let s = args[0].to_string();
            let chars: Vec<char> = s.chars().collect();
            let n = args[1].as_i64().unwrap_or(0);
            if n >= 0 {
                let start = chars.len().saturating_sub(n as usize);
                Ok(ScalarValue::Text(chars[start..].iter().collect()))
            } else {
                // PostgreSQL standard: RIGHT(s, -k) returns all but the first |k| characters!
                let skip = (n.unsigned_abs() as usize).min(chars.len());
                Ok(ScalarValue::Text(chars[skip..].iter().collect()))
            }
        }
        "REPEAT" => {
            if args.len() < 2 {
                return Err(dql_err!(
                    ErrorCode::ExecutionError,
                    "fn::repeat",
                    "REPEAT requires 2 args"
                ));
            }
            if args[0].is_null() || args[1].is_null() {
                return Ok(ScalarValue::Null);
            }
            let s = args[0].to_string();
            let n = args[1].as_i64().unwrap_or(0).max(0) as usize;
            if s.len().saturating_mul(n) > 16 * 1024 * 1024 {
                return Err(dql_err!(
                    ErrorCode::OutOfMemory,
                    "fn::repeat",
                    "REPEAT result exceeds maximum allowed length (16 MiB)"
                ));
            }
            Ok(ScalarValue::Text(s.repeat(n)))
        }
        "REVERSE" => {
            let Some(v) = args.first() else {
                return Err(dql_err!(
                    ErrorCode::ExecutionError,
                    "fn::reverse",
                    "REVERSE requires 1 arg"
                ));
            };
            if v.is_null() {
                return Ok(ScalarValue::Null);
            }
            Ok(ScalarValue::Text(v.to_string().chars().rev().collect()))
        }
        "LPAD" | "RPAD" => {
            if args.len() < 2 {
                return Err(dql_err!(
                    ErrorCode::ExecutionError,
                    "fn::pad",
                    "{} requires 2 or 3 args",
                    name
                ));
            }
            if args[0].is_null() || args[1].is_null() || args.get(2).is_some_and(|v| v.is_null()) {
                return Ok(ScalarValue::Null);
            }
            let s: Vec<char> = args[0].to_string().chars().collect();
            let target = args[1].as_i64().unwrap_or(0).max(0) as usize;
            if target <= s.len() {
                return Ok(ScalarValue::Text(s[..target].iter().collect()));
            }
            let fill: Vec<char> = args
                .get(2)
                .map(|v| v.to_string())
                .unwrap_or_else(|| " ".to_string())
                .chars()
                .collect();
            if fill.is_empty() {
                return Ok(ScalarValue::Text(s.into_iter().collect()));
            }
            let pad_len = target - s.len();
            let mut pad = Vec::with_capacity(pad_len);
            for i in 0..pad_len {
                pad.push(fill[i % fill.len()]);
            }
            let mut out = String::with_capacity(target);
            if name == "LPAD" {
                out.extend(pad);
                out.extend(s);
            } else {
                out.extend(s);
                out.extend(pad);
            }
            Ok(ScalarValue::Text(out))
        }
        "SPLIT_PART" => {
            if args.len() < 3 {
                return Err(dql_err!(
                    ErrorCode::ExecutionError,
                    "fn::split_part",
                    "SPLIT_PART requires 3 args"
                ));
            }
            if args.iter().any(ScalarValue::is_null) {
                return Ok(ScalarValue::Null);
            }
            let s = args[0].to_string();
            let delim = args[1].to_string();
            let idx = args[2].as_i64().unwrap_or(0);
            if idx == 0 {
                return Err(dql_err!(
                    ErrorCode::ExecutionError,
                    "fn::split_part",
                    "field position must not be zero"
                ));
            }
            let parts: Vec<&str> = if delim.is_empty() {
                vec![s.as_str()]
            } else {
                s.split(&delim).collect()
            };
            let picked = if idx > 0 {
                parts.get((idx - 1) as usize).copied().unwrap_or("")
            } else {
                let rev = idx.unsigned_abs() as usize;
                if rev <= parts.len() {
                    parts[parts.len() - rev]
                } else {
                    ""
                }
            };
            Ok(ScalarValue::Text(picked.to_string()))
        }
        "POSITION" | "STRPOS" => {
            if args.len() < 2 {
                return Err(dql_err!(
                    ErrorCode::ExecutionError,
                    "fn::strpos",
                    "STRPOS requires 2 args"
                ));
            }
            if args[0].is_null() || args[1].is_null() {
                return Ok(ScalarValue::Null);
            }
            let hay = args[0].to_string();
            let needle = args[1].to_string();
            let pos = hay
                .find(&needle)
                .map(|b| hay[..b].chars().count() as i64 + 1)
                .unwrap_or(0);
            Ok(ScalarValue::Int64(pos))
        }
        "MOD" => {
            if args.len() < 2 {
                return Err(dql_err!(
                    ErrorCode::ExecutionError,
                    "fn::mod",
                    "MOD requires 2 args"
                ));
            }
            if args[0].is_null() || args[1].is_null() {
                return Ok(ScalarValue::Null);
            }
            numeric_binop(args[0].clone(), args[1].clone(), BinArith::Mod)
        }
        "SIGN" => {
            let Some(v) = args.first() else {
                return Err(dql_err!(
                    ErrorCode::ExecutionError,
                    "fn::sign",
                    "SIGN requires 1 arg"
                ));
            };
            if v.is_null() {
                return Ok(ScalarValue::Null);
            }
            let s = match v {
                ScalarValue::Decimal(m, _) => m.signum() as i32,
                _ => {
                    let f = v.as_f64().ok_or_else(|| {
                        dql_err!(ErrorCode::TypeError, "fn::sign", "numeric expected")
                    })?;
                    if f > 0.0 {
                        1
                    } else if f < 0.0 {
                        -1
                    } else {
                        0
                    }
                }
            };
            Ok(ScalarValue::Int32(s))
        }
        "PI" => Ok(ScalarValue::Float64(std::f64::consts::PI)),
        "TRUNC" => {
            let Some(v) = args.first() else {
                return Err(dql_err!(
                    ErrorCode::ExecutionError,
                    "fn::trunc",
                    "TRUNC requires 1-2 args"
                ));
            };
            if v.is_null() {
                return Ok(ScalarValue::Null);
            }
            let digits = args.get(1).and_then(|d| d.as_i64()).unwrap_or(0);
            if let ScalarValue::Decimal(m, s) = v {
                if digits >= 0 {
                    let target = (digits as u64).min(crate::types::MAX_DECIMAL_SCALE as u64) as u8;
                    if target >= *s {
                        let nm = crate::types::decimal_rescale(*m, *s, target)?;
                        return Ok(ScalarValue::Decimal(nm, target));
                    }
                    let diff = *s - target;
                    let f = crate::types::pow10_i128(diff).unwrap_or(1);
                    return Ok(ScalarValue::Decimal(*m / f, target));
                }
                let int_val = if *s == 0 {
                    *m
                } else {
                    let f = crate::types::pow10_i128(*s).unwrap_or(1);
                    *m / f
                };
                let k = (-digits).min(crate::types::MAX_DECIMAL_PRECISION as i64) as u8;
                let Some(factor) = crate::types::pow10_i128(k) else {
                    return Ok(ScalarValue::Decimal(0, 0));
                };
                return Ok(ScalarValue::Decimal((int_val / factor) * factor, 0));
            }
            let f = v
                .as_f64()
                .ok_or_else(|| dql_err!(ErrorCode::TypeError, "fn::trunc", "numeric expected"))?;
            let factor = 10_f64.powi(digits as i32);
            Ok(ScalarValue::Float64((f * factor).trunc() / factor))
        }
        "ABS" => {
            let Some(v) = args.first() else {
                return Err(dql_err!(
                    ErrorCode::ExecutionError,
                    "fn::abs",
                    "ABS requires 1 arg"
                ));
            };
            match v {
                ScalarValue::Null => Ok(ScalarValue::Null),
                ScalarValue::Int8(x) => x.checked_abs().map(ScalarValue::Int8).ok_or_else(|| {
                    dql_err!(ErrorCode::NumericOverflow, "fn::abs", "int8 overflow")
                }),
                ScalarValue::Int16(x) => x.checked_abs().map(ScalarValue::Int16).ok_or_else(|| {
                    dql_err!(ErrorCode::NumericOverflow, "fn::abs", "int16 overflow")
                }),
                ScalarValue::Int32(x) => x.checked_abs().map(ScalarValue::Int32).ok_or_else(|| {
                    dql_err!(ErrorCode::NumericOverflow, "fn::abs", "int32 overflow")
                }),
                ScalarValue::Int64(x) => x.checked_abs().map(ScalarValue::Int64).ok_or_else(|| {
                    dql_err!(ErrorCode::NumericOverflow, "fn::abs", "int64 overflow")
                }),
                ScalarValue::Float32(x) => Ok(ScalarValue::Float32(x.abs())),
                ScalarValue::Float64(x) => Ok(ScalarValue::Float64(x.abs())),
                ScalarValue::Decimal(m, s) => m
                    .checked_abs()
                    .map(|a| ScalarValue::Decimal(a, *s))
                    .ok_or_else(|| {
                        dql_err!(ErrorCode::NumericOverflow, "fn::abs", "numeric overflow")
                    }),
                _ => Err(dql_err!(
                    ErrorCode::TypeError,
                    "fn::abs",
                    "ABS requires numeric arg"
                )),
            }
        }
        "ROUND" => {
            let Some(v) = args.first() else {
                return Err(dql_err!(
                    ErrorCode::ExecutionError,
                    "fn::round",
                    "ROUND requires 1-2 args"
                ));
            };
            if v.is_null() {
                return Ok(ScalarValue::Null);
            }
            let digits = args.get(1).and_then(|d| d.as_i64()).unwrap_or(0);
            if let ScalarValue::Decimal(m, s) = v {
                if digits >= 0 {
                    let target_scale =
                        (digits as u64).min(crate::types::MAX_DECIMAL_SCALE as u64) as u8;
                    let nm = crate::types::decimal_rescale(*m, *s, target_scale)?;
                    return Ok(ScalarValue::Decimal(nm, target_scale));
                } else {
                    let int_val = crate::types::decimal_rescale(*m, *s, 0)?;
                    let k = (-digits).min(crate::types::MAX_DECIMAL_PRECISION as i64) as u8;
                    let Some(factor) = crate::types::pow10_u128(k) else {
                        return Ok(ScalarValue::Decimal(0, 0));
                    };
                    let neg = int_val < 0;
                    let abs_u = int_val.unsigned_abs();
                    let mut q = abs_u / factor;
                    if (abs_u % factor).saturating_mul(2) >= factor {
                        q = q.saturating_add(1);
                    }
                    let rounded_u = q.checked_mul(factor).ok_or_else(|| {
                        dql_err!(ErrorCode::NumericOverflow, "fn::round", "numeric overflow")
                    })?;
                    let signed = i128::try_from(rounded_u)
                        .map(|u| if neg { -u } else { u })
                        .map_err(|_| {
                            dql_err!(ErrorCode::NumericOverflow, "fn::round", "numeric overflow")
                        })?;
                    return Ok(ScalarValue::Decimal(signed, 0));
                }
            }
            let f = v
                .as_f64()
                .ok_or_else(|| dql_err!(ErrorCode::TypeError, "fn::round", "numeric expected"))?;
            let factor = 10_f64.powi(digits as i32);
            Ok(ScalarValue::Float64((f * factor).round() / factor))
        }
        "FLOOR" => {
            let Some(v) = args.first() else {
                return Err(dql_err!(
                    ErrorCode::ExecutionError,
                    "fn::floor",
                    "FLOOR requires 1 arg"
                ));
            };
            if v.is_null() {
                return Ok(ScalarValue::Null);
            }
            if let ScalarValue::Decimal(m, s) = v {
                if *s == 0 {
                    return Ok(ScalarValue::Decimal(*m, 0));
                }
                let f = crate::types::pow10_i128(*s).unwrap_or(1);
                return Ok(ScalarValue::Decimal(m.div_euclid(f), 0));
            }
            Ok(ScalarValue::Float64(
                v.as_f64()
                    .ok_or_else(|| dql_err!(ErrorCode::TypeError, "fn::floor", "numeric expected"))?
                    .floor(),
            ))
        }
        "CEIL" | "CEILING" => {
            let Some(v) = args.first() else {
                return Err(dql_err!(
                    ErrorCode::ExecutionError,
                    "fn::ceil",
                    "CEIL requires 1 arg"
                ));
            };
            if v.is_null() {
                return Ok(ScalarValue::Null);
            }
            if let ScalarValue::Decimal(m, s) = v {
                if *s == 0 {
                    return Ok(ScalarValue::Decimal(*m, 0));
                }
                let f = crate::types::pow10_i128(*s).unwrap_or(1);
                let q = m.div_euclid(f);
                let r = m.rem_euclid(f);
                let res = if r > 0 {
                    q.checked_add(1).ok_or_else(|| {
                        dql_err!(ErrorCode::NumericOverflow, "fn::ceil", "numeric overflow")
                    })?
                } else {
                    q
                };
                return Ok(ScalarValue::Decimal(res, 0));
            }
            Ok(ScalarValue::Float64(
                v.as_f64()
                    .ok_or_else(|| dql_err!(ErrorCode::TypeError, "fn::ceil", "numeric expected"))?
                    .ceil(),
            ))
        }
        "SQRT" => {
            let Some(v) = args.first() else {
                return Err(dql_err!(
                    ErrorCode::ExecutionError,
                    "fn::sqrt",
                    "SQRT requires 1 arg"
                ));
            };
            if v.is_null() {
                return Ok(ScalarValue::Null);
            }
            let x = v
                .as_f64()
                .ok_or_else(|| dql_err!(ErrorCode::TypeError, "fn::sqrt", "numeric expected"))?;
            if x < 0.0 {
                return Err(dql_err!(
                    ErrorCode::MathDomainError,
                    "fn::sqrt",
                    "cannot take square root of a negative number"
                ));
            }
            Ok(ScalarValue::Float64(x.sqrt()))
        }
        "POWER" | "POW" => {
            if args.len() < 2 {
                return Err(dql_err!(
                    ErrorCode::ExecutionError,
                    "fn::power",
                    "POWER requires 2 args"
                ));
            }
            if args[0].is_null() || args[1].is_null() {
                return Ok(ScalarValue::Null);
            }
            let a = args[0]
                .as_f64()
                .ok_or_else(|| dql_err!(ErrorCode::TypeError, "fn::power", "numeric expected"))?;
            let b = args[1]
                .as_f64()
                .ok_or_else(|| dql_err!(ErrorCode::TypeError, "fn::power", "numeric expected"))?;
            Ok(ScalarValue::Float64(a.powf(b)))
        }
        "LN" => {
            let v = args.first().ok_or_else(|| {
                dql_err!(ErrorCode::ExecutionError, "fn::ln", "LN requires 1 arg")
            })?;
            if v.is_null() {
                return Ok(ScalarValue::Null);
            }
            let x = v
                .as_f64()
                .ok_or_else(|| dql_err!(ErrorCode::TypeError, "fn::ln", "numeric expected"))?;
            if x <= 0.0 {
                return Err(dql_err!(
                    ErrorCode::MathDomainError,
                    "fn::ln",
                    "cannot take logarithm of zero or a negative number"
                ));
            }
            Ok(ScalarValue::Float64(x.ln()))
        }
        "LOG" => {
            if args.is_empty() || args.len() > 2 {
                return Err(dql_err!(
                    ErrorCode::ExecutionError,
                    "fn::log",
                    "LOG requires 1 or 2 args"
                ));
            }
            if args.iter().any(ScalarValue::is_null) {
                return Ok(ScalarValue::Null);
            }
            if args.len() == 1 {
                let x = args[0]
                    .as_f64()
                    .ok_or_else(|| dql_err!(ErrorCode::TypeError, "fn::log", "numeric expected"))?;
                if x <= 0.0 {
                    return Err(dql_err!(
                        ErrorCode::MathDomainError,
                        "fn::log",
                        "cannot take logarithm of zero or a negative number"
                    ));
                }
                Ok(ScalarValue::Float64(x.log10()))
            } else {
                let base = args[0]
                    .as_f64()
                    .ok_or_else(|| dql_err!(ErrorCode::TypeError, "fn::log", "numeric expected"))?;
                let x = args[1]
                    .as_f64()
                    .ok_or_else(|| dql_err!(ErrorCode::TypeError, "fn::log", "numeric expected"))?;
                if base <= 0.0 || base == 1.0 || x <= 0.0 {
                    return Err(dql_err!(
                        ErrorCode::MathDomainError,
                        "fn::log",
                        "cannot take logarithm with invalid base or non-positive argument"
                    ));
                }
                Ok(ScalarValue::Float64(x.log(base)))
            }
        }
        "EXP" => {
            let v = args.first().ok_or_else(|| {
                dql_err!(ErrorCode::ExecutionError, "fn::exp", "EXP requires 1 arg")
            })?;
            if v.is_null() {
                return Ok(ScalarValue::Null);
            }
            Ok(ScalarValue::Float64(v.as_f64().unwrap_or(0.0).exp()))
        }
        "EXTRACT" => {
            if args.len() < 2 {
                return Err(dql_err!(
                    ErrorCode::ExecutionError,
                    "fn::extract",
                    "EXTRACT requires 2 args"
                ));
            }
            if args[0].is_null() || args[1].is_null() {
                return Ok(ScalarValue::Null);
            }
            let field = args[0].to_string().to_ascii_uppercase();
            let us = match &args[1] {
                ScalarValue::Timestamp(t) => *t,
                ScalarValue::Date(d) => *d as i64 * 86_400_000_000,
                _ => {
                    return Err(dql_err!(
                        ErrorCode::TypeError,
                        "fn::extract",
                        "expected DATE or TIMESTAMP"
                    ));
                }
            };
            let secs = us.div_euclid(1_000_000);
            let days = secs.div_euclid(86_400) as i32;
            let rem = secs.rem_euclid(86_400);
            let (y, m, d) = civil_from_days(days);
            let val = match field.as_str() {
                "YEAR" => y as i64,
                "MONTH" => m as i64,
                "DAY" => d as i64,
                "HOUR" => rem / 3600,
                "MINUTE" => (rem % 3600) / 60,
                "SECOND" => rem % 60,
                "EPOCH" => secs,
                _ => {
                    return Err(dql_err!(
                        ErrorCode::Unsupported,
                        "fn::extract",
                        "unknown field {}",
                        field
                    ));
                }
            };
            Ok(ScalarValue::Int64(val))
        }
        "L2_DISTANCE" | "VECTOR_DISTANCE" => {
            if args.len() < 2 {
                return Err(dql_err!(
                    ErrorCode::ExecutionError,
                    "fn::l2_distance",
                    "requires 2 vector args"
                ));
            }
            vector_l2_distance(&args[0], &args[1])
        }
        "COSINE_DISTANCE" => {
            if args.len() < 2 {
                return Err(dql_err!(
                    ErrorCode::ExecutionError,
                    "fn::cosine_distance",
                    "requires 2 vector args"
                ));
            }
            vector_cosine_distance(&args[0], &args[1])
        }
        "COSINE_SIMILARITY" => {
            if args.len() < 2 {
                return Err(dql_err!(
                    ErrorCode::ExecutionError,
                    "fn::cosine_similarity",
                    "requires 2 vector args"
                ));
            }
            match vector_cosine_distance(&args[0], &args[1])? {
                ScalarValue::Float64(dist) => Ok(ScalarValue::Float64(1.0 - dist)),
                other => Ok(other),
            }
        }
        _ => Err(dql_err!(
            ErrorCode::Unsupported,
            "executor::function",
            "unsupported function {}",
            name
        )),
    }
}

fn vector_l2_distance(a: &ScalarValue, b: &ScalarValue) -> DqlResult<ScalarValue> {
    if a.is_null() || b.is_null() {
        return Ok(ScalarValue::Null);
    }
    let (ScalarValue::Vector(va), ScalarValue::Vector(vb)) = (a, b) else {
        return Err(dql_err!(
            ErrorCode::TypeError,
            "vector::l2",
            "expected VECTOR operands"
        ));
    };
    if va.len() != vb.len() {
        return Err(dql_err!(
            ErrorCode::TypeError,
            "vector::l2",
            "vector dimensions differ ({} vs {})",
            va.len(),
            vb.len()
        ));
    }
    let sum_sq: f64 = va
        .iter()
        .zip(vb.iter())
        .map(|(&x, &y)| {
            let d = x as f64 - y as f64;
            d * d
        })
        .sum();
    Ok(ScalarValue::Float64(sum_sq.sqrt()))
}

fn vector_cosine_distance(a: &ScalarValue, b: &ScalarValue) -> DqlResult<ScalarValue> {
    if a.is_null() || b.is_null() {
        return Ok(ScalarValue::Null);
    }
    let (ScalarValue::Vector(va), ScalarValue::Vector(vb)) = (a, b) else {
        return Err(dql_err!(
            ErrorCode::TypeError,
            "vector::cosine",
            "expected VECTOR operands"
        ));
    };
    if va.len() != vb.len() {
        return Err(dql_err!(
            ErrorCode::TypeError,
            "vector::cosine",
            "vector dimensions differ ({} vs {})",
            va.len(),
            vb.len()
        ));
    }
    let mut dot = 0.0_f64;
    let mut norm_a = 0.0_f64;
    let mut norm_b = 0.0_f64;
    for (&x, &y) in va.iter().zip(vb.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        norm_a += xf * xf;
        norm_b += yf * yf;
    }
    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom == 0.0 {
        return Ok(ScalarValue::Float64(1.0));
    }
    Ok(ScalarValue::Float64(1.0 - (dot / denom)))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LikeTok {
    AnySeq,
    AnyOne,
    Lit(char),
}

/// Linear-time O(N*M) iterative SQL LIKE / ILIKE matcher with PostgreSQL default `\` escape
/// (immune to exponential ReDoS backtracking!).
pub fn like_match(text: &str, pattern: &str, case_insensitive: bool) -> bool {
    like_match_with_escape(text, pattern, Some('\\'), case_insensitive)
}

/// Linear-time O(N*M) iterative SQL LIKE / ILIKE matcher supporting custom `ESCAPE` character.
pub fn like_match_with_escape(
    text: &str,
    pattern: &str,
    escape: Option<char>,
    case_insensitive: bool,
) -> bool {
    let t: Vec<char> = if case_insensitive {
        text.to_lowercase().chars().collect()
    } else {
        text.chars().collect()
    };
    let raw_p: Vec<char> = if case_insensitive {
        pattern.to_lowercase().chars().collect()
    } else {
        pattern.chars().collect()
    };
    let esc_folded = escape.map(|c| {
        if case_insensitive {
            c.to_lowercase().next().unwrap_or(c)
        } else {
            c
        }
    });

    let mut p = Vec::with_capacity(raw_p.len());
    let mut idx = 0;
    while idx < raw_p.len() {
        let ch = raw_p[idx];
        if esc_folded == Some(ch) && idx + 1 < raw_p.len() {
            p.push(LikeTok::Lit(raw_p[idx + 1]));
            idx += 2;
        } else if ch == '%' {
            p.push(LikeTok::AnySeq);
            idx += 1;
        } else if ch == '_' {
            p.push(LikeTok::AnyOne);
            idx += 1;
        } else {
            p.push(LikeTok::Lit(ch));
            idx += 1;
        }
    }

    let (mut ti, mut pi) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_ti = 0usize;

    while ti < t.len() {
        if pi < p.len() && (p[pi] == LikeTok::AnyOne || p[pi] == LikeTok::Lit(t[ti])) {
            ti += 1;
            pi += 1;
        } else if pi < p.len() && p[pi] == LikeTok::AnySeq {
            star_pi = Some(pi);
            star_ti = ti;
            pi += 1;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == LikeTok::AnySeq {
        pi += 1;
    }
    pi == p.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn like_match_is_linear_and_immune_to_redos() {
        // Old recursive matcher would hang forever on this pattern!
        let text = "a".repeat(60) + "b";
        let pat = "%a%a%a%a%a%a%a%a%a%a%c";
        assert!(!like_match(&text, pat, false));
        assert!(like_match("Hello World", "%world", true));
        assert!(!like_match("Hello World", "%world", false));
        assert!(like_match("abc", "a_c", false));
    }
}
