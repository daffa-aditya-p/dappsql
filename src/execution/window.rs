use std::cmp::Ordering;

use crate::{
    checksum::FxHashMap,
    dql_err,
    error::{DqlResult, ErrorCode},
    execution::{
        ColumnVector, DataBatch, TableDataSource, chunk_rows, compare_sort_keys, eval_scalar_expr,
    },
    planner::{BoundWindowCall, OutputColumn, WindowFunction},
    types::{CompositeKey, DataType, Row, ScalarValue},
};

/// Executes one or more SQL Window Functions (`OVER (PARTITION BY ... ORDER BY ...)`).
///
/// Supports multiple window specifications with independent partitioning and ordering in a single
/// `SELECT` statement while preserving exact row alignment across all window output columns.
pub(crate) fn execute_window(
    batches: &[DataBatch],
    windows: &[BoundWindowCall],
    schema: &[OutputColumn],
    source: &dyn TableDataSource,
    batch_size: usize,
) -> DqlResult<Vec<DataBatch>> {
    // Materialize input rows into a single contiguous batch for O(1) random row indexing across partitions.
    let total_rows: usize = batches.iter().map(DataBatch::active_len).sum();
    let input_col_count = schema.len().saturating_sub(windows.len());
    if total_rows == 0 {
        return Ok(Vec::new());
    }

    let mut rows: Vec<Row> = Vec::with_capacity(total_rows);
    for batch in batches {
        if batch.is_empty() {
            continue;
        }
        match &batch.selection {
            None => {
                for r in 0..batch.num_rows {
                    rows.push(batch.get_row(r));
                }
            }
            Some(sel) => {
                for &idx in sel {
                    rows.push(batch.get_row(idx as usize));
                }
            }
        }
    }

    let input_schema = &schema[..input_col_count];
    let combined = DataBatch::from_rows(input_schema, &rows);

    let mut win_columns: Vec<Vec<ScalarValue>> = Vec::with_capacity(windows.len());
    for wcall in windows {
        let col_vals = eval_single_window(&combined, total_rows, wcall, source, batch_size)?;
        win_columns.push(col_vals);
    }

    // Assemble output columnar batches directly (avoiding extra row cloning where possible).
    let mut out_cols: Vec<ColumnVector> = combined.columns;
    for (wcall, vals) in windows.iter().zip(win_columns) {
        let mut col_vec = ColumnVector::with_capacity(&wcall.output_type, total_rows);
        for v in vals {
            col_vec.push_scalar(v);
        }
        out_cols.push(col_vec);
    }

    if total_rows <= batch_size {
        return Ok(vec![DataBatch {
            columns: out_cols,
            num_rows: total_rows,
            selection: None,
        }]);
    }

    // Re-chunk into `batch_size` slices for downstream vectorized operators.
    let full_batch = DataBatch {
        columns: out_cols,
        num_rows: total_rows,
        selection: None,
    };
    let all_rows = full_batch.to_rows();
    Ok(chunk_rows(schema, all_rows, batch_size))
}

fn eval_single_window(
    batch: &DataBatch,
    n: usize,
    wcall: &BoundWindowCall,
    source: &dyn TableDataSource,
    batch_size: usize,
) -> DqlResult<Vec<ScalarValue>> {
    // 1. Partition row indices `0..n` by `PARTITION BY` keys.
    let partitions: Vec<Vec<usize>> = if wcall.partition_by.is_empty() {
        vec![(0..n).collect()]
    } else {
        let mut groups: FxHashMap<CompositeKey, Vec<usize>> = FxHashMap::default();
        for r in 0..n {
            let mut key_parts = Vec::with_capacity(wcall.partition_by.len());
            for pe in &wcall.partition_by {
                key_parts.push(eval_scalar_expr(&pe.expr, batch, r, source, batch_size)?.to_key());
            }
            groups.entry(CompositeKey(key_parts)).or_default().push(r);
        }
        groups.into_values().collect()
    };

    // Pre-evaluate ORDER BY keys once per row if ordering is specified.
    let order_keys: Option<Vec<Vec<ScalarValue>>> = if wcall.order_by.is_empty() {
        None
    } else {
        let mut all_keys = Vec::with_capacity(n);
        for r in 0..n {
            let mut k = Vec::with_capacity(wcall.order_by.len());
            for item in &wcall.order_by {
                k.push(eval_scalar_expr(
                    &item.expr.expr,
                    batch,
                    r,
                    source,
                    batch_size,
                )?);
            }
            all_keys.push(k);
        }
        Some(all_keys)
    };

    let mut result = vec![ScalarValue::Null; n];

    // 2. Process each partition independently.
    for mut part in partitions {
        if let Some(ref keys) = order_keys {
            let mut cmp_err: Option<crate::error::DqlError> = None;
            part.sort_by(|&a, &b| {
                if cmp_err.is_some() {
                    return Ordering::Equal;
                }
                match compare_sort_keys(&keys[a], &keys[b], &wcall.order_by) {
                    Ok(ord) => ord,
                    Err(e) => {
                        cmp_err = Some(e);
                        Ordering::Equal
                    }
                }
            });
            if let Some(err) = cmp_err {
                return Err(err);
            }
        }

        let plen = part.len();
        match wcall.func {
            WindowFunction::RowNumber => {
                for (pos, &row_idx) in part.iter().enumerate() {
                    result[row_idx] = ScalarValue::Int64((pos + 1) as i64);
                }
            }
            WindowFunction::Rank => {
                let mut current_rank = 1i64;
                for (pos, &row_idx) in part.iter().enumerate() {
                    if pos > 0 {
                        let same_peer = match &order_keys {
                            Some(keys) => {
                                compare_sort_keys(
                                    &keys[part[pos - 1]],
                                    &keys[row_idx],
                                    &wcall.order_by,
                                )? == Ordering::Equal
                            }
                            None => true,
                        };
                        if !same_peer {
                            current_rank = (pos + 1) as i64;
                        }
                    }
                    result[row_idx] = ScalarValue::Int64(current_rank);
                }
            }
            WindowFunction::DenseRank => {
                let mut current_rank = 1i64;
                for (pos, &row_idx) in part.iter().enumerate() {
                    if pos > 0 {
                        let same_peer = match &order_keys {
                            Some(keys) => {
                                compare_sort_keys(
                                    &keys[part[pos - 1]],
                                    &keys[row_idx],
                                    &wcall.order_by,
                                )? == Ordering::Equal
                            }
                            None => true,
                        };
                        if !same_peer {
                            current_rank += 1;
                        }
                    }
                    result[row_idx] = ScalarValue::Int64(current_rank);
                }
            }
            WindowFunction::Ntile => {
                let buckets = if let Some(arg) = wcall.args.first() {
                    let v = eval_scalar_expr(&arg.expr, batch, part[0], source, batch_size)?;
                    let n_b = v.as_i64().unwrap_or(1);
                    if n_b <= 0 {
                        return Err(dql_err!(
                            ErrorCode::ExecutionError,
                            "window::ntile",
                            "NTILE argument must be positive"
                        ));
                    }
                    n_b as usize
                } else {
                    return Err(dql_err!(
                        ErrorCode::ExecutionError,
                        "window::ntile",
                        "NTILE requires 1 argument"
                    ));
                };
                let base_size = plen / buckets;
                let extra = plen % buckets;
                let mut bucket = 1usize;
                let mut count_in_bucket = 0usize;
                let mut limit_for_bucket = base_size + usize::from(bucket <= extra);
                for &row_idx in &part {
                    while count_in_bucket >= limit_for_bucket && bucket < buckets {
                        bucket += 1;
                        count_in_bucket = 0;
                        limit_for_bucket = base_size + usize::from(bucket <= extra);
                    }
                    result[row_idx] = ScalarValue::Int64(bucket as i64);
                    count_in_bucket += 1;
                }
            }
            WindowFunction::Lag | WindowFunction::Lead => {
                let expr_arg = wcall.args.first().ok_or_else(|| {
                    dql_err!(
                        ErrorCode::ExecutionError,
                        "window::lag_lead",
                        "LAG/LEAD requires at least 1 argument"
                    )
                })?;
                let offset = if let Some(off_arg) = wcall.args.get(1) {
                    eval_scalar_expr(&off_arg.expr, batch, part[0], source, batch_size)?
                        .as_i64()
                        .unwrap_or(1)
                        .max(0) as usize
                } else {
                    1
                };
                for (pos, &row_idx) in part.iter().enumerate() {
                    let target_pos = match wcall.func {
                        WindowFunction::Lag => pos.checked_sub(offset),
                        WindowFunction::Lead => {
                            let p = pos + offset;
                            (p < plen).then_some(p)
                        }
                        _ => unreachable!(),
                    };
                    let val = match target_pos {
                        Some(tp) => {
                            eval_scalar_expr(&expr_arg.expr, batch, part[tp], source, batch_size)?
                        }
                        None => match wcall.args.get(2) {
                            Some(def_arg) => {
                                eval_scalar_expr(&def_arg.expr, batch, row_idx, source, batch_size)?
                            }
                            None => ScalarValue::Null,
                        },
                    };
                    result[row_idx] = val;
                }
            }
            WindowFunction::FirstValue => {
                let expr_arg = wcall.args.first().ok_or_else(|| {
                    dql_err!(
                        ErrorCode::ExecutionError,
                        "window::first_value",
                        "FIRST_VALUE requires 1 argument"
                    )
                })?;
                let first_val =
                    eval_scalar_expr(&expr_arg.expr, batch, part[0], source, batch_size)?;
                for &row_idx in &part {
                    result[row_idx] = first_val.clone();
                }
            }
            WindowFunction::LastValue => {
                let expr_arg = wcall.args.first().ok_or_else(|| {
                    dql_err!(
                        ErrorCode::ExecutionError,
                        "window::last_value",
                        "LAST_VALUE requires 1 argument"
                    )
                })?;
                if let Some(keys) = &order_keys {
                    // With ORDER BY: default SQL frame is RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                    let mut pos = 0;
                    while pos < plen {
                        let mut end = pos + 1;
                        while end < plen
                            && compare_sort_keys(
                                &keys[part[pos]],
                                &keys[part[end]],
                                &wcall.order_by,
                            )? == Ordering::Equal
                        {
                            end += 1;
                        }
                        let last_val = eval_scalar_expr(
                            &expr_arg.expr,
                            batch,
                            part[end - 1],
                            source,
                            batch_size,
                        )?;
                        for &row_idx in &part[pos..end] {
                            result[row_idx] = last_val.clone();
                        }
                        pos = end;
                    }
                } else {
                    let last_val = eval_scalar_expr(
                        &expr_arg.expr,
                        batch,
                        part[plen - 1],
                        source,
                        batch_size,
                    )?;
                    for &row_idx in &part {
                        result[row_idx] = last_val.clone();
                    }
                }
            }
            WindowFunction::CountStar
            | WindowFunction::Count
            | WindowFunction::Sum
            | WindowFunction::Avg
            | WindowFunction::Min
            | WindowFunction::Max => {
                eval_aggregate_window(
                    batch,
                    &part,
                    wcall,
                    order_keys.as_deref(),
                    source,
                    batch_size,
                    &mut result,
                )?;
            }
        }
    }

    Ok(result)
}

struct WindowAggState {
    func: WindowFunction,
    is_float: bool,
    is_decimal: bool,
    count: i64,
    sum_i: i64,
    sum_f: f64,
    sum_d: (i128, u8),
    has_val: bool,
    best: Option<ScalarValue>,
}

impl WindowAggState {
    fn new(func: WindowFunction, output_type: &DataType) -> Self {
        Self {
            func,
            is_float: output_type.is_float(),
            is_decimal: output_type.is_decimal(),
            count: 0,
            sum_i: 0,
            sum_f: 0.0,
            sum_d: (0, 0),
            has_val: false,
            best: None,
        }
    }

    fn accumulate(
        &mut self,
        batch: &DataBatch,
        wcall: &BoundWindowCall,
        row_idx: usize,
        source: &dyn TableDataSource,
        batch_size: usize,
    ) -> DqlResult<()> {
        match self.func {
            WindowFunction::CountStar => {
                self.count += 1;
            }
            WindowFunction::Count => {
                let v = eval_scalar_expr(&wcall.args[0].expr, batch, row_idx, source, batch_size)?;
                if !v.is_null() {
                    self.count += 1;
                }
            }
            WindowFunction::Sum => {
                let v = eval_scalar_expr(&wcall.args[0].expr, batch, row_idx, source, batch_size)?;
                if !v.is_null() {
                    self.has_val = true;
                    if self.is_decimal {
                        let (m, s) = v.as_decimal().unwrap_or((0, 0));
                        self.sum_d = crate::types::decimal_add(self.sum_d.0, self.sum_d.1, m, s)?;
                    } else if self.is_float {
                        self.sum_f += v.as_f64().unwrap_or(0.0);
                    } else {
                        self.sum_i = self.sum_i.wrapping_add(v.as_i64().unwrap_or(0));
                    }
                }
            }
            WindowFunction::Avg => {
                let v = eval_scalar_expr(&wcall.args[0].expr, batch, row_idx, source, batch_size)?;
                if !v.is_null() {
                    self.count += 1;
                    if self.is_decimal {
                        let (m, s) = v.as_decimal().unwrap_or((0, 0));
                        self.sum_d = crate::types::decimal_add(self.sum_d.0, self.sum_d.1, m, s)?;
                    } else {
                        self.sum_f += v.as_f64().unwrap_or(0.0);
                    }
                }
            }
            WindowFunction::Min => {
                let v = eval_scalar_expr(&wcall.args[0].expr, batch, row_idx, source, batch_size)?;
                if !v.is_null() {
                    self.best = match self.best.take() {
                        None => Some(v),
                        Some(cur) => {
                            if v.total_cmp(&cur, false)? == Ordering::Less {
                                Some(v)
                            } else {
                                Some(cur)
                            }
                        }
                    };
                }
            }
            WindowFunction::Max => {
                let v = eval_scalar_expr(&wcall.args[0].expr, batch, row_idx, source, batch_size)?;
                if !v.is_null() {
                    self.best = match self.best.take() {
                        None => Some(v),
                        Some(cur) => {
                            if v.total_cmp(&cur, false)? == Ordering::Greater {
                                Some(v)
                            } else {
                                Some(cur)
                            }
                        }
                    };
                }
            }
            _ => unreachable!(),
        }
        Ok(())
    }

    fn finalize(&self) -> ScalarValue {
        match self.func {
            WindowFunction::CountStar | WindowFunction::Count => ScalarValue::Int64(self.count),
            WindowFunction::Sum => {
                if !self.has_val {
                    ScalarValue::Null
                } else if self.is_decimal {
                    ScalarValue::Decimal(self.sum_d.0, self.sum_d.1)
                } else if self.is_float {
                    ScalarValue::Float64(self.sum_f)
                } else {
                    ScalarValue::Int64(self.sum_i)
                }
            }
            WindowFunction::Avg => {
                if self.count == 0 {
                    ScalarValue::Null
                } else if self.is_decimal {
                    match crate::types::decimal_div(
                        self.sum_d.0,
                        self.sum_d.1,
                        self.count as i128,
                        0,
                    ) {
                        Ok((m, s)) => ScalarValue::Decimal(m, s),
                        Err(_) => ScalarValue::Null,
                    }
                } else {
                    ScalarValue::Float64(self.sum_f / self.count as f64)
                }
            }
            WindowFunction::Min | WindowFunction::Max => {
                self.best.clone().unwrap_or(ScalarValue::Null)
            }
            _ => ScalarValue::Null,
        }
    }
}

fn eval_aggregate_window(
    batch: &DataBatch,
    part: &[usize],
    wcall: &BoundWindowCall,
    order_keys: Option<&[Vec<ScalarValue>]>,
    source: &dyn TableDataSource,
    batch_size: usize,
    result: &mut [ScalarValue],
) -> DqlResult<()> {
    let mut state = WindowAggState::new(wcall.func, &wcall.output_type);

    match order_keys {
        // No ORDER BY -> entire partition aggregate!
        None => {
            for &row_idx in part {
                state.accumulate(batch, wcall, row_idx, source, batch_size)?;
            }
            let val = state.finalize();
            for &row_idx in part {
                result[row_idx] = val.clone();
            }
        }
        // With ORDER BY -> peer-aware running cumulative frame (`RANGE UNBOUNDED PRECEDING TO CURRENT ROW`)!
        Some(keys) => {
            let plen = part.len();
            let mut pos = 0;
            while pos < plen {
                let mut end = pos + 1;
                while end < plen
                    && compare_sort_keys(&keys[part[pos]], &keys[part[end]], &wcall.order_by)?
                        == Ordering::Equal
                {
                    end += 1;
                }
                for &row_idx in &part[pos..end] {
                    state.accumulate(batch, wcall, row_idx, source, batch_size)?;
                }
                let val = state.finalize();
                for &row_idx in &part[pos..end] {
                    result[row_idx] = val.clone();
                }
                pos = end;
            }
        }
    }
    Ok(())
}
