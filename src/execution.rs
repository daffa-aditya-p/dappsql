use std::{
    cmp::Ordering,
    collections::{BTreeMap, HashMap},
    time::{SystemTime, UNIX_EPOCH},
};

use crate::{
    dql_err,
    error::{DqlResult, ErrorCode},
    planner::{AggregateFunction, PhysicalPlan, TypedExpr},
    sql::ast::{BinaryOperator, ColumnRefExpr, Expr, InListSource, OrderItem, UnaryOperator},
    types::{Row, ScalarValue},
};

#[derive(Debug, Clone, PartialEq)]
pub struct Relation {
    pub column_names: Vec<String>,
    pub rows: Vec<Row>,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct ExecRow {
    pub values: BTreeMap<String, ScalarValue>,
}

#[derive(Debug, Clone, Default)]
pub struct ExecutionContext {
    pub relations: HashMap<u32, Relation>,
}

pub trait Operator {
    fn open(&mut self) -> DqlResult<()>;
    fn next(&mut self) -> DqlResult<Option<ExecRow>>;
    fn close(&mut self) -> DqlResult<()>;
}

pub struct SeqScanOperator {
    rows: Vec<ExecRow>,
    predicate: Option<Expr>,
    position: usize,
}

pub struct IndexScanOperator {
    rows: Vec<ExecRow>,
    predicate: Expr,
    position: usize,
}

pub struct IndexOnlyScanOperator {
    rows: Vec<ExecRow>,
    predicate: Expr,
    projected_cols: Vec<String>,
    position: usize,
}

pub struct FilterOperator {
    child: Box<dyn Operator>,
    predicate: Expr,
}

pub struct ProjectOperator {
    child: Box<dyn Operator>,
    expressions: Vec<TypedExpr>,
}

pub struct NestedLoopJoinOperator {
    left_rows: Vec<ExecRow>,
    right_rows: Vec<ExecRow>,
    condition: Option<Expr>,
    left_pos: usize,
    right_pos: usize,
}

pub struct HashJoinOperator {
    results: Vec<ExecRow>,
    position: usize,
}

pub struct SortOperator {
    rows: Vec<ExecRow>,
    position: usize,
}

pub struct HashAggregateOperator {
    rows: Vec<ExecRow>,
    position: usize,
}

pub struct LimitOperator {
    child: Box<dyn Operator>,
    remaining: usize,
    offset: usize,
    skipped: bool,
}

pub fn build_operator(
    plan: &PhysicalPlan,
    context: &ExecutionContext,
) -> DqlResult<Box<dyn Operator>> {
    match plan {
        PhysicalPlan::SeqScan {
            table_id,
            alias,
            predicate,
            ..
        } => {
            let relation = context.relations.get(table_id).ok_or_else(|| {
                dql_err!(
                    ErrorCode::ExecutionError,
                    "executor::seq_scan",
                    "unknown relation {}",
                    table_id
                )
            })?;
            let rows = materialize_relation(alias, relation);
            Ok(Box::new(SeqScanOperator {
                rows,
                predicate: predicate.as_ref().map(|typed| typed.expr.clone()),
                position: 0,
            }))
        }
        PhysicalPlan::IndexScan {
            table_id,
            alias,
            predicate,
            ..
        } => {
            let relation = context.relations.get(table_id).ok_or_else(|| {
                dql_err!(
                    ErrorCode::ExecutionError,
                    "executor::index_scan",
                    "unknown relation {}",
                    table_id
                )
            })?;
            let rows = materialize_relation(alias, relation);
            Ok(Box::new(IndexScanOperator {
                rows,
                predicate: predicate.expr.clone(),
                position: 0,
            }))
        }
        PhysicalPlan::Filter {
            input, predicate, ..
        } => Ok(Box::new(FilterOperator {
            child: build_operator(input, context)?,
            predicate: predicate.expr.clone(),
        })),
        PhysicalPlan::Project {
            input, expressions, ..
        } => Ok(Box::new(ProjectOperator {
            child: build_operator(input, context)?,
            expressions: expressions.clone(),
        })),
        PhysicalPlan::NestedLoopJoin {
            outer,
            inner,
            condition,
            ..
        } => {
            let mut left = build_operator(outer, context)?;
            let mut right = build_operator(inner, context)?;
            let left_rows = collect_rows(&mut *left)?;
            let right_rows = collect_rows(&mut *right)?;
            Ok(Box::new(NestedLoopJoinOperator {
                left_rows,
                right_rows,
                condition: condition.as_ref().map(|typed| typed.expr.clone()),
                left_pos: 0,
                right_pos: 0,
            }))
        }
        PhysicalPlan::HashJoin {
            build,
            probe,
            condition,
            ..
        } => {
            let mut build_op = build_operator(build, context)?;
            let mut probe_op = build_operator(probe, context)?;
            let build_rows = collect_rows(&mut *build_op)?;
            let probe_rows = collect_rows(&mut *probe_op)?;
            let results = execute_hash_join(build_rows, probe_rows, &condition.expr)?;
            Ok(Box::new(HashJoinOperator {
                results,
                position: 0,
            }))
        }
        PhysicalPlan::HashAggregate {
            input,
            group_keys,
            aggregates,
            ..
        } => {
            let mut child = build_operator(input, context)?;
            let rows = collect_rows(&mut *child)?;
            let aggregated = execute_hash_aggregate(rows, group_keys, aggregates)?;
            Ok(Box::new(HashAggregateOperator {
                rows: aggregated,
                position: 0,
            }))
        }
        PhysicalPlan::Sort { input, items, .. } => {
            let mut child = build_operator(input, context)?;
            let mut rows = collect_rows(&mut *child)?;
            rows.sort_by(|left, right| compare_rows(left, right, items).unwrap_or(Ordering::Equal));
            Ok(Box::new(SortOperator { rows, position: 0 }))
        }
        PhysicalPlan::Limit { input, clause, .. } => Ok(Box::new(LimitOperator {
            child: build_operator(input, context)?,
            remaining: clause.limit.unwrap_or(usize::MAX),
            offset: clause.offset,
            skipped: false,
        })),
    }
}

impl Operator for SeqScanOperator {
    fn open(&mut self) -> DqlResult<()> {
        self.position = 0;
        Ok(())
    }
    fn next(&mut self) -> DqlResult<Option<ExecRow>> {
        while let Some(row) = self.rows.get(self.position).cloned() {
            self.position += 1;
            if let Some(predicate) = &self.predicate {
                if !eval_bool(predicate, &row)? {
                    continue;
                }
            }
            return Ok(Some(row));
        }
        Ok(None)
    }
    fn close(&mut self) -> DqlResult<()> {
        Ok(())
    }
}

impl Operator for IndexScanOperator {
    fn open(&mut self) -> DqlResult<()> {
        self.position = 0;
        Ok(())
    }
    fn next(&mut self) -> DqlResult<Option<ExecRow>> {
        while let Some(row) = self.rows.get(self.position).cloned() {
            self.position += 1;
            if eval_bool(&self.predicate, &row)? {
                return Ok(Some(row));
            }
        }
        Ok(None)
    }
    fn close(&mut self) -> DqlResult<()> {
        Ok(())
    }
}

impl Operator for IndexOnlyScanOperator {
    fn open(&mut self) -> DqlResult<()> {
        self.position = 0;
        Ok(())
    }
    fn next(&mut self) -> DqlResult<Option<ExecRow>> {
        while let Some(row) = self.rows.get(self.position).cloned() {
            self.position += 1;
            if eval_bool(&self.predicate, &row)? {
                let mut projected = ExecRow::default();
                for column in &self.projected_cols {
                    if let Some(value) = row.values.get(column) {
                        projected.values.insert(column.clone(), value.clone());
                    }
                }
                return Ok(Some(projected));
            }
        }
        Ok(None)
    }
    fn close(&mut self) -> DqlResult<()> {
        Ok(())
    }
}

impl Operator for FilterOperator {
    fn open(&mut self) -> DqlResult<()> {
        self.child.open()
    }
    fn next(&mut self) -> DqlResult<Option<ExecRow>> {
        while let Some(row) = self.child.next()? {
            if eval_bool(&self.predicate, &row)? {
                return Ok(Some(row));
            }
        }
        Ok(None)
    }
    fn close(&mut self) -> DqlResult<()> {
        self.child.close()
    }
}

impl Operator for ProjectOperator {
    fn open(&mut self) -> DqlResult<()> {
        self.child.open()
    }
    fn next(&mut self) -> DqlResult<Option<ExecRow>> {
        if let Some(row) = self.child.next()? {
            let mut projected = ExecRow::default();
            for (idx, expr) in self.expressions.iter().enumerate() {
                projected
                    .values
                    .insert(format!("col_{}", idx + 1), eval_expr(&expr.expr, &row)?);
            }
            Ok(Some(projected))
        } else {
            Ok(None)
        }
    }
    fn close(&mut self) -> DqlResult<()> {
        self.child.close()
    }
}

impl Operator for NestedLoopJoinOperator {
    fn open(&mut self) -> DqlResult<()> {
        self.left_pos = 0;
        self.right_pos = 0;
        Ok(())
    }
    fn next(&mut self) -> DqlResult<Option<ExecRow>> {
        while self.left_pos < self.left_rows.len() {
            while self.right_pos < self.right_rows.len() {
                let joined = merge_rows(
                    &self.left_rows[self.left_pos],
                    &self.right_rows[self.right_pos],
                );
                self.right_pos += 1;
                if let Some(condition) = &self.condition {
                    if !eval_bool(condition, &joined)? {
                        continue;
                    }
                }
                return Ok(Some(joined));
            }
            self.left_pos += 1;
            self.right_pos = 0;
        }
        Ok(None)
    }
    fn close(&mut self) -> DqlResult<()> {
        Ok(())
    }
}

impl Operator for HashJoinOperator {
    fn open(&mut self) -> DqlResult<()> {
        self.position = 0;
        Ok(())
    }
    fn next(&mut self) -> DqlResult<Option<ExecRow>> {
        if let Some(row) = self.results.get(self.position).cloned() {
            self.position += 1;
            Ok(Some(row))
        } else {
            Ok(None)
        }
    }
    fn close(&mut self) -> DqlResult<()> {
        Ok(())
    }
}

impl Operator for SortOperator {
    fn open(&mut self) -> DqlResult<()> {
        self.position = 0;
        Ok(())
    }
    fn next(&mut self) -> DqlResult<Option<ExecRow>> {
        if let Some(row) = self.rows.get(self.position).cloned() {
            self.position += 1;
            Ok(Some(row))
        } else {
            Ok(None)
        }
    }
    fn close(&mut self) -> DqlResult<()> {
        Ok(())
    }
}

impl Operator for HashAggregateOperator {
    fn open(&mut self) -> DqlResult<()> {
        self.position = 0;
        Ok(())
    }
    fn next(&mut self) -> DqlResult<Option<ExecRow>> {
        if let Some(row) = self.rows.get(self.position).cloned() {
            self.position += 1;
            Ok(Some(row))
        } else {
            Ok(None)
        }
    }
    fn close(&mut self) -> DqlResult<()> {
        Ok(())
    }
}

impl Operator for LimitOperator {
    fn open(&mut self) -> DqlResult<()> {
        self.child.open()
    }
    fn next(&mut self) -> DqlResult<Option<ExecRow>> {
        if !self.skipped {
            for _ in 0..self.offset {
                if self.child.next()?.is_none() {
                    self.skipped = true;
                    return Ok(None);
                }
            }
            self.skipped = true;
        }
        if self.remaining == 0 {
            return Ok(None);
        }
        if let Some(row) = self.child.next()? {
            self.remaining = self.remaining.saturating_sub(1);
            Ok(Some(row))
        } else {
            Ok(None)
        }
    }
    fn close(&mut self) -> DqlResult<()> {
        self.child.close()
    }
}

fn collect_rows(operator: &mut dyn Operator) -> DqlResult<Vec<ExecRow>> {
    operator.open()?;
    let mut rows = Vec::new();
    while let Some(row) = operator.next()? {
        rows.push(row);
    }
    operator.close()?;
    Ok(rows)
}

fn materialize_relation(alias: &str, relation: &Relation) -> Vec<ExecRow> {
    relation
        .rows
        .iter()
        .map(|row| build_row(alias, &relation.column_names, row))
        .collect()
}

fn build_row(alias: &str, columns: &[String], row: &Row) -> ExecRow {
    let mut values = BTreeMap::new();
    for (column, value) in columns.iter().zip(row.iter()) {
        values.insert(format!("{}.{}", alias, column), value.clone());
        values
            .entry(column.clone())
            .or_insert_with(|| value.clone());
    }
    ExecRow { values }
}

fn merge_rows(left: &ExecRow, right: &ExecRow) -> ExecRow {
    let mut values = left.values.clone();
    for (key, value) in &right.values {
        values.insert(key.clone(), value.clone());
    }
    ExecRow { values }
}

fn eval_bool(expr: &Expr, row: &ExecRow) -> DqlResult<bool> {
    match eval_expr(expr, row)? {
        ScalarValue::Bool(value) => Ok(value),
        ScalarValue::Null => Ok(false),
        _ => Err(dql_err!(
            ErrorCode::ExecutionError,
            "executor::eval_bool",
            "expression is not boolean"
        )),
    }
}

pub fn eval_expr(expr: &Expr, row: &ExecRow) -> DqlResult<ScalarValue> {
    match expr {
        Expr::Literal(literal) => Ok(literal.value.clone()),
        Expr::ColumnRef(column) => eval_column(column, row),
        Expr::Unary(unary) => {
            let value = eval_expr(&unary.expr, row)?;
            match unary.op {
                UnaryOperator::Not => Ok(ScalarValue::Bool(!to_bool(&value)?)),
                UnaryOperator::Plus => Ok(value),
                UnaryOperator::Minus => negate(value),
            }
        }
        Expr::Binary(binary) => {
            let left = eval_expr(&binary.left, row)?;
            let right = eval_expr(&binary.right, row)?;
            eval_binary(binary.op, left, right)
        }
        Expr::FuncCall(call) => {
            let args = call
                .args
                .iter()
                .map(|arg| eval_expr(arg, row))
                .collect::<DqlResult<Vec<_>>>()?;
            eval_function(&call.name, &args)
        }
        Expr::Cast(cast) => cast_value(eval_expr(&cast.expr, row)?, &cast.data_type),
        Expr::Between(between) => {
            let value = eval_expr(&between.expr, row)?;
            let low = eval_expr(&between.low, row)?;
            let high = eval_expr(&between.high, row)?;
            let in_range = value.compare(&low)? != Ordering::Less
                && value.compare(&high)? != Ordering::Greater;
            Ok(ScalarValue::Bool(if between.negated {
                !in_range
            } else {
                in_range
            }))
        }
        Expr::InList(in_list) => {
            let needle = eval_expr(&in_list.expr, row)?;
            let found = match &in_list.source {
                InListSource::ExprList(values) => values
                    .iter()
                    .any(|candidate| eval_expr(candidate, row).ok().as_ref() == Some(&needle)),
                InListSource::Subquery(_) => {
                    return Err(dql_err!(
                        ErrorCode::Unsupported,
                        "executor::in_subquery",
                        "subquery execution not implemented"
                    ));
                }
            };
            Ok(ScalarValue::Bool(if in_list.negated {
                !found
            } else {
                found
            }))
        }
        Expr::Subquery(_) => Err(dql_err!(
            ErrorCode::Unsupported,
            "executor::subquery",
            "subquery execution not implemented"
        )),
    }
}

fn eval_column(column: &ColumnRefExpr, row: &ExecRow) -> DqlResult<ScalarValue> {
    if column.parts.len() == 1 {
        row.values.get(&column.parts[0]).cloned().ok_or_else(|| {
            dql_err!(
                ErrorCode::ExecutionError,
                "executor::column",
                "unknown column {}",
                column.parts[0]
            )
        })
    } else {
        let key = column.parts.join(".");
        row.values.get(&key).cloned().ok_or_else(|| {
            dql_err!(
                ErrorCode::ExecutionError,
                "executor::column",
                "unknown column {}",
                key
            )
        })
    }
}

fn negate(value: ScalarValue) -> DqlResult<ScalarValue> {
    match value {
        ScalarValue::Int8(v) => Ok(ScalarValue::Int8(v.checked_neg().ok_or_else(|| {
            dql_err!(
                ErrorCode::ExecutionError,
                "executor::negate",
                "int8 overflow"
            )
        })?)),
        ScalarValue::Int16(v) => Ok(ScalarValue::Int16(v.checked_neg().ok_or_else(|| {
            dql_err!(
                ErrorCode::ExecutionError,
                "executor::negate",
                "int16 overflow"
            )
        })?)),
        ScalarValue::Int32(v) => Ok(ScalarValue::Int32(v.checked_neg().ok_or_else(|| {
            dql_err!(
                ErrorCode::ExecutionError,
                "executor::negate",
                "int32 overflow"
            )
        })?)),
        ScalarValue::Int64(v) => Ok(ScalarValue::Int64(v.checked_neg().ok_or_else(|| {
            dql_err!(
                ErrorCode::ExecutionError,
                "executor::negate",
                "int64 overflow"
            )
        })?)),
        ScalarValue::Float32(v) => Ok(ScalarValue::Float32(-v)),
        ScalarValue::Float64(v) => Ok(ScalarValue::Float64(-v)),
        ScalarValue::Null => Ok(ScalarValue::Null),
        _ => Err(dql_err!(
            ErrorCode::ExecutionError,
            "executor::negate",
            "negation requires numeric input"
        )),
    }
}

fn eval_binary(
    op: BinaryOperator,
    left: ScalarValue,
    right: ScalarValue,
) -> DqlResult<ScalarValue> {
    if left.is_null() || right.is_null() {
        return Ok(match op {
            BinaryOperator::Is => ScalarValue::Bool(left.is_null() && right.is_null()),
            BinaryOperator::IsNot => ScalarValue::Bool(!(left.is_null() && right.is_null())),
            _ => ScalarValue::Null,
        });
    }
    match op {
        BinaryOperator::Add => numeric_binop(left, right, |a, b| a + b, |a, b| a + b),
        BinaryOperator::Sub => numeric_binop(left, right, |a, b| a - b, |a, b| a - b),
        BinaryOperator::Mul => numeric_binop(left, right, |a, b| a * b, |a, b| a * b),
        BinaryOperator::Div => numeric_binop(left, right, |a, b| a / b, |a, b| a / b),
        BinaryOperator::Mod => match (left, right) {
            (ScalarValue::Int64(a), ScalarValue::Int64(b)) => Ok(ScalarValue::Int64(a % b)),
            (ScalarValue::Int32(a), ScalarValue::Int32(b)) => Ok(ScalarValue::Int32(a % b)),
            _ => Err(dql_err!(
                ErrorCode::ExecutionError,
                "executor::mod",
                "modulo requires integer operands"
            )),
        },
        BinaryOperator::Concat => Ok(ScalarValue::Text(format!(
            "{}{}",
            to_string_value(&left),
            to_string_value(&right)
        ))),
        BinaryOperator::And => Ok(ScalarValue::Bool(to_bool(&left)? && to_bool(&right)?)),
        BinaryOperator::Or => Ok(ScalarValue::Bool(to_bool(&left)? || to_bool(&right)?)),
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
            &to_string_value(&left),
            &to_string_value(&right),
        ))),
        BinaryOperator::Is => Ok(ScalarValue::Bool(false)),
        BinaryOperator::IsNot => Ok(ScalarValue::Bool(true)),
    }
}

fn numeric_binop(
    left: ScalarValue,
    right: ScalarValue,
    int_op: impl Fn(i64, i64) -> i64,
    float_op: impl Fn(f64, f64) -> f64,
) -> DqlResult<ScalarValue> {
    match (left, right) {
        (ScalarValue::Int64(a), ScalarValue::Int64(b)) => Ok(ScalarValue::Int64(int_op(a, b))),
        (ScalarValue::Int32(a), ScalarValue::Int32(b)) => {
            Ok(ScalarValue::Int32(int_op(a as i64, b as i64) as i32))
        }
        (ScalarValue::Float64(a), ScalarValue::Float64(b)) => {
            Ok(ScalarValue::Float64(float_op(a, b)))
        }
        (ScalarValue::Float32(a), ScalarValue::Float32(b)) => {
            Ok(ScalarValue::Float32(float_op(a as f64, b as f64) as f32))
        }
        (ScalarValue::Int64(a), ScalarValue::Float64(b)) => {
            Ok(ScalarValue::Float64(float_op(a as f64, b)))
        }
        (ScalarValue::Float64(a), ScalarValue::Int64(b)) => {
            Ok(ScalarValue::Float64(float_op(a, b as f64)))
        }
        _ => Err(dql_err!(
            ErrorCode::ExecutionError,
            "executor::numeric_binop",
            "numeric operator requires numeric operands"
        )),
    }
}

fn eval_function(name: &str, args: &[ScalarValue]) -> DqlResult<ScalarValue> {
    match name.to_ascii_uppercase().as_str() {
        "LENGTH" => Ok(ScalarValue::Int64(to_string_value(&args[0]).len() as i64)),
        "UPPER" => Ok(ScalarValue::Text(
            to_string_value(&args[0]).to_ascii_uppercase(),
        )),
        "LOWER" => Ok(ScalarValue::Text(
            to_string_value(&args[0]).to_ascii_lowercase(),
        )),
        "TRIM" => Ok(ScalarValue::Text(
            to_string_value(&args[0]).trim().to_string(),
        )),
        "SUBSTR" => {
            let text = to_string_value(&args[0]);
            let start = match &args[1] {
                ScalarValue::Int64(v) => *v as usize,
                ScalarValue::Int32(v) => *v as usize,
                _ => 0,
            };
            let len = args
                .get(2)
                .map(|value| match value {
                    ScalarValue::Int64(v) => *v as usize,
                    ScalarValue::Int32(v) => *v as usize,
                    _ => text.len(),
                })
                .unwrap_or(text.len());
            Ok(ScalarValue::Text(
                text.chars().skip(start).take(len).collect(),
            ))
        }
        "NOW" => Ok(ScalarValue::Timestamp(
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_micros() as i64,
        )),
        "COUNT" => Ok(ScalarValue::Int64(1)),
        "SUM" | "AVG" | "MIN" | "MAX" => Ok(args.first().cloned().unwrap_or(ScalarValue::Null)),
        _ => Err(dql_err!(
            ErrorCode::Unsupported,
            "executor::function",
            "unsupported function {}",
            name
        )),
    }
}

fn cast_value(value: ScalarValue, target: &crate::types::DataType) -> DqlResult<ScalarValue> {
    Ok(match target {
        crate::types::DataType::Text => ScalarValue::Text(to_string_value(&value)),
        crate::types::DataType::Int64 => ScalarValue::Int64(match value {
            ScalarValue::Int64(v) => v,
            ScalarValue::Int32(v) => v as i64,
            ScalarValue::Text(v) => v.parse().map_err(|_| {
                dql_err!(
                    ErrorCode::ExecutionError,
                    "executor::cast",
                    "cannot cast text to int64"
                )
            })?,
            _ => {
                return Err(dql_err!(
                    ErrorCode::ExecutionError,
                    "executor::cast",
                    "unsupported cast"
                ));
            }
        }),
        crate::types::DataType::Float64 => ScalarValue::Float64(match value {
            ScalarValue::Float64(v) => v,
            ScalarValue::Float32(v) => v as f64,
            ScalarValue::Int64(v) => v as f64,
            ScalarValue::Text(v) => v.parse().map_err(|_| {
                dql_err!(
                    ErrorCode::ExecutionError,
                    "executor::cast",
                    "cannot cast text to float64"
                )
            })?,
            _ => {
                return Err(dql_err!(
                    ErrorCode::ExecutionError,
                    "executor::cast",
                    "unsupported cast"
                ));
            }
        }),
        _ => value,
    })
}

fn like_match(text: &str, pattern: &str) -> bool {
    like_match_inner(text.as_bytes(), pattern.as_bytes())
}

fn like_match_inner(text: &[u8], pattern: &[u8]) -> bool {
    if pattern.is_empty() {
        return text.is_empty();
    }
    match pattern[0] {
        b'%' => (0..=text.len()).any(|idx| like_match_inner(&text[idx..], &pattern[1..])),
        b'_' => !text.is_empty() && like_match_inner(&text[1..], &pattern[1..]),
        ch => !text.is_empty() && text[0] == ch && like_match_inner(&text[1..], &pattern[1..]),
    }
}

fn compare_rows(left: &ExecRow, right: &ExecRow, items: &[OrderItem]) -> DqlResult<Ordering> {
    for item in items {
        let left_value = eval_expr(&item.expr, left)?;
        let right_value = eval_expr(&item.expr, right)?;
        let ordering = left_value.compare(&right_value)?;
        if ordering != Ordering::Equal {
            return Ok(match item.direction {
                crate::sql::ast::SortDirection::Asc => ordering,
                crate::sql::ast::SortDirection::Desc => ordering.reverse(),
            });
        }
    }
    Ok(Ordering::Equal)
}

fn execute_hash_join(
    build_rows: Vec<ExecRow>,
    probe_rows: Vec<ExecRow>,
    condition: &Expr,
) -> DqlResult<Vec<ExecRow>> {
    let Some((build_key, probe_key)) = extract_join_keys(condition) else {
        return Err(dql_err!(
            ErrorCode::ExecutionError,
            "executor::hash_join",
            "hash join requires equality column references"
        ));
    };
    let mut hash: HashMap<String, Vec<ExecRow>> = HashMap::new();
    for row in build_rows {
        let key = to_string_value(&eval_column(&build_key, &row)?);
        hash.entry(key).or_default().push(row);
    }
    let mut out = Vec::new();
    for probe in probe_rows {
        let key = to_string_value(&eval_column(&probe_key, &probe)?);
        if let Some(matches) = hash.get(&key) {
            for build in matches {
                out.push(merge_rows(build, &probe));
            }
        }
    }
    Ok(out)
}

fn execute_hash_aggregate(
    rows: Vec<ExecRow>,
    group_keys: &[TypedExpr],
    aggregates: &[(AggregateFunction, TypedExpr)],
) -> DqlResult<Vec<ExecRow>> {
    let mut groups: HashMap<Vec<String>, Vec<ExecRow>> = HashMap::new();
    for row in rows {
        let key = group_keys
            .iter()
            .map(|expr| eval_expr(&expr.expr, &row).map(|value| to_string_value(&value)))
            .collect::<DqlResult<Vec<_>>>()?;
        groups.entry(key).or_default().push(row);
    }
    let mut out = Vec::new();
    for (key, rows) in groups {
        let mut result = ExecRow::default();
        for (idx, value) in key.into_iter().enumerate() {
            result
                .values
                .insert(format!("group_{}", idx + 1), ScalarValue::Text(value));
        }
        for (idx, (func, expr)) in aggregates.iter().enumerate() {
            result
                .values
                .insert(format!("agg_{}", idx + 1), aggregate(func, expr, &rows)?);
        }
        out.push(result);
    }
    Ok(out)
}

fn aggregate(
    func: &AggregateFunction,
    expr: &TypedExpr,
    rows: &[ExecRow],
) -> DqlResult<ScalarValue> {
    match func {
        AggregateFunction::Count => Ok(ScalarValue::Int64(rows.len() as i64)),
        AggregateFunction::Sum => {
            let mut total = 0.0_f64;
            for row in rows {
                total += match eval_expr(&expr.expr, row)? {
                    ScalarValue::Int64(v) => v as f64,
                    ScalarValue::Int32(v) => v as f64,
                    ScalarValue::Float64(v) => v,
                    ScalarValue::Float32(v) => v as f64,
                    ScalarValue::Null => 0.0,
                    _ => {
                        return Err(dql_err!(
                            ErrorCode::ExecutionError,
                            "executor::sum",
                            "SUM requires numeric input"
                        ));
                    }
                };
            }
            Ok(ScalarValue::Float64(total))
        }
        AggregateFunction::Avg => {
            let sum = aggregate(&AggregateFunction::Sum, expr, rows)?;
            if let ScalarValue::Float64(total) = sum {
                Ok(ScalarValue::Float64(total / rows.len().max(1) as f64))
            } else {
                Ok(ScalarValue::Null)
            }
        }
        AggregateFunction::Min => extremum(expr, rows, Ordering::Less),
        AggregateFunction::Max => extremum(expr, rows, Ordering::Greater),
    }
}

fn extremum(expr: &TypedExpr, rows: &[ExecRow], desired: Ordering) -> DqlResult<ScalarValue> {
    let mut best: Option<ScalarValue> = None;
    for row in rows {
        let value = eval_expr(&expr.expr, row)?;
        if best
            .as_ref()
            .map(|current| {
                value
                    .compare(current)
                    .map(|ord| ord == desired)
                    .unwrap_or(false)
            })
            .unwrap_or(true)
        {
            best = Some(value);
        }
    }
    Ok(best.unwrap_or(ScalarValue::Null))
}

fn extract_join_keys(expr: &Expr) -> Option<(ColumnRefExpr, ColumnRefExpr)> {
    match expr {
        Expr::Binary(binary) if binary.op == BinaryOperator::Eq => {
            match (&*binary.left, &*binary.right) {
                (Expr::ColumnRef(left), Expr::ColumnRef(right)) => {
                    Some((left.clone(), right.clone()))
                }
                _ => None,
            }
        }
        _ => None,
    }
}

fn to_bool(value: &ScalarValue) -> DqlResult<bool> {
    match value {
        ScalarValue::Bool(v) => Ok(*v),
        _ => Err(dql_err!(
            ErrorCode::ExecutionError,
            "executor::to_bool",
            "expected boolean"
        )),
    }
}

fn to_string_value(value: &ScalarValue) -> String {
    match value {
        ScalarValue::Text(v) => v.clone(),
        ScalarValue::Int8(v) => v.to_string(),
        ScalarValue::Int16(v) => v.to_string(),
        ScalarValue::Int32(v) => v.to_string(),
        ScalarValue::Int64(v) => v.to_string(),
        ScalarValue::Float32(v) => v.to_string(),
        ScalarValue::Float64(v) => v.to_string(),
        ScalarValue::Bool(v) => v.to_string(),
        ScalarValue::Null => "NULL".to_string(),
        ScalarValue::Bytes(v) => format!("{:?}", v),
        ScalarValue::Date(v) => v.to_string(),
        ScalarValue::Timestamp(v) => v.to_string(),
        ScalarValue::Uuid(v) => format!("{:x?}", v),
        ScalarValue::Vector(v) => format!("{:?}", v),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        catalog::{Catalog, ColumnSchema},
        planner::{RuleBasedPlanner, SemanticAnalyzer},
        sql::parser::parse_sql,
        types::DataType,
    };

    fn context() -> (Catalog, ExecutionContext) {
        let mut catalog = Catalog::bootstrap();
        let mut txn = catalog.begin();
        let users_id = txn
            .create_table(
                &catalog,
                "public",
                "users",
                vec![
                    ColumnSchema {
                        column_id: 1,
                        name: "id".to_string(),
                        data_type: DataType::Int32,
                        nullable: false,
                        default_value: None,
                        ordinal_pos: 1,
                        is_primary_key: true,
                        is_unique: true,
                    },
                    ColumnSchema {
                        column_id: 2,
                        name: "name".to_string(),
                        data_type: DataType::Text,
                        nullable: false,
                        default_value: None,
                        ordinal_pos: 2,
                        is_primary_key: false,
                        is_unique: false,
                    },
                ],
            )
            .unwrap();
        let orders_id = txn
            .create_table(
                &catalog,
                "public",
                "orders",
                vec![
                    ColumnSchema {
                        column_id: 1,
                        name: "id".to_string(),
                        data_type: DataType::Int32,
                        nullable: false,
                        default_value: None,
                        ordinal_pos: 1,
                        is_primary_key: true,
                        is_unique: true,
                    },
                    ColumnSchema {
                        column_id: 2,
                        name: "user_id".to_string(),
                        data_type: DataType::Int32,
                        nullable: false,
                        default_value: None,
                        ordinal_pos: 2,
                        is_primary_key: false,
                        is_unique: false,
                    },
                    ColumnSchema {
                        column_id: 3,
                        name: "total".to_string(),
                        data_type: DataType::Float64,
                        nullable: false,
                        default_value: None,
                        ordinal_pos: 3,
                        is_primary_key: false,
                        is_unique: false,
                    },
                ],
            )
            .unwrap();
        txn.update_row_count(users_id, 2);
        txn.update_row_count(orders_id, 3);
        catalog.commit(txn).unwrap();
        let mut context = ExecutionContext::default();
        context.relations.insert(
            users_id,
            Relation {
                column_names: vec!["id".to_string(), "name".to_string()],
                rows: vec![
                    vec![ScalarValue::Int32(1), ScalarValue::Text("Ada".to_string())],
                    vec![
                        ScalarValue::Int32(2),
                        ScalarValue::Text("Linus".to_string()),
                    ],
                ],
            },
        );
        context.relations.insert(
            orders_id,
            Relation {
                column_names: vec!["id".to_string(), "user_id".to_string(), "total".to_string()],
                rows: vec![
                    vec![
                        ScalarValue::Int32(10),
                        ScalarValue::Int32(1),
                        ScalarValue::Float64(50.0),
                    ],
                    vec![
                        ScalarValue::Int32(11),
                        ScalarValue::Int32(1),
                        ScalarValue::Float64(70.0),
                    ],
                    vec![
                        ScalarValue::Int32(12),
                        ScalarValue::Int32(2),
                        ScalarValue::Float64(5.0),
                    ],
                ],
            },
        );
        (catalog, context)
    }

    #[test]
    fn executes_join_filter_sort_limit_plan() {
        let (catalog, context) = context();
        let sql = "SELECT u.id, o.total FROM users u JOIN orders o ON u.id = o.user_id WHERE o.total > 10 ORDER BY o.total DESC LIMIT 2";
        let parsed = parse_sql(sql).unwrap();
        let logical = SemanticAnalyzer::new(&catalog)
            .analyze_statement(&parsed[0])
            .unwrap();
        let physical = RuleBasedPlanner::new(&catalog).plan(&logical).unwrap();
        let mut operator = build_operator(&physical, &context).unwrap();
        let rows = collect_rows(&mut *operator).unwrap();
        assert_eq!(rows.len(), 2);
    }
}
