use std::ops::Bound;

use crate::{
    catalog::{Catalog, IndexSchema, TableSchema},
    dql_err,
    error::{DqlResult, ErrorCode},
    sql::ast::*,
    types::{CompositeKey, DataType, ScalarValue, SqlKey},
};

/// Bound expression where every column reference has been statically resolved to a positional
/// column index (`usize`) in the operator's input schema — zero runtime string lookups!
#[derive(Debug, Clone, PartialEq)]
pub enum BoundExpr {
    Column(usize),
    /// Reference to a column in an enclosing query scope (`depth = 0` is the immediate parent query).
    OuterColumn {
        depth: usize,
        col_idx: usize,
    },
    Literal(ScalarValue),
    Binary {
        left: Box<BoundExpr>,
        op: BinaryOperator,
        right: Box<BoundExpr>,
    },
    Unary {
        op: UnaryOperator,
        expr: Box<BoundExpr>,
    },
    FuncCall {
        name: String,
        distinct: bool,
        args: Vec<BoundExpr>,
    },
    Cast {
        expr: Box<BoundExpr>,
        data_type: DataType,
        max_len: Option<u32>,
    },
    Between {
        expr: Box<BoundExpr>,
        low: Box<BoundExpr>,
        high: Box<BoundExpr>,
        negated: bool,
    },
    InList {
        expr: Box<BoundExpr>,
        list: Vec<BoundExpr>,
        negated: bool,
    },
    InSubquery {
        expr: Box<BoundExpr>,
        subquery: Box<PhysicalPlan>,
        negated: bool,
    },
    ScalarSubquery(Box<PhysicalPlan>),
    Exists {
        subquery: Box<PhysicalPlan>,
        negated: bool,
    },
    Case {
        operand: Option<Box<BoundExpr>>,
        when_clauses: Vec<(BoundExpr, BoundExpr)>,
        else_clause: Option<Box<BoundExpr>>,
    },
    Wildcard,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TypedExpr {
    pub expr: BoundExpr,
    pub data_type: DataType,
    pub nullable: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AggregateFunction {
    CountStar,
    Count,
    Sum,
    Avg,
    Min,
    Max,
    StringAgg,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AggregateCall {
    pub func: AggregateFunction,
    pub distinct: bool,
    pub args: Vec<TypedExpr>,
    pub output_type: DataType,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowFunction {
    RowNumber,
    Rank,
    DenseRank,
    Ntile,
    Lag,
    Lead,
    FirstValue,
    LastValue,
    Sum,
    CountStar,
    Count,
    Avg,
    Min,
    Max,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BoundWindowCall {
    pub func: WindowFunction,
    pub args: Vec<TypedExpr>,
    pub partition_by: Vec<TypedExpr>,
    pub order_by: Vec<BoundOrderItem>,
    pub output_type: DataType,
    pub nullable: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutputColumn {
    pub table_alias: Option<String>,
    pub name: String,
    pub data_type: DataType,
    pub nullable: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BoundOrderItem {
    pub expr: TypedExpr,
    pub direction: SortDirection,
    pub nulls_first: bool,
}

/// B+Tree index search bounds synthesized by the Cost-Based Optimizer.
#[derive(Debug, Clone, PartialEq)]
pub enum IndexBounds {
    Exact(CompositeKey),
    Range {
        low: Bound<CompositeKey>,
        high: Bound<CompositeKey>,
    },
    InList(Vec<CompositeKey>),
}

#[derive(Debug, Clone, PartialEq)]
pub enum PhysicalPlan {
    Values {
        rows: Vec<Vec<TypedExpr>>,
        schema: Vec<OutputColumn>,
        estimated_rows: u64,
        cost: f64,
    },
    SeqScan {
        table_id: u32,
        table_name: String,
        alias: String,
        schema: Vec<OutputColumn>,
        /// Column ordinals needed from storage (projection pruning).
        projection: Vec<usize>,
        /// Pushed-down filter evaluated on the pruned scan batch.
        predicate: Option<TypedExpr>,
        estimated_rows: u64,
        cost: f64,
    },
    IndexScan {
        index_name: String,
        table_id: u32,
        table_name: String,
        alias: String,
        schema: Vec<OutputColumn>,
        projection: Vec<usize>,
        bounds: IndexBounds,
        /// Optional residual predicate not fully covered by index bounds.
        residual_predicate: Option<TypedExpr>,
        estimated_rows: u64,
        cost: f64,
    },
    CteScan {
        cte_name: String,
        alias: String,
        plan: Box<PhysicalPlan>,
        schema: Vec<OutputColumn>,
        estimated_rows: u64,
        cost: f64,
    },
    Filter {
        input: Box<PhysicalPlan>,
        predicate: TypedExpr,
        schema: Vec<OutputColumn>,
        estimated_rows: u64,
        cost: f64,
    },
    Project {
        input: Box<PhysicalPlan>,
        expressions: Vec<TypedExpr>,
        schema: Vec<OutputColumn>,
        estimated_rows: u64,
        cost: f64,
    },
    NestedLoopJoin {
        left: Box<PhysicalPlan>,
        right: Box<PhysicalPlan>,
        join_type: JoinType,
        condition: Option<TypedExpr>,
        early_limit: Option<usize>,
        schema: Vec<OutputColumn>,
        estimated_rows: u64,
        cost: f64,
        reason: String,
    },
    HashJoin {
        left: Box<PhysicalPlan>,
        right: Box<PhysicalPlan>,
        join_type: JoinType,
        /// Whether to hash the left side (`true`) or the right side (`false`) — never swaps output schema or keys!
        build_left: bool,
        left_keys: Vec<TypedExpr>,
        right_keys: Vec<TypedExpr>,
        residual_condition: Option<TypedExpr>,
        early_limit: Option<usize>,
        schema: Vec<OutputColumn>,
        estimated_rows: u64,
        cost: f64,
        reason: String,
    },
    HashAggregate {
        input: Box<PhysicalPlan>,
        group_keys: Vec<TypedExpr>,
        aggregates: Vec<AggregateCall>,
        /// Post-aggregate expressions evaluated over `[group_keys..., aggregates...]`.
        having: Option<TypedExpr>,
        schema: Vec<OutputColumn>,
        estimated_rows: u64,
        cost: f64,
    },
    Window {
        input: Box<PhysicalPlan>,
        windows: Vec<BoundWindowCall>,
        schema: Vec<OutputColumn>,
        estimated_rows: u64,
        cost: f64,
    },
    Distinct {
        input: Box<PhysicalPlan>,
        schema: Vec<OutputColumn>,
        estimated_rows: u64,
        cost: f64,
    },
    Sort {
        input: Box<PhysicalPlan>,
        items: Vec<BoundOrderItem>,
        schema: Vec<OutputColumn>,
        estimated_rows: u64,
        cost: f64,
    },
    /// Fused Sort + Limit using bounded O(N log K) heap instead of O(N log N) full sort.
    TopN {
        input: Box<PhysicalPlan>,
        items: Vec<BoundOrderItem>,
        limit: usize,
        offset: usize,
        schema: Vec<OutputColumn>,
        estimated_rows: u64,
        cost: f64,
    },
    Limit {
        input: Box<PhysicalPlan>,
        limit: Option<usize>,
        offset: usize,
        schema: Vec<OutputColumn>,
        estimated_rows: u64,
        cost: f64,
    },
    SetOp {
        op: SetOperator,
        left: Box<PhysicalPlan>,
        right: Box<PhysicalPlan>,
        schema: Vec<OutputColumn>,
        estimated_rows: u64,
        cost: f64,
    },
}

impl PhysicalPlan {
    pub fn schema(&self) -> &[OutputColumn] {
        match self {
            Self::Values { schema, .. }
            | Self::SeqScan { schema, .. }
            | Self::IndexScan { schema, .. }
            | Self::CteScan { schema, .. }
            | Self::Filter { schema, .. }
            | Self::Project { schema, .. }
            | Self::NestedLoopJoin { schema, .. }
            | Self::HashJoin { schema, .. }
            | Self::HashAggregate { schema, .. }
            | Self::Window { schema, .. }
            | Self::Distinct { schema, .. }
            | Self::Sort { schema, .. }
            | Self::TopN { schema, .. }
            | Self::Limit { schema, .. }
            | Self::SetOp { schema, .. } => schema,
        }
    }

    pub fn estimated_rows(&self) -> u64 {
        match self {
            Self::Values { estimated_rows, .. }
            | Self::SeqScan { estimated_rows, .. }
            | Self::IndexScan { estimated_rows, .. }
            | Self::CteScan { estimated_rows, .. }
            | Self::Filter { estimated_rows, .. }
            | Self::Project { estimated_rows, .. }
            | Self::NestedLoopJoin { estimated_rows, .. }
            | Self::HashJoin { estimated_rows, .. }
            | Self::HashAggregate { estimated_rows, .. }
            | Self::Window { estimated_rows, .. }
            | Self::Distinct { estimated_rows, .. }
            | Self::Sort { estimated_rows, .. }
            | Self::TopN { estimated_rows, .. }
            | Self::Limit { estimated_rows, .. }
            | Self::SetOp { estimated_rows, .. } => *estimated_rows,
        }
    }

    pub fn cost(&self) -> f64 {
        match self {
            Self::Values { cost, .. }
            | Self::SeqScan { cost, .. }
            | Self::IndexScan { cost, .. }
            | Self::CteScan { cost, .. }
            | Self::Filter { cost, .. }
            | Self::Project { cost, .. }
            | Self::NestedLoopJoin { cost, .. }
            | Self::HashJoin { cost, .. }
            | Self::HashAggregate { cost, .. }
            | Self::Window { cost, .. }
            | Self::Distinct { cost, .. }
            | Self::Sort { cost, .. }
            | Self::TopN { cost, .. }
            | Self::Limit { cost, .. }
            | Self::SetOp { cost, .. } => *cost,
        }
    }
}

/// Query Planner combining Semantic Binding, Constant Folding, Predicate Pushdown,
/// Projection Pruning, Cost-Based Index Selection, Hash/NestedLoop Join Planning,
/// Window Functions, and Top-N Fusion.
pub struct QueryPlanner<'a> {
    catalog: &'a Catalog,
    params: &'a [ScalarValue],
    ctes: Vec<(String, PhysicalPlan)>,
    outer_scopes: Vec<Vec<OutputColumn>>,
}

impl<'a> QueryPlanner<'a> {
    pub fn new(catalog: &'a Catalog) -> Self {
        Self {
            catalog,
            params: &[],
            ctes: Vec::new(),
            outer_scopes: Vec::new(),
        }
    }

    pub fn with_params(catalog: &'a Catalog, params: &'a [ScalarValue]) -> Self {
        Self {
            catalog,
            params,
            ctes: Vec::new(),
            outer_scopes: Vec::new(),
        }
    }

    fn plan_subquery(
        &mut self,
        sub: &SelectStmt,
        outer_schema: &[OutputColumn],
    ) -> DqlResult<PhysicalPlan> {
        self.outer_scopes.push(outer_schema.to_vec());
        let res = self.plan_select(sub);
        self.outer_scopes.pop();
        res
    }

    pub fn plan_select(&mut self, select: &SelectStmt) -> DqlResult<PhysicalPlan> {
        let saved_cte_len = self.ctes.len();
        for cte in &select.with {
            let mut cte_plan = self.plan_select(&cte.query)?;
            if !cte.columns.is_empty() {
                // Rename CTE output columns if explicit column list was supplied.
                if cte.columns.len() != cte_plan.schema().len() {
                    return Err(dql_err!(
                        ErrorCode::SchemaError,
                        "planner::cte",
                        "CTE {} column count mismatch",
                        cte.name
                    ));
                }
                cte_plan = rename_plan_columns(cte_plan, &cte.name, &cte.columns);
            }
            self.ctes.push((cte.name.to_ascii_lowercase(), cte_plan));
        }

        let plan = self
            .plan_select_core(select)
            .map(prune_projections)
            .map(push_limit_hints);
        self.ctes.truncate(saved_cte_len);
        plan
    }

    fn plan_select_core(&mut self, select: &SelectStmt) -> DqlResult<PhysicalPlan> {
        if select.from.is_none()
            && select.projection.iter().any(|item| {
                matches!(
                    item,
                    SelectItem::Wildcard | SelectItem::QualifiedWildcard(_)
                )
            })
        {
            return Err(dql_err!(
                ErrorCode::ParseError,
                "planner::select",
                "SELECT * with no tables specified is not valid"
            ));
        }

        // 1. Build FROM + JOIN tree
        let mut plan = if let Some(from) = &select.from {
            self.plan_from(from)?
        } else {
            PhysicalPlan::Values {
                rows: vec![Vec::new()],
                schema: Vec::new(),
                estimated_rows: 1,
                cost: 0.1,
            }
        };

        // 2. Apply WHERE with conjunctive splitting, constant folding & predicate pushdown!
        if let Some(where_clause) = &select.where_clause {
            let bound_pred = self.bind_expr(&where_clause.predicate, plan.schema())?;
            let folded = fold_constants(bound_pred);
            let conjuncts = split_conjuncts(folded);
            for pred in conjuncts {
                plan = self.push_or_attach_filter(plan, pred)?;
            }
        }

        // 3. Detect whether aggregation is required (explicit GROUP BY, HAVING, or any aggregate fn in SELECT/HAVING/ORDER BY).
        let has_agg = select.group_by.is_some()
            || select.having.is_some()
            || select.projection.iter().any(select_item_has_aggregate)
            || select
                .order_by
                .as_ref()
                .is_some_and(|o| o.items.iter().any(|it| expr_has_aggregate(&it.expr)));

        // 4. Build Projection / Aggregation / Having
        let mut proj_exprs: Vec<TypedExpr>;
        let mut proj_schema: Vec<OutputColumn>;

        if has_agg {
            let input_schema = plan.schema().to_vec();
            let group_ast = select
                .group_by
                .as_ref()
                .map(|g| g.expressions.as_slice())
                .unwrap_or(&[]);

            // Collect group keys
            let mut bound_group_keys = Vec::with_capacity(group_ast.len());
            for g in group_ast {
                let bound = self.bind_expr(g, &input_schema)?;
                bound_group_keys.push(fold_constants(bound));
            }

            // Extract all unique aggregate calls from projection, HAVING, and ORDER BY
            let mut agg_calls: Vec<AggregateCall> = Vec::new();
            let mut agg_ast_keys: Vec<Expr> = Vec::new();

            for item in &select.projection {
                if let SelectItem::Expr { expr, .. } = item {
                    self.collect_aggregates(
                        expr,
                        &input_schema,
                        &mut agg_ast_keys,
                        &mut agg_calls,
                    )?;
                }
            }
            if let Some(having) = &select.having {
                self.collect_aggregates(
                    &having.predicate,
                    &input_schema,
                    &mut agg_ast_keys,
                    &mut agg_calls,
                )?;
            }
            if let Some(order_by) = &select.order_by {
                for item in &order_by.items {
                    self.collect_aggregates(
                        &item.expr,
                        &input_schema,
                        &mut agg_ast_keys,
                        &mut agg_calls,
                    )?;
                }
            }

            // Output schema of HashAggregate is `[group_keys..., agg_calls...]`
            let mut agg_out_schema = Vec::with_capacity(bound_group_keys.len() + agg_calls.len());
            for (idx, (g_ast, g_bound)) in group_ast.iter().zip(&bound_group_keys).enumerate() {
                let (alias, name) = infer_expr_name(g_ast, idx);
                agg_out_schema.push(OutputColumn {
                    table_alias: alias,
                    name,
                    data_type: g_bound.data_type.clone(),
                    nullable: g_bound.nullable,
                });
            }
            for (idx, call) in agg_calls.iter().enumerate() {
                agg_out_schema.push(OutputColumn {
                    table_alias: None,
                    name: format!("__agg_{}", idx),
                    data_type: call.output_type.clone(),
                    nullable: call.func != AggregateFunction::CountStar
                        && call.func != AggregateFunction::Count,
                });
            }

            let bound_having = if let Some(having) = &select.having {
                let h = self.bind_post_agg_expr(
                    &having.predicate,
                    group_ast,
                    &agg_ast_keys,
                    &agg_out_schema,
                    &input_schema,
                )?;
                Some(fold_constants(h))
            } else {
                None
            };

            let in_rows = plan.estimated_rows();
            let est_groups = if bound_group_keys.is_empty() {
                1
            } else {
                (in_rows / 4).max(1)
            };
            let cost = plan.cost() + in_rows as f64 * 1.5;

            plan = PhysicalPlan::HashAggregate {
                input: Box::new(plan),
                group_keys: bound_group_keys,
                aggregates: agg_calls,
                having: bound_having,
                schema: agg_out_schema.clone(),
                estimated_rows: est_groups,
                cost,
            };

            // Optional post-aggregate Window functions (e.g., `RANK() OVER (ORDER BY SUM(amount) DESC)`).
            let mut win_ast_keys: Vec<Expr> = Vec::new();
            let mut win_calls: Vec<BoundWindowCall> = Vec::new();
            for item in &select.projection {
                if let SelectItem::Expr { expr, .. } = item {
                    self.collect_windows_post_agg(
                        expr,
                        group_ast,
                        &agg_ast_keys,
                        &agg_out_schema,
                        &input_schema,
                        &mut win_ast_keys,
                        &mut win_calls,
                    )?;
                }
            }
            if let Some(order_by) = &select.order_by {
                for item in &order_by.items {
                    self.collect_windows_post_agg(
                        &item.expr,
                        group_ast,
                        &agg_ast_keys,
                        &agg_out_schema,
                        &input_schema,
                        &mut win_ast_keys,
                        &mut win_calls,
                    )?;
                }
            }
            let agg_base_len = agg_out_schema.len();
            let mut post_agg_schema = agg_out_schema.clone();
            if !win_calls.is_empty() {
                for (wi, wcall) in win_calls.iter().enumerate() {
                    post_agg_schema.push(OutputColumn {
                        table_alias: None,
                        name: format!("__win_{}", wi),
                        data_type: wcall.output_type.clone(),
                        nullable: wcall.nullable,
                    });
                }
                let rows = plan.estimated_rows().max(1);
                let wcost = plan.cost() + rows as f64 * (rows as f64).log2().max(1.0);
                plan = PhysicalPlan::Window {
                    input: Box::new(plan),
                    windows: win_calls,
                    schema: post_agg_schema.clone(),
                    estimated_rows: rows,
                    cost: wcost,
                };
            }

            // Bind projection expressions against post-aggregate [+ window] schema.
            proj_exprs = Vec::new();
            proj_schema = Vec::new();
            for (idx, item) in select.projection.iter().enumerate() {
                match item {
                    SelectItem::Wildcard | SelectItem::QualifiedWildcard(_) => {
                        for (cidx, col) in agg_out_schema.iter().enumerate().take(group_ast.len()) {
                            proj_exprs.push(TypedExpr {
                                expr: BoundExpr::Column(cidx),
                                data_type: col.data_type.clone(),
                                nullable: col.nullable,
                            });
                            proj_schema.push(col.clone());
                        }
                    }
                    SelectItem::Expr { expr, alias } => {
                        let bound = fold_constants(self.bind_post_agg_with_windows(
                            expr,
                            group_ast,
                            &agg_ast_keys,
                            &agg_out_schema,
                            &input_schema,
                            &win_ast_keys,
                            agg_base_len,
                            &post_agg_schema,
                        )?);
                        let (tbl_alias, default_name) = infer_expr_name(expr, idx);
                        let col_name = alias.clone().unwrap_or(default_name);
                        proj_schema.push(OutputColumn {
                            table_alias: if alias.is_some() { None } else { tbl_alias },
                            name: col_name,
                            data_type: bound.data_type.clone(),
                            nullable: bound.nullable,
                        });
                        proj_exprs.push(bound);
                    }
                }
            }

            // Build post-aggregate ORDER BY (supports aliases, ordinal positions, aggregate & window exprs!)
            if let Some(order_by) = &select.order_by {
                let proj_count = proj_exprs.len();
                let mut extended_exprs = proj_exprs.clone();
                let mut extended_schema = proj_schema.clone();
                let mut bound_order = Vec::with_capacity(order_by.items.len());

                for item in &order_by.items {
                    let typed_order = self.bind_order_expr_post_agg(
                        &item.expr,
                        &proj_schema,
                        &proj_exprs,
                        group_ast,
                        &agg_ast_keys,
                        &agg_out_schema,
                        &input_schema,
                        &win_ast_keys,
                        agg_base_len,
                        &post_agg_schema,
                        &mut extended_exprs,
                        &mut extended_schema,
                    )?;
                    let nulls_first = item
                        .nulls_first
                        .unwrap_or(item.direction == SortDirection::Desc);
                    bound_order.push(BoundOrderItem {
                        expr: typed_order,
                        direction: item.direction,
                        nulls_first,
                    });
                }

                let rows = plan.estimated_rows();
                let cost = plan.cost() + rows as f64 * 0.2;
                plan = PhysicalPlan::Project {
                    input: Box::new(plan),
                    expressions: extended_exprs,
                    schema: extended_schema.clone(),
                    estimated_rows: rows,
                    cost,
                };

                if select.distinct && extended_schema.len() == proj_count {
                    plan = PhysicalPlan::Distinct {
                        schema: plan.schema().to_vec(),
                        estimated_rows: (plan.estimated_rows() / 2).max(1),
                        cost: plan.cost() + plan.estimated_rows() as f64,
                        input: Box::new(plan),
                    };
                }

                plan = wrap_sort_or_topn(plan, bound_order, select.limit.as_ref());

                if extended_schema.len() > proj_count {
                    // Strip hidden ORDER BY helper columns!
                    let strip_exprs: Vec<TypedExpr> = (0..proj_count)
                        .map(|i| TypedExpr {
                            expr: BoundExpr::Column(i),
                            data_type: proj_schema[i].data_type.clone(),
                            nullable: proj_schema[i].nullable,
                        })
                        .collect();
                    let rows = plan.estimated_rows();
                    let cost = plan.cost();
                    plan = PhysicalPlan::Project {
                        input: Box::new(plan),
                        expressions: strip_exprs,
                        schema: proj_schema,
                        estimated_rows: rows,
                        cost,
                    };
                }
                if select.set_op.is_some() {
                    plan = self.plan_set_op(plan, select.set_op.as_deref().unwrap())?;
                }
                return Ok(plan);
            } else {
                let rows = plan.estimated_rows();
                let cost = plan.cost() + rows as f64 * 0.2;
                plan = PhysicalPlan::Project {
                    input: Box::new(plan),
                    expressions: proj_exprs,
                    schema: proj_schema,
                    estimated_rows: rows,
                    cost,
                };
            }
        } else {
            // Non-aggregate SELECT path (with optional SQL Window Functions!)
            let input_schema = plan.schema().to_vec();
            let base_len = input_schema.len();

            let mut win_ast_keys: Vec<Expr> = Vec::new();
            let mut win_calls: Vec<BoundWindowCall> = Vec::new();
            for item in &select.projection {
                if let SelectItem::Expr { expr, .. } = item {
                    self.collect_windows(expr, &input_schema, &mut win_ast_keys, &mut win_calls)?;
                }
            }
            if let Some(order_by) = &select.order_by {
                for item in &order_by.items {
                    self.collect_windows(
                        &item.expr,
                        &input_schema,
                        &mut win_ast_keys,
                        &mut win_calls,
                    )?;
                }
            }

            let mut win_out_schema = input_schema.clone();
            if !win_calls.is_empty() {
                for (wi, wcall) in win_calls.iter().enumerate() {
                    win_out_schema.push(OutputColumn {
                        table_alias: None,
                        name: format!("__win_{}", wi),
                        data_type: wcall.output_type.clone(),
                        nullable: wcall.nullable,
                    });
                }
                let rows = plan.estimated_rows().max(1);
                let wcost = plan.cost() + rows as f64 * (rows as f64).log2().max(1.0);
                plan = PhysicalPlan::Window {
                    input: Box::new(plan),
                    windows: win_calls,
                    schema: win_out_schema.clone(),
                    estimated_rows: rows,
                    cost: wcost,
                };
            }

            proj_exprs = Vec::new();
            proj_schema = Vec::new();

            for (idx, item) in select.projection.iter().enumerate() {
                match item {
                    SelectItem::Wildcard => {
                        for (cidx, col) in input_schema.iter().enumerate() {
                            proj_exprs.push(TypedExpr {
                                expr: BoundExpr::Column(cidx),
                                data_type: col.data_type.clone(),
                                nullable: col.nullable,
                            });
                            proj_schema.push(col.clone());
                        }
                    }
                    SelectItem::QualifiedWildcard(qualifier) => {
                        let mut matched = false;
                        for (cidx, col) in input_schema.iter().enumerate() {
                            if col
                                .table_alias
                                .as_deref()
                                .is_some_and(|a| a.eq_ignore_ascii_case(qualifier))
                            {
                                matched = true;
                                proj_exprs.push(TypedExpr {
                                    expr: BoundExpr::Column(cidx),
                                    data_type: col.data_type.clone(),
                                    nullable: col.nullable,
                                });
                                proj_schema.push(col.clone());
                            }
                        }
                        if !matched {
                            return Err(dql_err!(
                                ErrorCode::NotFound,
                                "planner::wildcard",
                                "unknown table alias '{}' in {}.*",
                                qualifier,
                                qualifier
                            ));
                        }
                    }
                    SelectItem::Expr { expr, alias } => {
                        let bound = fold_constants(self.bind_expr_with_windows(
                            expr,
                            &input_schema,
                            &win_ast_keys,
                            base_len,
                            &win_out_schema,
                        )?);
                        let (tbl_alias, default_name) = infer_expr_name(expr, idx);
                        let col_name = alias.clone().unwrap_or(default_name);
                        proj_schema.push(OutputColumn {
                            table_alias: if alias.is_some() { None } else { tbl_alias },
                            name: col_name,
                            data_type: bound.data_type.clone(),
                            nullable: bound.nullable,
                        });
                        proj_exprs.push(bound);
                    }
                }
            }

            // Handle ORDER BY cleanly (supports sorting by output alias, positional index, window expr, OR non-projected input column!).
            if let Some(order_by) = &select.order_by
                && select.set_op.is_none()
            {
                let proj_count = proj_exprs.len();
                let mut extended_exprs = proj_exprs.clone();
                let mut extended_schema = proj_schema.clone();
                let mut bound_order = Vec::with_capacity(order_by.items.len());

                for item in &order_by.items {
                    let order_expr = self.bind_order_expr(
                        &item.expr,
                        &proj_schema,
                        &input_schema,
                        &win_ast_keys,
                        base_len,
                        &win_out_schema,
                        &mut extended_exprs,
                        &mut extended_schema,
                    )?;
                    let nulls_first = item
                        .nulls_first
                        .unwrap_or(item.direction == SortDirection::Desc);
                    bound_order.push(BoundOrderItem {
                        expr: order_expr,
                        direction: item.direction,
                        nulls_first,
                    });
                }

                let rows = plan.estimated_rows();
                let cost = plan.cost() + rows as f64 * 0.2;
                plan = PhysicalPlan::Project {
                    input: Box::new(plan),
                    expressions: extended_exprs,
                    schema: extended_schema.clone(),
                    estimated_rows: rows,
                    cost,
                };

                if select.distinct && extended_schema.len() == proj_count {
                    plan = PhysicalPlan::Distinct {
                        schema: plan.schema().to_vec(),
                        estimated_rows: (plan.estimated_rows() / 2).max(1),
                        cost: plan.cost() + plan.estimated_rows() as f64,
                        input: Box::new(plan),
                    };
                }

                plan = wrap_sort_or_topn(plan, bound_order, select.limit.as_ref());

                if extended_schema.len() > proj_count {
                    let strip_exprs: Vec<TypedExpr> = (0..proj_count)
                        .map(|i| TypedExpr {
                            expr: BoundExpr::Column(i),
                            data_type: proj_schema[i].data_type.clone(),
                            nullable: proj_schema[i].nullable,
                        })
                        .collect();
                    let rows = plan.estimated_rows();
                    let cost = plan.cost();
                    plan = PhysicalPlan::Project {
                        input: Box::new(plan),
                        expressions: strip_exprs,
                        schema: proj_schema,
                        estimated_rows: rows,
                        cost,
                    };
                }
                return Ok(plan);
            }

            let rows = plan.estimated_rows();
            let cost = plan.cost() + rows as f64 * 0.2;
            plan = PhysicalPlan::Project {
                input: Box::new(plan),
                expressions: proj_exprs,
                schema: proj_schema,
                estimated_rows: rows,
                cost,
            };
        }

        if select.distinct {
            plan = PhysicalPlan::Distinct {
                schema: plan.schema().to_vec(),
                estimated_rows: (plan.estimated_rows() / 2).max(1),
                cost: plan.cost() + plan.estimated_rows() as f64,
                input: Box::new(plan),
            };
        }

        // Set operations (UNION / INTERSECT / EXCEPT)
        if let Some(set_op) = &select.set_op {
            plan = self.plan_set_op(plan, set_op)?;
            if let Some(order_by) = &select.order_by {
                let out_schema = plan.schema().to_vec();
                let mut dummy_exprs = Vec::new();
                let mut dummy_schema = out_schema.clone();
                let mut bound_order = Vec::with_capacity(order_by.items.len());
                for item in &order_by.items {
                    let order_expr = self.bind_order_expr(
                        &item.expr,
                        &out_schema,
                        &out_schema,
                        &[],
                        out_schema.len(),
                        &out_schema,
                        &mut dummy_exprs,
                        &mut dummy_schema,
                    )?;
                    let nulls_first = item
                        .nulls_first
                        .unwrap_or(item.direction == SortDirection::Desc);
                    bound_order.push(BoundOrderItem {
                        expr: order_expr,
                        direction: item.direction,
                        nulls_first,
                    });
                }
                return Ok(wrap_sort_or_topn(plan, bound_order, select.limit.as_ref()));
            }
        }

        // Limit without Sort
        if let Some(limit) = &select.limit {
            let rows = limit
                .limit
                .map(|l| (l as u64).min(plan.estimated_rows()))
                .unwrap_or(plan.estimated_rows());
            plan = PhysicalPlan::Limit {
                schema: plan.schema().to_vec(),
                limit: limit.limit,
                offset: limit.offset,
                estimated_rows: rows,
                cost: plan.cost(),
                input: Box::new(plan),
            };
        }

        Ok(plan)
    }

    fn plan_set_op(&mut self, left: PhysicalPlan, set_op: &SetOpClause) -> DqlResult<PhysicalPlan> {
        let right = self.plan_select_core(&set_op.right)?;
        if left.schema().len() != right.schema().len() {
            return Err(dql_err!(
                ErrorCode::SchemaError,
                "planner::set_op",
                "set operation column count mismatch ({} vs {})",
                left.schema().len(),
                right.schema().len()
            ));
        }
        let schema = left.schema().to_vec();
        let estimated_rows = left.estimated_rows() + right.estimated_rows();
        let cost = left.cost() + right.cost() + estimated_rows as f64;
        Ok(PhysicalPlan::SetOp {
            op: set_op.op,
            left: Box::new(left),
            right: Box::new(right),
            schema,
            estimated_rows,
            cost,
        })
    }

    fn plan_from(&mut self, from: &FromClause) -> DqlResult<PhysicalPlan> {
        let mut plan = self.plan_table_factor(&from.base)?;
        for join in &from.joins {
            let right = self.plan_table_factor(&join.table)?;
            let left_len = plan.schema().len();
            let mut combined_schema = plan.schema().to_vec();
            combined_schema.extend(right.schema().iter().cloned());

            let bound_cond = if !join.using_columns.is_empty() {
                // Desugar `JOIN t USING (a, b)` into equality conjuncts between left and right columns!
                let mut combined: Option<TypedExpr> = None;
                for col_name in &join.using_columns {
                    let l_idx = plan
                        .schema()
                        .iter()
                        .position(|c| c.name.eq_ignore_ascii_case(col_name))
                        .ok_or_else(|| {
                            dql_err!(
                                ErrorCode::NotFound,
                                "planner::join_using",
                                "USING column {} not found in left side",
                                col_name
                            )
                        })?;
                    let r_idx = right
                        .schema()
                        .iter()
                        .position(|c| c.name.eq_ignore_ascii_case(col_name))
                        .ok_or_else(|| {
                            dql_err!(
                                ErrorCode::NotFound,
                                "planner::join_using",
                                "USING column {} not found in right side",
                                col_name
                            )
                        })?;
                    let eq = TypedExpr {
                        expr: BoundExpr::Binary {
                            left: Box::new(BoundExpr::Column(l_idx)),
                            op: BinaryOperator::Eq,
                            right: Box::new(BoundExpr::Column(left_len + r_idx)),
                        },
                        data_type: DataType::Bool,
                        nullable: true,
                    };
                    combined = Some(match combined {
                        None => eq,
                        Some(prev) => TypedExpr {
                            expr: BoundExpr::Binary {
                                left: Box::new(prev.expr),
                                op: BinaryOperator::And,
                                right: Box::new(eq.expr),
                            },
                            data_type: DataType::Bool,
                            nullable: true,
                        },
                    });
                }
                combined
            } else if let Some(cond) = &join.condition {
                Some(fold_constants(self.bind_expr(cond, &combined_schema)?))
            } else {
                None
            };

            plan = self.plan_join(plan, right, join.join_type, bound_cond, combined_schema)?;
        }
        Ok(plan)
    }

    fn plan_table_factor(&mut self, factor: &TableFactor) -> DqlResult<PhysicalPlan> {
        match factor {
            TableFactor::Derived { query, alias } => {
                let sub = self.plan_select(query)?;
                let mut schema = sub.schema().to_vec();
                for col in &mut schema {
                    col.table_alias = Some(alias.clone());
                }
                let rows = sub.estimated_rows();
                let cost = sub.cost();
                Ok(PhysicalPlan::CteScan {
                    cte_name: alias.clone(),
                    alias: alias.clone(),
                    plan: Box::new(sub),
                    schema,
                    estimated_rows: rows,
                    cost,
                })
            }
            TableFactor::Table { name, alias } => {
                // Check CTEs first for single-part names!
                if name.parts.len() == 1 {
                    let lower = name.parts[0].to_ascii_lowercase();
                    if let Some((_, cte_plan)) = self.ctes.iter().rev().find(|(n, _)| *n == lower) {
                        let out_alias = alias.clone().unwrap_or_else(|| name.parts[0].clone());
                        let mut schema = cte_plan.schema().to_vec();
                        for col in &mut schema {
                            col.table_alias = Some(out_alias.clone());
                        }
                        let rows = cte_plan.estimated_rows();
                        let cost = cte_plan.cost();
                        return Ok(PhysicalPlan::CteScan {
                            cte_name: name.parts[0].clone(),
                            alias: out_alias,
                            plan: Box::new(cte_plan.clone()),
                            schema,
                            estimated_rows: rows,
                            cost,
                        });
                    }
                }
                let (schema_name, table_name) = name.schema_and_name();
                let table = self
                    .catalog
                    .lookup_table(&schema_name, &table_name)
                    .ok_or_else(|| {
                        dql_err!(
                            ErrorCode::UndefinedTable,
                            "planner::lookup_table",
                            "relation \"{}.{}\" does not exist",
                            schema_name,
                            table_name
                        )
                    })?;
                let out_alias = alias.clone().unwrap_or_else(|| table.name.clone());
                let schema: Vec<OutputColumn> = table
                    .columns
                    .iter()
                    .map(|c| OutputColumn {
                        table_alias: Some(out_alias.clone()),
                        name: c.name.clone(),
                        data_type: c.data_type.clone(),
                        nullable: c.nullable,
                    })
                    .collect();
                let projection: Vec<usize> = (0..table.columns.len()).collect();
                let rows = table.row_count_estimate.max(1);
                let cost = rows as f64;
                Ok(PhysicalPlan::SeqScan {
                    table_id: table.table_id,
                    table_name: table.name.clone(),
                    alias: out_alias,
                    schema,
                    projection,
                    predicate: None,
                    estimated_rows: rows,
                    cost,
                })
            }
        }
    }

    fn plan_join(
        &self,
        mut left: PhysicalPlan,
        mut right: PhysicalPlan,
        join_type: JoinType,
        condition: Option<TypedExpr>,
        mut combined_schema: Vec<OutputColumn>,
    ) -> DqlResult<PhysicalPlan> {
        let left_len = left.schema().len();
        // Adjust nullability for outer joins.
        match join_type {
            JoinType::Left => {
                for col in &mut combined_schema[left_len..] {
                    col.nullable = true;
                }
            }
            JoinType::Right => {
                for col in &mut combined_schema[..left_len] {
                    col.nullable = true;
                }
            }
            JoinType::Full => {
                for col in &mut combined_schema {
                    col.nullable = true;
                }
            }
            _ => {}
        }

        if let Some(cond) = condition {
            let conjuncts = split_conjuncts(cond);
            let mut left_keys = Vec::new();
            let mut right_keys = Vec::new();
            let mut left_push = Vec::new();
            let mut right_push = Vec::new();
            let mut residuals = Vec::new();

            for part in conjuncts {
                if let Some((lk, rk)) = extract_equi_join_pair(&part, left_len) {
                    left_keys.push(lk);
                    right_keys.push(rk);
                    continue;
                }
                // T10: Push single-side ON conjuncts down to base scans (enables B+Tree IndexScan
                // and drastically shrinks hash-join build tables!) while preserving OUTER JOIN semantics:
                //   INNER/CROSS: safe to push both left-only and right-only ON predicates
                //   LEFT JOIN:   safe to push right-only ON predicates (never discard unmatched left rows)
                //   RIGHT JOIN:  safe to push left-only ON predicates (never discard unmatched right rows)
                //   FULL JOIN:   keep in residuals
                let refs = collect_column_refs(&part.expr);
                let all_left = !refs.is_empty() && refs.iter().all(|&c| c < left_len);
                let all_right = !refs.is_empty() && refs.iter().all(|&c| c >= left_len);
                if all_left
                    && matches!(
                        join_type,
                        JoinType::Inner | JoinType::Cross | JoinType::Right
                    )
                {
                    left_push.push(part);
                } else if all_right
                    && matches!(
                        join_type,
                        JoinType::Inner | JoinType::Cross | JoinType::Left
                    )
                {
                    right_push.push(shift_typed_expr(&part, -(left_len as isize)));
                } else {
                    residuals.push(part);
                }
            }

            for pred in left_push {
                left = self.push_or_attach_filter(left, pred)?;
            }
            for pred in right_push {
                right = self.push_or_attach_filter(right, pred)?;
            }

            let left_rows = left.estimated_rows().max(1);
            let right_rows = right.estimated_rows().max(1);
            let est_rows = match join_type {
                JoinType::Cross => left_rows.saturating_mul(right_rows),
                _ => ((left_rows.saturating_mul(right_rows)) / 10).max(1),
            };

            if !left_keys.is_empty() && join_type != JoinType::Cross {
                // Build hash table on smaller side — without swapping output schema or key vectors!
                let build_left = left_rows <= right_rows;
                let cost = left.cost() + right.cost() + (left_rows + right_rows) as f64 * 1.2;
                let residual_condition = combine_conjuncts(residuals);
                return Ok(PhysicalPlan::HashJoin {
                    left: Box::new(left),
                    right: Box::new(right),
                    join_type,
                    build_left,
                    left_keys,
                    right_keys,
                    residual_condition,
                    early_limit: None,
                    schema: combined_schema,
                    estimated_rows: est_rows,
                    cost,
                    reason: format!(
                        "equi-join using hash table built on {} side",
                        if build_left { "left" } else { "right" }
                    ),
                });
            }

            let residual_condition = combine_conjuncts(residuals);
            let cost = left.cost() + right.cost() + (left_rows as f64 * right_rows as f64);
            return Ok(PhysicalPlan::NestedLoopJoin {
                left: Box::new(left),
                right: Box::new(right),
                join_type,
                condition: residual_condition,
                early_limit: None,
                schema: combined_schema,
                estimated_rows: est_rows,
                cost,
                reason: "non-equi join condition".to_string(),
            });
        }

        let left_rows = left.estimated_rows().max(1);
        let right_rows = right.estimated_rows().max(1);
        let est_rows = match join_type {
            JoinType::Cross => left_rows.saturating_mul(right_rows),
            _ => ((left_rows.saturating_mul(right_rows)) / 10).max(1),
        };
        let cost = left.cost() + right.cost() + (left_rows as f64 * right_rows as f64);
        Ok(PhysicalPlan::NestedLoopJoin {
            left: Box::new(left),
            right: Box::new(right),
            join_type,
            condition: None,
            early_limit: None,
            schema: combined_schema,
            estimated_rows: est_rows,
            cost,
            reason: "cross join".to_string(),
        })
    }

    /// Push filter predicates down to base scans (even through INNER/LEFT joins) and convert
    /// eligible scans into cost-based `IndexScan`s using real catalog index metadata!
    fn push_or_attach_filter(
        &self,
        plan: PhysicalPlan,
        predicate: TypedExpr,
    ) -> DqlResult<PhysicalPlan> {
        match plan {
            PhysicalPlan::SeqScan {
                table_id,
                table_name,
                alias,
                schema,
                projection,
                predicate: existing_pred,
                estimated_rows,
                cost,
            } => {
                let merged = merge_predicates(existing_pred, predicate);
                // Check if a B+Tree index on this table makes an IndexScan cheaper than SeqScan!
                if let Some(table) = self.catalog.lookup_table_by_id(table_id)
                    && let Some((index, bounds, residual, selectivity)) =
                        self.try_match_index(table, &merged)
                {
                    let base_rows = table.row_count_estimate.max(1);
                    let idx_rows = ((base_rows as f64 * selectivity).ceil() as u64).max(1);
                    // Cost model: B+Tree lookup O(log N) + random heap fetches vs sequential scan.
                    let idx_cost =
                        (base_rows as f64).log2().max(1.0) * 2.0 + (idx_rows as f64) * 1.5;
                    let seq_cost = base_rows as f64;
                    if idx_cost <= seq_cost || base_rows <= 64 {
                        return Ok(PhysicalPlan::IndexScan {
                            index_name: index.name.clone(),
                            table_id,
                            table_name,
                            alias,
                            schema,
                            projection,
                            bounds,
                            residual_predicate: residual,
                            estimated_rows: idx_rows,
                            cost: idx_cost,
                        });
                    }
                }
                let new_rows = (estimated_rows / 2).max(1);
                Ok(PhysicalPlan::SeqScan {
                    table_id,
                    table_name,
                    alias,
                    schema,
                    projection,
                    predicate: Some(merged),
                    estimated_rows: new_rows,
                    cost,
                })
            }
            PhysicalPlan::IndexScan {
                index_name,
                table_id,
                table_name,
                alias,
                schema,
                projection,
                bounds,
                residual_predicate,
                estimated_rows,
                cost,
            } => {
                let merged = merge_predicates(residual_predicate, predicate);
                Ok(PhysicalPlan::IndexScan {
                    index_name,
                    table_id,
                    table_name,
                    alias,
                    schema,
                    projection,
                    bounds,
                    residual_predicate: Some(merged),
                    estimated_rows: (estimated_rows / 2).max(1),
                    cost,
                })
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
                estimated_rows,
                cost,
                reason,
            } => {
                let left_len = left.schema().len();
                let refs = collect_column_refs(&predicate.expr);
                let all_left = !refs.is_empty() && refs.iter().all(|&c| c < left_len);
                let all_right = !refs.is_empty() && refs.iter().all(|&c| c >= left_len);

                // Pushdown into left side is valid for INNER and LEFT joins.
                if all_left && matches!(join_type, JoinType::Inner | JoinType::Left) {
                    let new_left = self.push_or_attach_filter(*left, predicate)?;
                    let new_build_left = new_left.estimated_rows() <= right.estimated_rows();
                    let new_cost = new_left.cost() + right.cost() + estimated_rows as f64;
                    return Ok(PhysicalPlan::HashJoin {
                        left: Box::new(new_left),
                        right,
                        join_type,
                        build_left: new_build_left,
                        left_keys,
                        right_keys,
                        residual_condition,
                        early_limit,
                        schema,
                        estimated_rows: (estimated_rows / 2).max(1),
                        cost: new_cost,
                        reason,
                    });
                }
                // Pushdown into right side is valid for INNER and RIGHT joins (must shift column indices by -left_len!).
                if all_right && matches!(join_type, JoinType::Inner | JoinType::Right) {
                    let shifted = shift_typed_expr(&predicate, -(left_len as isize));
                    let new_right = self.push_or_attach_filter(*right, shifted)?;
                    let new_build_left = left.estimated_rows() <= new_right.estimated_rows();
                    let new_cost = left.cost() + new_right.cost() + estimated_rows as f64;
                    return Ok(PhysicalPlan::HashJoin {
                        left,
                        right: Box::new(new_right),
                        join_type,
                        build_left: new_build_left,
                        left_keys,
                        right_keys,
                        residual_condition,
                        early_limit,
                        schema,
                        estimated_rows: (estimated_rows / 2).max(1),
                        cost: new_cost,
                        reason,
                    });
                }

                let rows = (estimated_rows / 2).max(1);
                Ok(PhysicalPlan::Filter {
                    schema: schema.clone(),
                    estimated_rows: rows,
                    cost: cost + rows as f64,
                    predicate,
                    input: Box::new(PhysicalPlan::HashJoin {
                        left,
                        right,
                        join_type,
                        build_left,
                        left_keys,
                        right_keys,
                        residual_condition,
                        early_limit,
                        schema,
                        estimated_rows,
                        cost,
                        reason,
                    }),
                })
            }
            PhysicalPlan::NestedLoopJoin {
                left,
                right,
                join_type,
                condition,
                early_limit,
                schema,
                estimated_rows,
                cost,
                reason,
            } => {
                let left_len = left.schema().len();
                let refs = collect_column_refs(&predicate.expr);
                let all_left = !refs.is_empty() && refs.iter().all(|&c| c < left_len);
                let all_right = !refs.is_empty() && refs.iter().all(|&c| c >= left_len);

                if all_left
                    && matches!(
                        join_type,
                        JoinType::Inner | JoinType::Cross | JoinType::Left
                    )
                {
                    let new_left = self.push_or_attach_filter(*left, predicate)?;
                    let est = new_left
                        .estimated_rows()
                        .max(1)
                        .saturating_mul(right.estimated_rows().max(1));
                    let new_cost = new_left.cost() + right.cost() + est as f64;
                    return Ok(PhysicalPlan::NestedLoopJoin {
                        left: Box::new(new_left),
                        right,
                        join_type,
                        condition,
                        early_limit,
                        schema,
                        estimated_rows: est,
                        cost: new_cost,
                        reason,
                    });
                }
                if all_right
                    && matches!(
                        join_type,
                        JoinType::Inner | JoinType::Cross | JoinType::Right
                    )
                {
                    let shifted = shift_typed_expr(&predicate, -(left_len as isize));
                    let new_right = self.push_or_attach_filter(*right, shifted)?;
                    let est = left
                        .estimated_rows()
                        .max(1)
                        .saturating_mul(new_right.estimated_rows().max(1));
                    let new_cost = left.cost() + new_right.cost() + est as f64;
                    return Ok(PhysicalPlan::NestedLoopJoin {
                        left,
                        right: Box::new(new_right),
                        join_type,
                        condition,
                        early_limit,
                        schema,
                        estimated_rows: est,
                        cost: new_cost,
                        reason,
                    });
                }
                // Cross-side WHERE predicate on INNER/CROSS join:
                // Upgrade to HashJoin if equi-join, otherwise fold directly into NLJ condition
                // so streaming aggregation / early-limit can evaluate it in O(1) memory!
                if matches!(join_type, JoinType::Inner | JoinType::Cross) {
                    if let Some((lk, rk)) = extract_equi_join_pair(&predicate, left_len) {
                        let left_rows = left.estimated_rows().max(1);
                        let right_rows = right.estimated_rows().max(1);
                        let build_left = left_rows <= right_rows;
                        let est = ((left_rows.saturating_mul(right_rows)) / 10).max(1);
                        let hj_cost =
                            left.cost() + right.cost() + (left_rows + right_rows) as f64 * 1.2;
                        return Ok(PhysicalPlan::HashJoin {
                            left,
                            right,
                            join_type: JoinType::Inner,
                            build_left,
                            left_keys: vec![lk],
                            right_keys: vec![rk],
                            residual_condition: condition,
                            early_limit,
                            schema,
                            estimated_rows: est,
                            cost: hj_cost,
                            reason: format!(
                                "equi-join promoted from WHERE (build={})",
                                if build_left { "left" } else { "right" }
                            ),
                        });
                    }
                    let merged = merge_predicates(condition, predicate);
                    return Ok(PhysicalPlan::NestedLoopJoin {
                        left,
                        right,
                        join_type: JoinType::Inner,
                        condition: Some(merged),
                        early_limit,
                        schema,
                        estimated_rows: (estimated_rows / 4).max(1),
                        cost,
                        reason: "non-equi join with pushed WHERE predicate".to_string(),
                    });
                }

                let rows = (estimated_rows / 2).max(1);
                Ok(PhysicalPlan::Filter {
                    schema: schema.clone(),
                    estimated_rows: rows,
                    cost: cost + rows as f64,
                    predicate,
                    input: Box::new(PhysicalPlan::NestedLoopJoin {
                        left,
                        right,
                        join_type,
                        condition,
                        early_limit,
                        schema,
                        estimated_rows,
                        cost,
                        reason,
                    }),
                })
            }
            other => {
                let schema = other.schema().to_vec();
                let rows = (other.estimated_rows() / 2).max(1);
                let cost = other.cost() + other.estimated_rows() as f64 * 0.25;
                Ok(PhysicalPlan::Filter {
                    input: Box::new(other),
                    predicate,
                    schema,
                    estimated_rows: rows,
                    cost,
                })
            }
        }
    }

    /// Match a pushed-down scan predicate against ALL real indexes defined on `table` in the catalog.
    /// Supports exact equality (`col = lit`), range (`col > a AND col <= b`), `BETWEEN`, and `IN (...)`!
    fn try_match_index<'b>(
        &self,
        table: &TableSchema,
        predicate: &TypedExpr,
    ) -> Option<(&'b IndexSchema, IndexBounds, Option<TypedExpr>, f64)>
    where
        'a: 'b,
    {
        let indexes = self.catalog.indexes_for_table(table.table_id);
        if indexes.is_empty() {
            return None;
        }
        let conjuncts = split_conjuncts(predicate.clone());

        // Prefer single-column exact equality on a unique/primary index first, then range/IN.
        let mut best: Option<(&'b IndexSchema, IndexBounds, Option<TypedExpr>, f64)> = None;

        for index in indexes {
            if index.column_ids.is_empty() {
                continue;
            }
            // Match single-column index or leading column of composite index.
            let first_col_id = index.column_ids[0];
            let (col_ordinal, col_schema) = table.column_by_id(first_col_id)?;
            let is_single_col_index = index.column_ids.len() == 1;

            // Check composite exact match if multi-column index!
            if !is_single_col_index {
                let mut eq_values: Vec<Option<SqlKey>> = vec![None; index.column_ids.len()];
                let mut used = vec![false; conjuncts.len()];
                for (ci, conj) in conjuncts.iter().enumerate() {
                    if let Some((ord, BinaryOperator::Eq, lit)) = extract_col_lit_cmp(&conj.expr) {
                        for (pos, &cid) in index.column_ids.iter().enumerate() {
                            if eq_values[pos].is_none()
                                && table.column_by_id(cid).is_some_and(|(o, _)| o == ord)
                                && let Some(casted) =
                                    lossless_cast_for_index(&lit, &table.columns[ord].data_type)
                            {
                                eq_values[pos] = Some(casted.to_key());
                                used[ci] = true;
                            }
                        }
                    }
                }
                if eq_values.iter().all(|v| v.is_some()) {
                    let key = CompositeKey(eq_values.into_iter().map(Option::unwrap).collect());
                    let residual_parts: Vec<TypedExpr> = conjuncts
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| !used[*i])
                        .map(|(_, c)| c.clone())
                        .collect();
                    let sel = if index.is_unique { 0.001 } else { 0.02 };
                    return Some((
                        index,
                        IndexBounds::Exact(key),
                        combine_conjuncts(residual_parts),
                        sel,
                    ));
                }
                continue;
            }

            // Single-column index matching: Exact, IN-list, or Range/BETWEEN.
            // Track consumed conjuncts independently per candidate strategy so unchosen
            // strategies' predicates are NEVER dropped from the residual filter.
            let mut low: Bound<CompositeKey> = Bound::Unbounded;
            let mut high: Bound<CompositeKey> = Bound::Unbounded;
            let mut range_used = vec![false; conjuncts.len()];
            let mut exact: Option<(usize, CompositeKey)> = None;
            let mut in_keys: Option<(usize, Vec<CompositeKey>)> = None;

            for (ci, conj) in conjuncts.iter().enumerate() {
                if let Some((ord, op, lit)) = extract_col_lit_cmp(&conj.expr) {
                    if ord == col_ordinal
                        && let Some(casted) = lossless_cast_for_index(&lit, &col_schema.data_type)
                    {
                        let ck = CompositeKey::single(casted.to_key());
                        match op {
                            BinaryOperator::Eq => {
                                if exact.is_none() {
                                    exact = Some((ci, ck));
                                }
                            }
                            BinaryOperator::Gt => {
                                low = tighten_low(low, Bound::Excluded(ck));
                                range_used[ci] = true;
                            }
                            BinaryOperator::Gte => {
                                low = tighten_low(low, Bound::Included(ck));
                                range_used[ci] = true;
                            }
                            BinaryOperator::Lt => {
                                high = tighten_high(high, Bound::Excluded(ck));
                                range_used[ci] = true;
                            }
                            BinaryOperator::Lte => {
                                high = tighten_high(high, Bound::Included(ck));
                                range_used[ci] = true;
                            }
                            _ => {}
                        }
                    }
                } else if let BoundExpr::Between {
                    expr,
                    low: low_e,
                    high: high_e,
                    negated: false,
                } = &conj.expr
                {
                    if let (BoundExpr::Column(ord), BoundExpr::Literal(lv), BoundExpr::Literal(hv)) =
                        (expr.as_ref(), low_e.as_ref(), high_e.as_ref())
                        && *ord == col_ordinal
                        && let (Some(cl), Some(ch)) = (
                            lossless_cast_for_index(lv, &col_schema.data_type),
                            lossless_cast_for_index(hv, &col_schema.data_type),
                        )
                    {
                        low = tighten_low(low, Bound::Included(CompositeKey::single(cl.to_key())));
                        high =
                            tighten_high(high, Bound::Included(CompositeKey::single(ch.to_key())));
                        range_used[ci] = true;
                    }
                } else if let BoundExpr::InList {
                    expr,
                    list,
                    negated: false,
                } = &conj.expr
                    && in_keys.is_none()
                    && let BoundExpr::Column(ord) = expr.as_ref()
                    && *ord == col_ordinal
                {
                    let mut keys = Vec::with_capacity(list.len());
                    let mut all_usable = true;
                    for item in list {
                        if let BoundExpr::Literal(v) = item {
                            if v.is_null() {
                                continue;
                            }
                            if let Some(c) = lossless_cast_for_index(v, &col_schema.data_type) {
                                keys.push(CompositeKey::single(c.to_key()));
                            } else {
                                all_usable = false;
                                break;
                            }
                        } else {
                            all_usable = false;
                            break;
                        }
                    }
                    if all_usable && !keys.is_empty() {
                        in_keys = Some((ci, keys));
                    }
                }
            }

            let candidate = if let Some((used_ci, ck)) = exact {
                let residual_parts: Vec<TypedExpr> = conjuncts
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i != used_ci)
                    .map(|(_, c)| c.clone())
                    .collect();
                let sel = if index.is_unique { 0.001 } else { 0.03 };
                Some((
                    index,
                    IndexBounds::Exact(ck),
                    combine_conjuncts(residual_parts),
                    sel,
                ))
            } else if let Some((used_ci, keys)) = in_keys {
                let residual_parts: Vec<TypedExpr> = conjuncts
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i != used_ci)
                    .map(|(_, c)| c.clone())
                    .collect();
                let sel = (keys.len() as f64 * 0.01).min(0.25);
                Some((
                    index,
                    IndexBounds::InList(keys),
                    combine_conjuncts(residual_parts),
                    sel,
                ))
            } else if !matches!(low, Bound::Unbounded) || !matches!(high, Bound::Unbounded) {
                let both_bounded =
                    !matches!(low, Bound::Unbounded) && !matches!(high, Bound::Unbounded);
                // SqlKey::Null sorts last (type_rank 255). Cap open upper bounds below Null so
                // predicates like `WHERE a > 7` never include NULL entries from the B+Tree tail.
                let capped_high = match high {
                    Bound::Unbounded => Bound::Excluded(CompositeKey::single(SqlKey::Null)),
                    other => other,
                };
                let residual_parts: Vec<TypedExpr> = conjuncts
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| !range_used[*i])
                    .map(|(_, c)| c.clone())
                    .collect();
                let sel = if both_bounded { 0.10 } else { 0.20 };
                Some((
                    index,
                    IndexBounds::Range {
                        low,
                        high: capped_high,
                    },
                    combine_conjuncts(residual_parts),
                    sel,
                ))
            } else {
                None
            };

            if let Some(cand) = candidate
                && best.as_ref().is_none_or(|b| cand.3 < b.3)
            {
                best = Some(cand);
            }
        }

        best
    }

    pub fn bind_expr(&mut self, expr: &Expr, schema: &[OutputColumn]) -> DqlResult<TypedExpr> {
        match expr {
            Expr::Wildcard => Ok(TypedExpr {
                expr: BoundExpr::Wildcard,
                data_type: DataType::Int64,
                nullable: false,
            }),
            Expr::Default => Err(dql_err!(
                ErrorCode::PlannerError,
                "planner::default",
                "DEFAULT is only valid in INSERT VALUES"
            )),
            Expr::Parameter(idx) => {
                let val = self
                    .params
                    .get(idx.saturating_sub(1))
                    .cloned()
                    .ok_or_else(|| {
                        dql_err!(
                            ErrorCode::PlannerError,
                            "planner::param",
                            "missing bind parameter ${}",
                            idx
                        )
                    })?;
                Ok(TypedExpr {
                    data_type: val.data_type().unwrap_or(DataType::Text),
                    nullable: val.is_null(),
                    expr: BoundExpr::Literal(val),
                })
            }
            Expr::Literal(lit) => Ok(TypedExpr {
                expr: BoundExpr::Literal(lit.value.clone()),
                data_type: lit.value.data_type().unwrap_or(DataType::Text),
                nullable: lit.value.is_null(),
            }),
            Expr::ColumnRef(col_ref) => match resolve_column(schema, &col_ref.parts) {
                Ok((idx, col)) => Ok(TypedExpr {
                    expr: BoundExpr::Column(idx),
                    data_type: col.data_type.clone(),
                    nullable: col.nullable,
                }),
                Err(inner_err) if inner_err.error_code == ErrorCode::NotFound => {
                    for (depth, outer_schema) in self.outer_scopes.iter().rev().enumerate() {
                        match resolve_column(outer_schema, &col_ref.parts) {
                            Ok((col_idx, col)) => {
                                return Ok(TypedExpr {
                                    expr: BoundExpr::OuterColumn { depth, col_idx },
                                    data_type: col.data_type.clone(),
                                    nullable: col.nullable,
                                });
                            }
                            Err(e) if e.error_code == ErrorCode::NotFound => continue,
                            Err(e) => return Err(e),
                        }
                    }
                    Err(inner_err)
                }
                Err(err) => Err(err),
            },
            Expr::Unary(unary) => {
                let inner = self.bind_expr(&unary.expr, schema)?;
                let data_type = match unary.op {
                    UnaryOperator::Not => DataType::Bool,
                    UnaryOperator::Plus | UnaryOperator::Minus => {
                        if !inner.data_type.is_numeric() {
                            return Err(dql_err!(
                                ErrorCode::TypeError,
                                "planner::unary",
                                "unary +/- requires numeric operand, got {:?}",
                                inner.data_type
                            ));
                        }
                        inner.data_type.clone()
                    }
                };
                Ok(TypedExpr {
                    expr: BoundExpr::Unary {
                        op: unary.op,
                        expr: Box::new(inner.expr),
                    },
                    data_type,
                    nullable: inner.nullable,
                })
            }
            Expr::Binary(bin) => {
                let mut left = self.bind_expr(&bin.left, schema)?;
                let mut right = self.bind_expr(&bin.right, schema)?;
                // T6: Coerce untyped string literals to the peer column/expression type in comparisons
                // (PostgreSQL-compatible: e.g. `WHERE d = '2024-01-31'`, `WHERE id = '1'`).
                if matches!(
                    bin.op,
                    BinaryOperator::Eq
                        | BinaryOperator::NotEq
                        | BinaryOperator::Lt
                        | BinaryOperator::Lte
                        | BinaryOperator::Gt
                        | BinaryOperator::Gte
                ) {
                    if is_text_literal(&right) && left.data_type != DataType::Text {
                        right = coerce_text_literal(right, &left.data_type)?;
                    } else if is_text_literal(&left) && right.data_type != DataType::Text {
                        left = coerce_text_literal(left, &right.data_type)?;
                    }
                }
                let data_type = match bin.op {
                    BinaryOperator::Add
                    | BinaryOperator::Sub
                    | BinaryOperator::Mul
                    | BinaryOperator::Div
                    | BinaryOperator::Mod => {
                        DataType::promote_numeric(&left.data_type, &right.data_type)
                    }
                    BinaryOperator::Concat => DataType::Text,
                    BinaryOperator::L2Distance | BinaryOperator::CosineDistance => {
                        DataType::Float64
                    }
                    BinaryOperator::And
                    | BinaryOperator::Or
                    | BinaryOperator::Eq
                    | BinaryOperator::NotEq
                    | BinaryOperator::Lt
                    | BinaryOperator::Lte
                    | BinaryOperator::Gt
                    | BinaryOperator::Gte
                    | BinaryOperator::Like
                    | BinaryOperator::ILike
                    | BinaryOperator::Is
                    | BinaryOperator::IsNot => DataType::Bool,
                };
                Ok(TypedExpr {
                    expr: BoundExpr::Binary {
                        left: Box::new(left.expr),
                        op: bin.op,
                        right: Box::new(right.expr),
                    },
                    data_type,
                    nullable: left.nullable || right.nullable,
                })
            }
            Expr::FuncCall(call) => {
                let name = call.name.to_ascii_uppercase();
                let mut bound_args = Vec::with_capacity(call.args.len());
                for arg in &call.args {
                    bound_args.push(self.bind_expr(arg, schema)?);
                }
                let data_type = infer_func_return_type(&name, &bound_args)?;
                Ok(TypedExpr {
                    expr: BoundExpr::FuncCall {
                        name,
                        distinct: call.distinct,
                        args: bound_args.into_iter().map(|a| a.expr).collect(),
                    },
                    data_type,
                    nullable: true,
                })
            }
            Expr::Cast(cast) => {
                let inner = self.bind_expr(&cast.expr, schema)?;
                Ok(TypedExpr {
                    expr: BoundExpr::Cast {
                        expr: Box::new(inner.expr),
                        data_type: cast.data_type.clone(),
                        max_len: cast.max_len,
                    },
                    data_type: cast.data_type.clone(),
                    nullable: inner.nullable,
                })
            }
            Expr::Between(b) => {
                let e = self.bind_expr(&b.expr, schema)?;
                let mut l = self.bind_expr(&b.low, schema)?;
                let mut h = self.bind_expr(&b.high, schema)?;
                if e.data_type != DataType::Text {
                    if is_text_literal(&l) {
                        l = coerce_text_literal(l, &e.data_type)?;
                    }
                    if is_text_literal(&h) {
                        h = coerce_text_literal(h, &e.data_type)?;
                    }
                }
                Ok(TypedExpr {
                    expr: BoundExpr::Between {
                        expr: Box::new(e.expr),
                        low: Box::new(l.expr),
                        high: Box::new(h.expr),
                        negated: b.negated,
                    },
                    data_type: DataType::Bool,
                    nullable: e.nullable || l.nullable || h.nullable,
                })
            }
            Expr::InList(in_list) => {
                let e = self.bind_expr(&in_list.expr, schema)?;
                match &in_list.source {
                    InListSource::ExprList(items) => {
                        let mut list = Vec::with_capacity(items.len());
                        for item in items {
                            let mut bound_item = self.bind_expr(item, schema)?;
                            if e.data_type != DataType::Text && is_text_literal(&bound_item) {
                                bound_item = coerce_text_literal(bound_item, &e.data_type)?;
                            }
                            list.push(bound_item.expr);
                        }
                        Ok(TypedExpr {
                            expr: BoundExpr::InList {
                                expr: Box::new(e.expr),
                                list,
                                negated: in_list.negated,
                            },
                            data_type: DataType::Bool,
                            nullable: true,
                        })
                    }
                    InListSource::Subquery(sub) => {
                        let sub_plan = self.plan_subquery(sub, schema)?;
                        Ok(TypedExpr {
                            expr: BoundExpr::InSubquery {
                                expr: Box::new(e.expr),
                                subquery: Box::new(sub_plan),
                                negated: in_list.negated,
                            },
                            data_type: DataType::Bool,
                            nullable: true,
                        })
                    }
                }
            }
            Expr::Subquery(sub) => {
                let sub_plan = self.plan_subquery(&sub.query, schema)?;
                let dt = sub_plan
                    .schema()
                    .first()
                    .map(|c| c.data_type.clone())
                    .unwrap_or(DataType::Text);
                Ok(TypedExpr {
                    expr: BoundExpr::ScalarSubquery(Box::new(sub_plan)),
                    data_type: dt,
                    nullable: true,
                })
            }
            Expr::Exists(ex) => {
                let sub_plan = self.plan_subquery(&ex.query, schema)?;
                Ok(TypedExpr {
                    expr: BoundExpr::Exists {
                        subquery: Box::new(sub_plan),
                        negated: ex.negated,
                    },
                    data_type: DataType::Bool,
                    nullable: false,
                })
            }
            Expr::Case(case) => {
                let operand = case
                    .operand
                    .as_ref()
                    .map(|o| self.bind_expr(o, schema))
                    .transpose()?
                    .map(|t| Box::new(t.expr));
                let mut whens = Vec::with_capacity(case.when_clauses.len());
                let mut result_type = None;
                for (w, t) in &case.when_clauses {
                    let bw = self.bind_expr(w, schema)?;
                    let bt = self.bind_expr(t, schema)?;
                    if result_type.is_none() {
                        result_type = Some(bt.data_type.clone());
                    }
                    whens.push((bw.expr, bt.expr));
                }
                let else_clause = case
                    .else_clause
                    .as_ref()
                    .map(|e| self.bind_expr(e, schema))
                    .transpose()?;
                let dt = result_type
                    .or_else(|| else_clause.as_ref().map(|e| e.data_type.clone()))
                    .unwrap_or(DataType::Text);
                Ok(TypedExpr {
                    expr: BoundExpr::Case {
                        operand,
                        when_clauses: whens,
                        else_clause: else_clause.map(|e| Box::new(e.expr)),
                    },
                    data_type: dt,
                    nullable: true,
                })
            }
            Expr::Window(w) => Err(dql_err!(
                ErrorCode::PlannerError,
                "planner::window",
                "window function {} is only allowed in SELECT list or ORDER BY",
                w.func.name
            )),
        }
    }

    fn collect_aggregates(
        &mut self,
        expr: &Expr,
        input_schema: &[OutputColumn],
        agg_ast_keys: &mut Vec<Expr>,
        agg_calls: &mut Vec<AggregateCall>,
    ) -> DqlResult<()> {
        match expr {
            Expr::FuncCall(call) if is_aggregate_name(&call.name) => {
                if !agg_ast_keys.contains(expr) {
                    let name = call.name.to_ascii_uppercase();
                    let (func, bound_args, out_type) = match name.as_str() {
                        "COUNT" => {
                            if call.args.is_empty()
                                || matches!(call.args.first(), Some(Expr::Wildcard))
                            {
                                (AggregateFunction::CountStar, Vec::new(), DataType::Int64)
                            } else {
                                let a = self.bind_expr(&call.args[0], input_schema)?;
                                (AggregateFunction::Count, vec![a], DataType::Int64)
                            }
                        }
                        "SUM" => {
                            let a = self.bind_expr(
                                call.args.first().ok_or_else(|| {
                                    dql_err!(
                                        ErrorCode::PlannerError,
                                        "planner::agg",
                                        "SUM requires 1 arg"
                                    )
                                })?,
                                input_schema,
                            )?;
                            let out = if a.data_type.is_decimal() {
                                DataType::Decimal(0, 0)
                            } else if a.data_type.is_float() {
                                DataType::Float64
                            } else {
                                DataType::Int64
                            };
                            (AggregateFunction::Sum, vec![a], out)
                        }
                        "AVG" => {
                            let a = self.bind_expr(
                                call.args.first().ok_or_else(|| {
                                    dql_err!(
                                        ErrorCode::PlannerError,
                                        "planner::agg",
                                        "AVG requires 1 arg"
                                    )
                                })?,
                                input_schema,
                            )?;
                            let out = if a.data_type.is_decimal() {
                                DataType::Decimal(0, 0)
                            } else {
                                DataType::Float64
                            };
                            (AggregateFunction::Avg, vec![a], out)
                        }
                        "MIN" => {
                            let a = self.bind_expr(
                                call.args.first().ok_or_else(|| {
                                    dql_err!(
                                        ErrorCode::PlannerError,
                                        "planner::agg",
                                        "MIN requires 1 arg"
                                    )
                                })?,
                                input_schema,
                            )?;
                            let dt = a.data_type.clone();
                            (AggregateFunction::Min, vec![a], dt)
                        }
                        "MAX" => {
                            let a = self.bind_expr(
                                call.args.first().ok_or_else(|| {
                                    dql_err!(
                                        ErrorCode::PlannerError,
                                        "planner::agg",
                                        "MAX requires 1 arg"
                                    )
                                })?,
                                input_schema,
                            )?;
                            let dt = a.data_type.clone();
                            (AggregateFunction::Max, vec![a], dt)
                        }
                        "STRING_AGG" => {
                            let mut args = Vec::new();
                            for a in &call.args {
                                args.push(self.bind_expr(a, input_schema)?);
                            }
                            (AggregateFunction::StringAgg, args, DataType::Text)
                        }
                        _ => unreachable!(),
                    };
                    agg_ast_keys.push(expr.clone());
                    agg_calls.push(AggregateCall {
                        func,
                        distinct: call.distinct,
                        args: bound_args,
                        output_type: out_type,
                    });
                }
            }
            Expr::Window(w) => {
                for a in &w.func.args {
                    self.collect_aggregates(a, input_schema, agg_ast_keys, agg_calls)?;
                }
                for p in &w.over.partition_by {
                    self.collect_aggregates(p, input_schema, agg_ast_keys, agg_calls)?;
                }
                for o in &w.over.order_by {
                    self.collect_aggregates(&o.expr, input_schema, agg_ast_keys, agg_calls)?;
                }
            }
            Expr::Binary(b) => {
                self.collect_aggregates(&b.left, input_schema, agg_ast_keys, agg_calls)?;
                self.collect_aggregates(&b.right, input_schema, agg_ast_keys, agg_calls)?;
            }
            Expr::Unary(u) => {
                self.collect_aggregates(&u.expr, input_schema, agg_ast_keys, agg_calls)?;
            }
            Expr::Cast(c) => {
                self.collect_aggregates(&c.expr, input_schema, agg_ast_keys, agg_calls)?;
            }
            Expr::FuncCall(c) => {
                for arg in &c.args {
                    self.collect_aggregates(arg, input_schema, agg_ast_keys, agg_calls)?;
                }
            }
            Expr::Between(b) => {
                self.collect_aggregates(&b.expr, input_schema, agg_ast_keys, agg_calls)?;
                self.collect_aggregates(&b.low, input_schema, agg_ast_keys, agg_calls)?;
                self.collect_aggregates(&b.high, input_schema, agg_ast_keys, agg_calls)?;
            }
            Expr::InList(i) => {
                self.collect_aggregates(&i.expr, input_schema, agg_ast_keys, agg_calls)?;
            }
            Expr::Case(c) => {
                if let Some(op) = &c.operand {
                    self.collect_aggregates(op, input_schema, agg_ast_keys, agg_calls)?;
                }
                for (w, t) in &c.when_clauses {
                    self.collect_aggregates(w, input_schema, agg_ast_keys, agg_calls)?;
                    self.collect_aggregates(t, input_schema, agg_ast_keys, agg_calls)?;
                }
                if let Some(el) = &c.else_clause {
                    self.collect_aggregates(el, input_schema, agg_ast_keys, agg_calls)?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn bind_post_agg_expr(
        &mut self,
        expr: &Expr,
        group_ast: &[Expr],
        agg_ast_keys: &[Expr],
        agg_out_schema: &[OutputColumn],
        input_schema: &[OutputColumn],
    ) -> DqlResult<TypedExpr> {
        // 1. Direct match against an aggregate call
        if let Some(agg_idx) = agg_ast_keys.iter().position(|k| k == expr) {
            let col_idx = group_ast.len() + agg_idx;
            let col = &agg_out_schema[col_idx];
            return Ok(TypedExpr {
                expr: BoundExpr::Column(col_idx),
                data_type: col.data_type.clone(),
                nullable: col.nullable,
            });
        }
        // 2. Direct match against a GROUP BY expression
        if let Some(g_idx) = group_ast.iter().position(|g| g == expr) {
            let col = &agg_out_schema[g_idx];
            return Ok(TypedExpr {
                expr: BoundExpr::Column(g_idx),
                data_type: col.data_type.clone(),
                nullable: col.nullable,
            });
        }
        // 3. ColumnRef matching one of the GROUP BY output columns (e.g. qualified vs unqualified)
        if let Expr::ColumnRef(cr) = expr {
            if let Ok((g_idx, col)) = resolve_column(&agg_out_schema[..group_ast.len()], &cr.parts)
            {
                return Ok(TypedExpr {
                    expr: BoundExpr::Column(g_idx),
                    data_type: col.data_type.clone(),
                    nullable: col.nullable,
                });
            }
            return Err(dql_err!(
                ErrorCode::SchemaError,
                "planner::group_by",
                "column {} must appear in GROUP BY or be used in an aggregate function",
                cr.parts.join(".")
            ));
        }
        // 4. Recurse structurally into compound expressions (e.g., `SUM(total) * 1.1`, `COALESCE(SUM(x), 0)`)
        match expr {
            Expr::Literal(lit) => Ok(TypedExpr {
                expr: BoundExpr::Literal(lit.value.clone()),
                data_type: lit.value.data_type().unwrap_or(DataType::Text),
                nullable: lit.value.is_null(),
            }),
            Expr::Parameter(_) => self.bind_expr(expr, input_schema),
            Expr::Unary(u) => {
                let inner = self.bind_post_agg_expr(
                    &u.expr,
                    group_ast,
                    agg_ast_keys,
                    agg_out_schema,
                    input_schema,
                )?;
                Ok(TypedExpr {
                    expr: BoundExpr::Unary {
                        op: u.op,
                        expr: Box::new(inner.expr),
                    },
                    data_type: if u.op == UnaryOperator::Not {
                        DataType::Bool
                    } else {
                        inner.data_type
                    },
                    nullable: inner.nullable,
                })
            }
            Expr::Binary(b) => {
                let l = self.bind_post_agg_expr(
                    &b.left,
                    group_ast,
                    agg_ast_keys,
                    agg_out_schema,
                    input_schema,
                )?;
                let r = self.bind_post_agg_expr(
                    &b.right,
                    group_ast,
                    agg_ast_keys,
                    agg_out_schema,
                    input_schema,
                )?;
                let data_type = match b.op {
                    BinaryOperator::Add
                    | BinaryOperator::Sub
                    | BinaryOperator::Mul
                    | BinaryOperator::Div
                    | BinaryOperator::Mod => DataType::promote_numeric(&l.data_type, &r.data_type),
                    BinaryOperator::Concat => DataType::Text,
                    BinaryOperator::L2Distance | BinaryOperator::CosineDistance => {
                        DataType::Float64
                    }
                    _ => DataType::Bool,
                };
                Ok(TypedExpr {
                    expr: BoundExpr::Binary {
                        left: Box::new(l.expr),
                        op: b.op,
                        right: Box::new(r.expr),
                    },
                    data_type,
                    nullable: l.nullable || r.nullable,
                })
            }
            Expr::Cast(c) => {
                let inner = self.bind_post_agg_expr(
                    &c.expr,
                    group_ast,
                    agg_ast_keys,
                    agg_out_schema,
                    input_schema,
                )?;
                Ok(TypedExpr {
                    expr: BoundExpr::Cast {
                        expr: Box::new(inner.expr),
                        data_type: c.data_type.clone(),
                        max_len: c.max_len,
                    },
                    data_type: c.data_type.clone(),
                    nullable: inner.nullable,
                })
            }
            Expr::FuncCall(c) => {
                let name = c.name.to_ascii_uppercase();
                let mut bound_args = Vec::with_capacity(c.args.len());
                for a in &c.args {
                    bound_args.push(self.bind_post_agg_expr(
                        a,
                        group_ast,
                        agg_ast_keys,
                        agg_out_schema,
                        input_schema,
                    )?);
                }
                let dt = infer_func_return_type(&name, &bound_args)?;
                Ok(TypedExpr {
                    expr: BoundExpr::FuncCall {
                        name,
                        distinct: c.distinct,
                        args: bound_args.into_iter().map(|a| a.expr).collect(),
                    },
                    data_type: dt,
                    nullable: true,
                })
            }
            Expr::Case(c) => {
                let operand = c
                    .operand
                    .as_ref()
                    .map(|o| {
                        self.bind_post_agg_expr(
                            o,
                            group_ast,
                            agg_ast_keys,
                            agg_out_schema,
                            input_schema,
                        )
                    })
                    .transpose()?
                    .map(|t| Box::new(t.expr));
                let mut whens = Vec::with_capacity(c.when_clauses.len());
                let mut rt = None;
                for (w, t) in &c.when_clauses {
                    let bw = self.bind_post_agg_expr(
                        w,
                        group_ast,
                        agg_ast_keys,
                        agg_out_schema,
                        input_schema,
                    )?;
                    let bt = self.bind_post_agg_expr(
                        t,
                        group_ast,
                        agg_ast_keys,
                        agg_out_schema,
                        input_schema,
                    )?;
                    if rt.is_none() {
                        rt = Some(bt.data_type.clone());
                    }
                    whens.push((bw.expr, bt.expr));
                }
                let else_clause = c
                    .else_clause
                    .as_ref()
                    .map(|e| {
                        self.bind_post_agg_expr(
                            e,
                            group_ast,
                            agg_ast_keys,
                            agg_out_schema,
                            input_schema,
                        )
                    })
                    .transpose()?;
                let dt = rt
                    .or_else(|| else_clause.as_ref().map(|e| e.data_type.clone()))
                    .unwrap_or(DataType::Text);
                Ok(TypedExpr {
                    expr: BoundExpr::Case {
                        operand,
                        when_clauses: whens,
                        else_clause: else_clause.map(|e| Box::new(e.expr)),
                    },
                    data_type: dt,
                    nullable: true,
                })
            }
            Expr::Between(b) => {
                let e = self.bind_post_agg_expr(
                    &b.expr,
                    group_ast,
                    agg_ast_keys,
                    agg_out_schema,
                    input_schema,
                )?;
                let l = self.bind_post_agg_expr(
                    &b.low,
                    group_ast,
                    agg_ast_keys,
                    agg_out_schema,
                    input_schema,
                )?;
                let h = self.bind_post_agg_expr(
                    &b.high,
                    group_ast,
                    agg_ast_keys,
                    agg_out_schema,
                    input_schema,
                )?;
                Ok(TypedExpr {
                    expr: BoundExpr::Between {
                        expr: Box::new(e.expr),
                        low: Box::new(l.expr),
                        high: Box::new(h.expr),
                        negated: b.negated,
                    },
                    data_type: DataType::Bool,
                    nullable: true,
                })
            }
            _ => self.bind_expr(expr, agg_out_schema),
        }
    }

    fn collect_windows(
        &mut self,
        expr: &Expr,
        input_schema: &[OutputColumn],
        win_ast_keys: &mut Vec<Expr>,
        win_calls: &mut Vec<BoundWindowCall>,
    ) -> DqlResult<()> {
        match expr {
            Expr::Window(w) => {
                if !win_ast_keys.contains(expr) {
                    let mut bound_args = Vec::with_capacity(w.func.args.len());
                    for a in &w.func.args {
                        if matches!(a, Expr::Wildcard) {
                            continue;
                        }
                        bound_args.push(fold_constants(self.bind_expr(a, input_schema)?));
                    }
                    let mut partition_by = Vec::with_capacity(w.over.partition_by.len());
                    for p in &w.over.partition_by {
                        partition_by.push(fold_constants(self.bind_expr(p, input_schema)?));
                    }
                    let mut order_by = Vec::with_capacity(w.over.order_by.len());
                    for o in &w.over.order_by {
                        let be = fold_constants(self.bind_expr(&o.expr, input_schema)?);
                        let nulls_first =
                            o.nulls_first.unwrap_or(o.direction == SortDirection::Desc);
                        order_by.push(BoundOrderItem {
                            expr: be,
                            direction: o.direction,
                            nulls_first,
                        });
                    }
                    let call = build_bound_window_call(w, bound_args, partition_by, order_by)?;
                    win_ast_keys.push(expr.clone());
                    win_calls.push(call);
                }
            }
            Expr::Binary(b) => {
                self.collect_windows(&b.left, input_schema, win_ast_keys, win_calls)?;
                self.collect_windows(&b.right, input_schema, win_ast_keys, win_calls)?;
            }
            Expr::Unary(u) => {
                self.collect_windows(&u.expr, input_schema, win_ast_keys, win_calls)?
            }
            Expr::Cast(c) => {
                self.collect_windows(&c.expr, input_schema, win_ast_keys, win_calls)?
            }
            Expr::FuncCall(c) => {
                for a in &c.args {
                    self.collect_windows(a, input_schema, win_ast_keys, win_calls)?;
                }
            }
            Expr::Between(b) => {
                self.collect_windows(&b.expr, input_schema, win_ast_keys, win_calls)?;
                self.collect_windows(&b.low, input_schema, win_ast_keys, win_calls)?;
                self.collect_windows(&b.high, input_schema, win_ast_keys, win_calls)?;
            }
            Expr::InList(i) => {
                self.collect_windows(&i.expr, input_schema, win_ast_keys, win_calls)?
            }
            Expr::Case(c) => {
                if let Some(op) = &c.operand {
                    self.collect_windows(op, input_schema, win_ast_keys, win_calls)?;
                }
                for (w, t) in &c.when_clauses {
                    self.collect_windows(w, input_schema, win_ast_keys, win_calls)?;
                    self.collect_windows(t, input_schema, win_ast_keys, win_calls)?;
                }
                if let Some(el) = &c.else_clause {
                    self.collect_windows(el, input_schema, win_ast_keys, win_calls)?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn collect_windows_post_agg(
        &mut self,
        expr: &Expr,
        group_ast: &[Expr],
        agg_ast_keys: &[Expr],
        agg_out_schema: &[OutputColumn],
        input_schema: &[OutputColumn],
        win_ast_keys: &mut Vec<Expr>,
        win_calls: &mut Vec<BoundWindowCall>,
    ) -> DqlResult<()> {
        match expr {
            Expr::Window(w) => {
                if !win_ast_keys.contains(expr) {
                    let mut bound_args = Vec::with_capacity(w.func.args.len());
                    for a in &w.func.args {
                        if matches!(a, Expr::Wildcard) {
                            continue;
                        }
                        bound_args.push(fold_constants(self.bind_post_agg_expr(
                            a,
                            group_ast,
                            agg_ast_keys,
                            agg_out_schema,
                            input_schema,
                        )?));
                    }
                    let mut partition_by = Vec::with_capacity(w.over.partition_by.len());
                    for p in &w.over.partition_by {
                        partition_by.push(fold_constants(self.bind_post_agg_expr(
                            p,
                            group_ast,
                            agg_ast_keys,
                            agg_out_schema,
                            input_schema,
                        )?));
                    }
                    let mut order_by = Vec::with_capacity(w.over.order_by.len());
                    for o in &w.over.order_by {
                        let be = fold_constants(self.bind_post_agg_expr(
                            &o.expr,
                            group_ast,
                            agg_ast_keys,
                            agg_out_schema,
                            input_schema,
                        )?);
                        let nulls_first =
                            o.nulls_first.unwrap_or(o.direction == SortDirection::Desc);
                        order_by.push(BoundOrderItem {
                            expr: be,
                            direction: o.direction,
                            nulls_first,
                        });
                    }
                    let call = build_bound_window_call(w, bound_args, partition_by, order_by)?;
                    win_ast_keys.push(expr.clone());
                    win_calls.push(call);
                }
            }
            Expr::Binary(b) => {
                self.collect_windows_post_agg(
                    &b.left,
                    group_ast,
                    agg_ast_keys,
                    agg_out_schema,
                    input_schema,
                    win_ast_keys,
                    win_calls,
                )?;
                self.collect_windows_post_agg(
                    &b.right,
                    group_ast,
                    agg_ast_keys,
                    agg_out_schema,
                    input_schema,
                    win_ast_keys,
                    win_calls,
                )?;
            }
            Expr::Unary(u) => {
                self.collect_windows_post_agg(
                    &u.expr,
                    group_ast,
                    agg_ast_keys,
                    agg_out_schema,
                    input_schema,
                    win_ast_keys,
                    win_calls,
                )?;
            }
            Expr::Cast(c) => {
                self.collect_windows_post_agg(
                    &c.expr,
                    group_ast,
                    agg_ast_keys,
                    agg_out_schema,
                    input_schema,
                    win_ast_keys,
                    win_calls,
                )?;
            }
            Expr::FuncCall(c) => {
                for a in &c.args {
                    self.collect_windows_post_agg(
                        a,
                        group_ast,
                        agg_ast_keys,
                        agg_out_schema,
                        input_schema,
                        win_ast_keys,
                        win_calls,
                    )?;
                }
            }
            Expr::Case(c) => {
                if let Some(op) = &c.operand {
                    self.collect_windows_post_agg(
                        op,
                        group_ast,
                        agg_ast_keys,
                        agg_out_schema,
                        input_schema,
                        win_ast_keys,
                        win_calls,
                    )?;
                }
                for (w, t) in &c.when_clauses {
                    self.collect_windows_post_agg(
                        w,
                        group_ast,
                        agg_ast_keys,
                        agg_out_schema,
                        input_schema,
                        win_ast_keys,
                        win_calls,
                    )?;
                    self.collect_windows_post_agg(
                        t,
                        group_ast,
                        agg_ast_keys,
                        agg_out_schema,
                        input_schema,
                        win_ast_keys,
                        win_calls,
                    )?;
                }
                if let Some(el) = &c.else_clause {
                    self.collect_windows_post_agg(
                        el,
                        group_ast,
                        agg_ast_keys,
                        agg_out_schema,
                        input_schema,
                        win_ast_keys,
                        win_calls,
                    )?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn bind_expr_with_windows(
        &mut self,
        expr: &Expr,
        input_schema: &[OutputColumn],
        win_ast_keys: &[Expr],
        base_len: usize,
        win_out_schema: &[OutputColumn],
    ) -> DqlResult<TypedExpr> {
        if win_ast_keys.is_empty() {
            return self.bind_expr(expr, input_schema);
        }
        if let Some(w_idx) = win_ast_keys.iter().position(|k| k == expr) {
            let col_idx = base_len + w_idx;
            let col = &win_out_schema[col_idx];
            return Ok(TypedExpr {
                expr: BoundExpr::Column(col_idx),
                data_type: col.data_type.clone(),
                nullable: col.nullable,
            });
        }
        match expr {
            Expr::Unary(u) => {
                let inner = self.bind_expr_with_windows(
                    &u.expr,
                    input_schema,
                    win_ast_keys,
                    base_len,
                    win_out_schema,
                )?;
                Ok(TypedExpr {
                    expr: BoundExpr::Unary {
                        op: u.op,
                        expr: Box::new(inner.expr),
                    },
                    data_type: if u.op == UnaryOperator::Not {
                        DataType::Bool
                    } else {
                        inner.data_type
                    },
                    nullable: inner.nullable,
                })
            }
            Expr::Binary(b) => {
                let l = self.bind_expr_with_windows(
                    &b.left,
                    input_schema,
                    win_ast_keys,
                    base_len,
                    win_out_schema,
                )?;
                let r = self.bind_expr_with_windows(
                    &b.right,
                    input_schema,
                    win_ast_keys,
                    base_len,
                    win_out_schema,
                )?;
                let data_type = match b.op {
                    BinaryOperator::Add
                    | BinaryOperator::Sub
                    | BinaryOperator::Mul
                    | BinaryOperator::Div
                    | BinaryOperator::Mod => DataType::promote_numeric(&l.data_type, &r.data_type),
                    BinaryOperator::Concat => DataType::Text,
                    BinaryOperator::L2Distance | BinaryOperator::CosineDistance => {
                        DataType::Float64
                    }
                    _ => DataType::Bool,
                };
                Ok(TypedExpr {
                    expr: BoundExpr::Binary {
                        left: Box::new(l.expr),
                        op: b.op,
                        right: Box::new(r.expr),
                    },
                    data_type,
                    nullable: l.nullable || r.nullable,
                })
            }
            Expr::Cast(c) => {
                let inner = self.bind_expr_with_windows(
                    &c.expr,
                    input_schema,
                    win_ast_keys,
                    base_len,
                    win_out_schema,
                )?;
                Ok(TypedExpr {
                    expr: BoundExpr::Cast {
                        expr: Box::new(inner.expr),
                        data_type: c.data_type.clone(),
                        max_len: c.max_len,
                    },
                    data_type: c.data_type.clone(),
                    nullable: inner.nullable,
                })
            }
            Expr::FuncCall(c) => {
                let name = c.name.to_ascii_uppercase();
                let mut bound_args = Vec::with_capacity(c.args.len());
                for a in &c.args {
                    bound_args.push(self.bind_expr_with_windows(
                        a,
                        input_schema,
                        win_ast_keys,
                        base_len,
                        win_out_schema,
                    )?);
                }
                let dt = infer_func_return_type(&name, &bound_args)?;
                Ok(TypedExpr {
                    expr: BoundExpr::FuncCall {
                        name,
                        distinct: c.distinct,
                        args: bound_args.into_iter().map(|a| a.expr).collect(),
                    },
                    data_type: dt,
                    nullable: true,
                })
            }
            Expr::Case(c) => {
                let operand = c
                    .operand
                    .as_ref()
                    .map(|o| {
                        self.bind_expr_with_windows(
                            o,
                            input_schema,
                            win_ast_keys,
                            base_len,
                            win_out_schema,
                        )
                    })
                    .transpose()?
                    .map(|t| Box::new(t.expr));
                let mut whens = Vec::with_capacity(c.when_clauses.len());
                let mut rt = None;
                for (w, t) in &c.when_clauses {
                    let bw = self.bind_expr_with_windows(
                        w,
                        input_schema,
                        win_ast_keys,
                        base_len,
                        win_out_schema,
                    )?;
                    let bt = self.bind_expr_with_windows(
                        t,
                        input_schema,
                        win_ast_keys,
                        base_len,
                        win_out_schema,
                    )?;
                    if rt.is_none() {
                        rt = Some(bt.data_type.clone());
                    }
                    whens.push((bw.expr, bt.expr));
                }
                let else_clause = c
                    .else_clause
                    .as_ref()
                    .map(|e| {
                        self.bind_expr_with_windows(
                            e,
                            input_schema,
                            win_ast_keys,
                            base_len,
                            win_out_schema,
                        )
                    })
                    .transpose()?;
                let dt = rt
                    .or_else(|| else_clause.as_ref().map(|e| e.data_type.clone()))
                    .unwrap_or(DataType::Text);
                Ok(TypedExpr {
                    expr: BoundExpr::Case {
                        operand,
                        when_clauses: whens,
                        else_clause: else_clause.map(|e| Box::new(e.expr)),
                    },
                    data_type: dt,
                    nullable: true,
                })
            }
            _ => self.bind_expr(expr, input_schema),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_post_agg_with_windows(
        &mut self,
        expr: &Expr,
        group_ast: &[Expr],
        agg_ast_keys: &[Expr],
        agg_out_schema: &[OutputColumn],
        input_schema: &[OutputColumn],
        win_ast_keys: &[Expr],
        agg_base_len: usize,
        post_agg_schema: &[OutputColumn],
    ) -> DqlResult<TypedExpr> {
        if win_ast_keys.is_empty() {
            return self.bind_post_agg_expr(
                expr,
                group_ast,
                agg_ast_keys,
                agg_out_schema,
                input_schema,
            );
        }
        if let Some(w_idx) = win_ast_keys.iter().position(|k| k == expr) {
            let col_idx = agg_base_len + w_idx;
            let col = &post_agg_schema[col_idx];
            return Ok(TypedExpr {
                expr: BoundExpr::Column(col_idx),
                data_type: col.data_type.clone(),
                nullable: col.nullable,
            });
        }
        match expr {
            Expr::Binary(b) => {
                let l = self.bind_post_agg_with_windows(
                    &b.left,
                    group_ast,
                    agg_ast_keys,
                    agg_out_schema,
                    input_schema,
                    win_ast_keys,
                    agg_base_len,
                    post_agg_schema,
                )?;
                let r = self.bind_post_agg_with_windows(
                    &b.right,
                    group_ast,
                    agg_ast_keys,
                    agg_out_schema,
                    input_schema,
                    win_ast_keys,
                    agg_base_len,
                    post_agg_schema,
                )?;
                let data_type = match b.op {
                    BinaryOperator::Add
                    | BinaryOperator::Sub
                    | BinaryOperator::Mul
                    | BinaryOperator::Div
                    | BinaryOperator::Mod => DataType::promote_numeric(&l.data_type, &r.data_type),
                    BinaryOperator::Concat => DataType::Text,
                    BinaryOperator::L2Distance | BinaryOperator::CosineDistance => {
                        DataType::Float64
                    }
                    _ => DataType::Bool,
                };
                Ok(TypedExpr {
                    expr: BoundExpr::Binary {
                        left: Box::new(l.expr),
                        op: b.op,
                        right: Box::new(r.expr),
                    },
                    data_type,
                    nullable: l.nullable || r.nullable,
                })
            }
            Expr::Unary(u) => {
                let inner = self.bind_post_agg_with_windows(
                    &u.expr,
                    group_ast,
                    agg_ast_keys,
                    agg_out_schema,
                    input_schema,
                    win_ast_keys,
                    agg_base_len,
                    post_agg_schema,
                )?;
                Ok(TypedExpr {
                    expr: BoundExpr::Unary {
                        op: u.op,
                        expr: Box::new(inner.expr),
                    },
                    data_type: if u.op == UnaryOperator::Not {
                        DataType::Bool
                    } else {
                        inner.data_type
                    },
                    nullable: inner.nullable,
                })
            }
            Expr::Cast(c) => {
                let inner = self.bind_post_agg_with_windows(
                    &c.expr,
                    group_ast,
                    agg_ast_keys,
                    agg_out_schema,
                    input_schema,
                    win_ast_keys,
                    agg_base_len,
                    post_agg_schema,
                )?;
                Ok(TypedExpr {
                    expr: BoundExpr::Cast {
                        expr: Box::new(inner.expr),
                        data_type: c.data_type.clone(),
                        max_len: c.max_len,
                    },
                    data_type: c.data_type.clone(),
                    nullable: inner.nullable,
                })
            }
            _ => {
                self.bind_post_agg_expr(expr, group_ast, agg_ast_keys, agg_out_schema, input_schema)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_order_expr(
        &mut self,
        expr: &Expr,
        proj_schema: &[OutputColumn],
        input_schema: &[OutputColumn],
        win_ast_keys: &[Expr],
        base_len: usize,
        win_out_schema: &[OutputColumn],
        extended_exprs: &mut Vec<TypedExpr>,
        extended_schema: &mut Vec<OutputColumn>,
    ) -> DqlResult<TypedExpr> {
        // 1. Positional `ORDER BY 1`, `ORDER BY 2 DESC, 1` (handles both Int32 and Int64 literals!)
        if let Expr::Literal(LiteralExpr { value, .. }) = expr
            && matches!(
                value,
                ScalarValue::Int8(_)
                    | ScalarValue::Int16(_)
                    | ScalarValue::Int32(_)
                    | ScalarValue::Int64(_)
            )
            && let Some(pos) = value.as_i64()
        {
            if pos < 1 || (pos as usize) > proj_schema.len() {
                return Err(dql_err!(
                    ErrorCode::PlannerError,
                    "planner::order_by",
                    "ORDER BY position {} is not in select list (1..={})",
                    pos,
                    proj_schema.len()
                ));
            }
            let idx = (pos as usize) - 1;
            return Ok(TypedExpr {
                expr: BoundExpr::Column(idx),
                data_type: proj_schema[idx].data_type.clone(),
                nullable: proj_schema[idx].nullable,
            });
        }
        // 2. Match against projected output column alias/name
        if let Expr::ColumnRef(cr) = expr
            && let Ok((idx, col)) = resolve_column(proj_schema, &cr.parts)
        {
            return Ok(TypedExpr {
                expr: BoundExpr::Column(idx),
                data_type: col.data_type.clone(),
                nullable: col.nullable,
            });
        }
        // 3. Otherwise bind against input_schema [+ windows] and append as hidden projection column!
        let bound = fold_constants(self.bind_expr_with_windows(
            expr,
            input_schema,
            win_ast_keys,
            base_len,
            win_out_schema,
        )?);
        let idx = extended_exprs.len();
        extended_exprs.push(bound.clone());
        extended_schema.push(OutputColumn {
            table_alias: None,
            name: format!("__order_{}", idx),
            data_type: bound.data_type.clone(),
            nullable: bound.nullable,
        });
        Ok(TypedExpr {
            expr: BoundExpr::Column(idx),
            data_type: bound.data_type,
            nullable: bound.nullable,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_order_expr_post_agg(
        &mut self,
        expr: &Expr,
        proj_schema: &[OutputColumn],
        _proj_exprs: &[TypedExpr],
        group_ast: &[Expr],
        agg_ast_keys: &[Expr],
        agg_out_schema: &[OutputColumn],
        input_schema: &[OutputColumn],
        win_ast_keys: &[Expr],
        agg_base_len: usize,
        post_agg_schema: &[OutputColumn],
        extended_exprs: &mut Vec<TypedExpr>,
        extended_schema: &mut Vec<OutputColumn>,
    ) -> DqlResult<TypedExpr> {
        if let Expr::Literal(LiteralExpr { value, .. }) = expr
            && matches!(
                value,
                ScalarValue::Int8(_)
                    | ScalarValue::Int16(_)
                    | ScalarValue::Int32(_)
                    | ScalarValue::Int64(_)
            )
            && let Some(pos) = value.as_i64()
        {
            if pos < 1 || (pos as usize) > proj_schema.len() {
                return Err(dql_err!(
                    ErrorCode::PlannerError,
                    "planner::order_by",
                    "ORDER BY position {} is not in select list (1..={})",
                    pos,
                    proj_schema.len()
                ));
            }
            let idx = (pos as usize) - 1;
            return Ok(TypedExpr {
                expr: BoundExpr::Column(idx),
                data_type: proj_schema[idx].data_type.clone(),
                nullable: proj_schema[idx].nullable,
            });
        }
        if let Expr::ColumnRef(cr) = expr
            && let Ok((idx, col)) = resolve_column(proj_schema, &cr.parts)
        {
            return Ok(TypedExpr {
                expr: BoundExpr::Column(idx),
                data_type: col.data_type.clone(),
                nullable: col.nullable,
            });
        }
        let bound = fold_constants(self.bind_post_agg_with_windows(
            expr,
            group_ast,
            agg_ast_keys,
            agg_out_schema,
            input_schema,
            win_ast_keys,
            agg_base_len,
            post_agg_schema,
        )?);
        let idx = extended_exprs.len();
        extended_exprs.push(bound.clone());
        extended_schema.push(OutputColumn {
            table_alias: None,
            name: format!("__order_{}", idx),
            data_type: bound.data_type.clone(),
            nullable: bound.nullable,
        });
        Ok(TypedExpr {
            expr: BoundExpr::Column(idx),
            data_type: bound.data_type,
            nullable: bound.nullable,
        })
    }

    pub fn explain(&self, plan: &PhysicalPlan) -> String {
        let mut out = String::new();
        explain_plan(plan, 0, &mut out);
        out
    }
}

fn build_bound_window_call(
    w: &WindowExpr,
    args: Vec<TypedExpr>,
    partition_by: Vec<TypedExpr>,
    order_by: Vec<BoundOrderItem>,
) -> DqlResult<BoundWindowCall> {
    let name = w.func.name.to_ascii_uppercase();
    let (func, output_type, nullable) = match name.as_str() {
        "ROW_NUMBER" => (WindowFunction::RowNumber, DataType::Int64, false),
        "RANK" => (WindowFunction::Rank, DataType::Int64, false),
        "DENSE_RANK" => (WindowFunction::DenseRank, DataType::Int64, false),
        "NTILE" => (WindowFunction::Ntile, DataType::Int64, false),
        "LAG" => {
            let dt = args
                .first()
                .map(|a| a.data_type.clone())
                .unwrap_or(DataType::Text);
            (WindowFunction::Lag, dt, true)
        }
        "LEAD" => {
            let dt = args
                .first()
                .map(|a| a.data_type.clone())
                .unwrap_or(DataType::Text);
            (WindowFunction::Lead, dt, true)
        }
        "FIRST_VALUE" => {
            let dt = args
                .first()
                .map(|a| a.data_type.clone())
                .unwrap_or(DataType::Text);
            (WindowFunction::FirstValue, dt, true)
        }
        "LAST_VALUE" => {
            let dt = args
                .first()
                .map(|a| a.data_type.clone())
                .unwrap_or(DataType::Text);
            (WindowFunction::LastValue, dt, true)
        }
        "COUNT" => {
            if args.is_empty() {
                (WindowFunction::CountStar, DataType::Int64, false)
            } else {
                (WindowFunction::Count, DataType::Int64, false)
            }
        }
        "SUM" => {
            let dt = if args.first().is_some_and(|a| a.data_type.is_decimal()) {
                DataType::Decimal(0, 0)
            } else if args.first().is_some_and(|a| a.data_type.is_float()) {
                DataType::Float64
            } else {
                DataType::Int64
            };
            (WindowFunction::Sum, dt, true)
        }
        "AVG" => {
            let dt = if args.first().is_some_and(|a| a.data_type.is_decimal()) {
                DataType::Decimal(0, 0)
            } else {
                DataType::Float64
            };
            (WindowFunction::Avg, dt, true)
        }
        "MIN" => {
            let dt = args
                .first()
                .map(|a| a.data_type.clone())
                .unwrap_or(DataType::Text);
            (WindowFunction::Min, dt, true)
        }
        "MAX" => {
            let dt = args
                .first()
                .map(|a| a.data_type.clone())
                .unwrap_or(DataType::Text);
            (WindowFunction::Max, dt, true)
        }
        _ => {
            return Err(dql_err!(
                ErrorCode::Unsupported,
                "planner::window",
                "unsupported window function {}",
                name
            ));
        }
    };
    Ok(BoundWindowCall {
        func,
        args,
        partition_by,
        order_by,
        output_type,
        nullable,
    })
}

fn wrap_sort_or_topn(
    plan: PhysicalPlan,
    items: Vec<BoundOrderItem>,
    limit: Option<&LimitClause>,
) -> PhysicalPlan {
    let schema = plan.schema().to_vec();
    let rows = plan.estimated_rows().max(1);
    if let Some(lim) = limit {
        if let Some(k) = lim.limit {
            let heap_k = (k + lim.offset).max(1);
            let cost = plan.cost() + rows as f64 * (heap_k as f64).log2().max(1.0);
            return PhysicalPlan::TopN {
                input: Box::new(plan),
                items,
                limit: k,
                offset: lim.offset,
                schema,
                estimated_rows: (k as u64).min(rows),
                cost,
            };
        }
        let sort_cost = plan.cost() + rows as f64 * (rows as f64).log2().max(1.0);
        let sorted = PhysicalPlan::Sort {
            input: Box::new(plan),
            items,
            schema: schema.clone(),
            estimated_rows: rows,
            cost: sort_cost,
        };
        return PhysicalPlan::Limit {
            input: Box::new(sorted),
            limit: None,
            offset: lim.offset,
            schema,
            estimated_rows: rows.saturating_sub(lim.offset as u64),
            cost: sort_cost,
        };
    }
    let cost = plan.cost() + rows as f64 * (rows as f64).log2().max(1.0);
    PhysicalPlan::Sort {
        input: Box::new(plan),
        items,
        schema,
        estimated_rows: rows,
        cost,
    }
}

fn rename_plan_columns(mut plan: PhysicalPlan, alias: &str, names: &[String]) -> PhysicalPlan {
    let rename = |schema: &mut Vec<OutputColumn>| {
        for (col, new_name) in schema.iter_mut().zip(names.iter()) {
            col.table_alias = Some(alias.to_string());
            col.name = new_name.clone();
        }
    };
    match &mut plan {
        PhysicalPlan::Values { schema, .. }
        | PhysicalPlan::SeqScan { schema, .. }
        | PhysicalPlan::IndexScan { schema, .. }
        | PhysicalPlan::CteScan { schema, .. }
        | PhysicalPlan::Filter { schema, .. }
        | PhysicalPlan::Project { schema, .. }
        | PhysicalPlan::NestedLoopJoin { schema, .. }
        | PhysicalPlan::HashJoin { schema, .. }
        | PhysicalPlan::HashAggregate { schema, .. }
        | PhysicalPlan::Window { schema, .. }
        | PhysicalPlan::Distinct { schema, .. }
        | PhysicalPlan::Sort { schema, .. }
        | PhysicalPlan::TopN { schema, .. }
        | PhysicalPlan::Limit { schema, .. }
        | PhysicalPlan::SetOp { schema, .. } => rename(schema),
    }
    plan
}

fn resolve_column<'a>(
    schema: &'a [OutputColumn],
    parts: &[String],
) -> DqlResult<(usize, &'a OutputColumn)> {
    match parts.len() {
        1 => {
            let matches: Vec<(usize, &'a OutputColumn)> = schema
                .iter()
                .enumerate()
                .filter(|(_, c)| c.name.eq_ignore_ascii_case(&parts[0]))
                .collect();
            if matches.len() > 1 {
                return Err(dql_err!(
                    ErrorCode::SchemaError,
                    "planner::resolve_column",
                    "ambiguous column reference '{}'",
                    parts[0]
                ));
            }
            matches.into_iter().next().ok_or_else(|| {
                dql_err!(
                    ErrorCode::NotFound,
                    "planner::resolve_column",
                    "unknown column '{}'",
                    parts[0]
                )
            })
        }
        2 => {
            let matches: Vec<(usize, &'a OutputColumn)> = schema
                .iter()
                .enumerate()
                .filter(|(_, c)| {
                    c.table_alias
                        .as_deref()
                        .is_some_and(|a| a.eq_ignore_ascii_case(&parts[0]))
                        && c.name.eq_ignore_ascii_case(&parts[1])
                })
                .collect();
            if matches.len() > 1 {
                return Err(dql_err!(
                    ErrorCode::SchemaError,
                    "planner::resolve_column",
                    "ambiguous column reference '{}.{}'",
                    parts[0],
                    parts[1]
                ));
            }
            matches.into_iter().next().ok_or_else(|| {
                dql_err!(
                    ErrorCode::NotFound,
                    "planner::resolve_column",
                    "unknown column '{}.{}'",
                    parts[0],
                    parts[1]
                )
            })
        }
        _ => Err(dql_err!(
            ErrorCode::SchemaError,
            "planner::resolve_column",
            "unsupported column reference depth: {}",
            parts.join(".")
        )),
    }
}

fn is_aggregate_name(name: &str) -> bool {
    matches!(
        name.to_ascii_uppercase().as_str(),
        "COUNT" | "SUM" | "AVG" | "MIN" | "MAX" | "STRING_AGG"
    )
}

fn select_item_has_aggregate(item: &SelectItem) -> bool {
    match item {
        SelectItem::Wildcard | SelectItem::QualifiedWildcard(_) => false,
        SelectItem::Expr { expr, .. } => expr_has_aggregate(expr),
    }
}

fn expr_has_aggregate(expr: &Expr) -> bool {
    match expr {
        Expr::FuncCall(c) => is_aggregate_name(&c.name) || c.args.iter().any(expr_has_aggregate),
        Expr::Window(w) => {
            w.func.args.iter().any(expr_has_aggregate)
                || w.over.partition_by.iter().any(expr_has_aggregate)
                || w.over.order_by.iter().any(|o| expr_has_aggregate(&o.expr))
        }
        Expr::Binary(b) => expr_has_aggregate(&b.left) || expr_has_aggregate(&b.right),
        Expr::Unary(u) => expr_has_aggregate(&u.expr),
        Expr::Cast(c) => expr_has_aggregate(&c.expr),
        Expr::Between(b) => {
            expr_has_aggregate(&b.expr) || expr_has_aggregate(&b.low) || expr_has_aggregate(&b.high)
        }
        Expr::InList(i) => expr_has_aggregate(&i.expr),
        Expr::Case(c) => {
            c.operand.as_deref().is_some_and(expr_has_aggregate)
                || c.when_clauses
                    .iter()
                    .any(|(w, t)| expr_has_aggregate(w) || expr_has_aggregate(t))
                || c.else_clause.as_deref().is_some_and(expr_has_aggregate)
        }
        _ => false,
    }
}

#[inline]
fn is_text_literal(expr: &TypedExpr) -> bool {
    matches!(expr.expr, BoundExpr::Literal(ScalarValue::Text(_)))
}

fn coerce_text_literal(typed: TypedExpr, target: &DataType) -> DqlResult<TypedExpr> {
    if let BoundExpr::Literal(ScalarValue::Text(ref s)) = typed.expr {
        let coerced = ScalarValue::Text(s.clone()).cast_to(target)?;
        return Ok(TypedExpr {
            expr: BoundExpr::Literal(coerced),
            data_type: target.clone(),
            nullable: false,
        });
    }
    Ok(typed)
}

fn infer_func_return_type(name: &str, args: &[TypedExpr]) -> DqlResult<DataType> {
    match name {
        "__LIKE_ESCAPE" | "__ILIKE_ESCAPE" => Ok(DataType::Bool),
        "COUNT" | "LENGTH" | "CHAR_LENGTH" | "EXTRACT" | "POSITION" | "STRPOS" | "NEXTVAL"
        | "CURRVAL" | "SETVAL" | "LAST_INSERT_ID" => Ok(DataType::Int64),
        "SUM" => Ok(args
            .first()
            .map(|a| {
                if a.data_type.is_decimal() {
                    DataType::Decimal(0, 0)
                } else if a.data_type.is_float() {
                    DataType::Float64
                } else {
                    DataType::Int64
                }
            })
            .unwrap_or(DataType::Int64)),
        "AVG" => Ok(if args.first().is_some_and(|a| a.data_type.is_decimal()) {
            DataType::Decimal(0, 0)
        } else {
            DataType::Float64
        }),
        "SQRT" | "POWER" | "POW" | "LN" | "LOG" | "EXP" | "PI" | "COSINE_SIMILARITY"
        | "L2_DISTANCE" | "COSINE_DISTANCE" | "VECTOR_DISTANCE" => Ok(DataType::Float64),
        "ROUND" | "FLOOR" | "CEIL" | "CEILING" | "TRUNC" => {
            Ok(if args.first().is_some_and(|a| a.data_type.is_decimal()) {
                DataType::Decimal(0, 0)
            } else {
                DataType::Float64
            })
        }
        "MOD" => {
            let a = args
                .first()
                .map(|x| &x.data_type)
                .unwrap_or(&DataType::Int64);
            let b = args
                .get(1)
                .map(|x| &x.data_type)
                .unwrap_or(&DataType::Int64);
            Ok(DataType::promote_numeric(a, b))
        }
        "SIGN" => Ok(DataType::Int32),
        "ABS" | "MIN" | "MAX" | "NULLIF" => Ok(args
            .first()
            .map(|a| a.data_type.clone())
            .unwrap_or(DataType::Text)),
        "IF" => {
            if args.len() != 3 {
                return Err(dql_err!(
                    ErrorCode::PlannerError,
                    "planner::func",
                    "IF() requires exactly 3 arguments (condition, then_expr, else_expr)"
                ));
            }
            let chosen = if !matches!(args[1].expr, BoundExpr::Literal(ScalarValue::Null)) {
                &args[1].data_type
            } else {
                &args[2].data_type
            };
            Ok(chosen.clone())
        }
        "COALESCE" | "IFNULL" | "GREATEST" | "LEAST" => Ok(args
            .iter()
            .find(|a| !matches!(a.expr, BoundExpr::Literal(ScalarValue::Null)))
            .or_else(|| args.first())
            .map(|a| a.data_type.clone())
            .unwrap_or(DataType::Text)),
        "UPPER" | "LOWER" | "SUBSTR" | "SUBSTRING" | "TRIM" | "LTRIM" | "RTRIM" | "REPLACE"
        | "CONCAT" | "CONCAT_WS" | "LEFT" | "RIGHT" | "REPEAT" | "REVERSE" | "LPAD" | "RPAD"
        | "SPLIT_PART" | "STRING_AGG" | "VERSION" | "CURRENT_USER" => Ok(DataType::Text),
        "NOW" | "CURRENT_TIMESTAMP" => Ok(DataType::Timestamp),
        "CURRENT_DATE" => Ok(DataType::Date),
        _ => Err(dql_err!(
            ErrorCode::Unsupported,
            "planner::func",
            "unsupported function {}",
            name
        )),
    }
}

fn infer_expr_name(expr: &Expr, idx: usize) -> (Option<String>, String) {
    match expr {
        Expr::ColumnRef(cr) if cr.parts.len() == 1 => (None, cr.parts[0].clone()),
        Expr::ColumnRef(cr) if cr.parts.len() == 2 => {
            (Some(cr.parts[0].clone()), cr.parts[1].clone())
        }
        Expr::FuncCall(c) => (None, c.name.to_ascii_lowercase()),
        Expr::Window(w) => (None, w.func.name.to_ascii_lowercase()),
        _ => (None, format!("col_{}", idx + 1)),
    }
}

fn literal_int_rank(v: &ScalarValue) -> Option<u8> {
    match v {
        ScalarValue::Int8(_) => Some(1),
        ScalarValue::Int16(_) => Some(2),
        ScalarValue::Int32(_) => Some(3),
        ScalarValue::Int64(_) => Some(4),
        _ => None,
    }
}

/// Constant folding optimization pass: evaluates pure literal arithmetic & boolean simplifications at compile time!
fn fold_constants(typed: TypedExpr) -> TypedExpr {
    match typed.expr {
        BoundExpr::Binary { left, op, right } => {
            let l = fold_constants(TypedExpr {
                expr: *left,
                data_type: typed.data_type.clone(),
                nullable: typed.nullable,
            });
            let r = fold_constants(TypedExpr {
                expr: *right,
                data_type: typed.data_type.clone(),
                nullable: typed.nullable,
            });
            // Boolean identities
            if op == BinaryOperator::And {
                if matches!(l.expr, BoundExpr::Literal(ScalarValue::Bool(true))) {
                    return r;
                }
                if matches!(r.expr, BoundExpr::Literal(ScalarValue::Bool(true))) {
                    return l;
                }
                if matches!(l.expr, BoundExpr::Literal(ScalarValue::Bool(false)))
                    || matches!(r.expr, BoundExpr::Literal(ScalarValue::Bool(false)))
                {
                    return TypedExpr {
                        expr: BoundExpr::Literal(ScalarValue::Bool(false)),
                        data_type: DataType::Bool,
                        nullable: false,
                    };
                }
            }
            if op == BinaryOperator::Or {
                if matches!(l.expr, BoundExpr::Literal(ScalarValue::Bool(false))) {
                    return r;
                }
                if matches!(r.expr, BoundExpr::Literal(ScalarValue::Bool(false))) {
                    return l;
                }
                if matches!(l.expr, BoundExpr::Literal(ScalarValue::Bool(true)))
                    || matches!(r.expr, BoundExpr::Literal(ScalarValue::Bool(true)))
                {
                    return TypedExpr {
                        expr: BoundExpr::Literal(ScalarValue::Bool(true)),
                        data_type: DataType::Bool,
                        nullable: false,
                    };
                }
            }
            // Fold pure numeric literal ops (preserving exact integer width and decimal exactness;
            // overflowing or div-by-zero ops are intentionally left unfolded so runtime raises 22003/22012).
            if let (BoundExpr::Literal(lv), BoundExpr::Literal(rv)) = (&l.expr, &r.expr) {
                if let (Some(lr), Some(rr)) = (literal_int_rank(lv), literal_int_rank(rv)) {
                    let rank = lr.max(rr);
                    let a = lv.as_i64().unwrap();
                    let b = rv.as_i64().unwrap();
                    let raw = match op {
                        BinaryOperator::Add => a.checked_add(b),
                        BinaryOperator::Sub => a.checked_sub(b),
                        BinaryOperator::Mul => a.checked_mul(b),
                        BinaryOperator::Div if b != 0 => a.checked_div(b),
                        BinaryOperator::Mod if b != 0 => a.checked_rem(b),
                        _ => None,
                    };
                    if let Some(res) = raw {
                        let wrapped = match rank {
                            1 => i8::try_from(res)
                                .ok()
                                .map(|v| (ScalarValue::Int8(v), DataType::Int8)),
                            2 => i16::try_from(res)
                                .ok()
                                .map(|v| (ScalarValue::Int16(v), DataType::Int16)),
                            3 => i32::try_from(res)
                                .ok()
                                .map(|v| (ScalarValue::Int32(v), DataType::Int32)),
                            _ => Some((ScalarValue::Int64(res), DataType::Int64)),
                        };
                        if let Some((val, dt)) = wrapped {
                            return TypedExpr {
                                expr: BoundExpr::Literal(val),
                                data_type: dt,
                                nullable: false,
                            };
                        }
                    }
                } else {
                    let any_float = matches!(
                        (lv, rv),
                        (ScalarValue::Float32(_) | ScalarValue::Float64(_), _)
                            | (_, ScalarValue::Float32(_) | ScalarValue::Float64(_))
                    );
                    let any_decimal = matches!(
                        (lv, rv),
                        (ScalarValue::Decimal(_, _), _) | (_, ScalarValue::Decimal(_, _))
                    );
                    if any_decimal
                        && !any_float
                        && let (Some((m1, s1)), Some((m2, s2))) = (lv.as_decimal(), rv.as_decimal())
                    {
                        let folded = match op {
                            BinaryOperator::Add => crate::types::decimal_add(m1, s1, m2, s2).ok(),
                            BinaryOperator::Sub => crate::types::decimal_sub(m1, s1, m2, s2).ok(),
                            BinaryOperator::Mul => crate::types::decimal_mul(m1, s1, m2, s2).ok(),
                            BinaryOperator::Div => crate::types::decimal_div(m1, s1, m2, s2).ok(),
                            BinaryOperator::Mod => crate::types::decimal_rem(m1, s1, m2, s2).ok(),
                            _ => None,
                        };
                        if let Some((m, s)) = folded {
                            return TypedExpr {
                                expr: BoundExpr::Literal(ScalarValue::Decimal(m, s)),
                                data_type: DataType::Decimal(0, 0),
                                nullable: false,
                            };
                        }
                    }
                }
            }
            TypedExpr {
                expr: BoundExpr::Binary {
                    left: Box::new(l.expr),
                    op,
                    right: Box::new(r.expr),
                },
                data_type: typed.data_type,
                nullable: typed.nullable,
            }
        }
        BoundExpr::Unary { op, expr } => {
            let inner = fold_constants(TypedExpr {
                expr: *expr,
                data_type: typed.data_type.clone(),
                nullable: typed.nullable,
            });
            if let BoundExpr::Literal(v) = &inner.expr {
                match (op, v) {
                    (UnaryOperator::Minus, ScalarValue::Int8(n)) => {
                        if let Some(neg) = n.checked_neg() {
                            return TypedExpr {
                                expr: BoundExpr::Literal(ScalarValue::Int8(neg)),
                                data_type: DataType::Int8,
                                nullable: false,
                            };
                        }
                    }
                    (UnaryOperator::Minus, ScalarValue::Int16(n)) => {
                        if let Some(neg) = n.checked_neg() {
                            return TypedExpr {
                                expr: BoundExpr::Literal(ScalarValue::Int16(neg)),
                                data_type: DataType::Int16,
                                nullable: false,
                            };
                        }
                    }
                    (UnaryOperator::Minus, ScalarValue::Int32(n)) => {
                        if let Some(neg) = n.checked_neg() {
                            return TypedExpr {
                                expr: BoundExpr::Literal(ScalarValue::Int32(neg)),
                                data_type: DataType::Int32,
                                nullable: false,
                            };
                        }
                    }
                    (UnaryOperator::Minus, ScalarValue::Int64(n)) => {
                        if let Some(neg) = n.checked_neg() {
                            return TypedExpr {
                                expr: BoundExpr::Literal(ScalarValue::Int64(neg)),
                                data_type: DataType::Int64,
                                nullable: false,
                            };
                        }
                    }
                    (UnaryOperator::Minus, ScalarValue::Float32(f)) => {
                        return TypedExpr {
                            expr: BoundExpr::Literal(ScalarValue::Float32(-f)),
                            data_type: DataType::Float32,
                            nullable: false,
                        };
                    }
                    (UnaryOperator::Minus, ScalarValue::Float64(f)) => {
                        return TypedExpr {
                            expr: BoundExpr::Literal(ScalarValue::Float64(-f)),
                            data_type: DataType::Float64,
                            nullable: false,
                        };
                    }
                    (UnaryOperator::Minus, ScalarValue::Decimal(m, s)) => {
                        if let Some(neg) = m.checked_neg() {
                            return TypedExpr {
                                expr: BoundExpr::Literal(ScalarValue::Decimal(neg, *s)),
                                data_type: DataType::Decimal(0, 0),
                                nullable: false,
                            };
                        }
                    }
                    (UnaryOperator::Not, ScalarValue::Bool(b)) => {
                        return TypedExpr {
                            expr: BoundExpr::Literal(ScalarValue::Bool(!b)),
                            data_type: DataType::Bool,
                            nullable: false,
                        };
                    }
                    _ => {}
                }
            }
            TypedExpr {
                expr: BoundExpr::Unary {
                    op,
                    expr: Box::new(inner.expr),
                },
                data_type: typed.data_type,
                nullable: typed.nullable,
            }
        }
        other => TypedExpr {
            expr: other,
            data_type: typed.data_type,
            nullable: typed.nullable,
        },
    }
}

fn split_conjuncts(expr: TypedExpr) -> Vec<TypedExpr> {
    match expr.expr {
        BoundExpr::Binary {
            left,
            op: BinaryOperator::And,
            right,
        } => {
            let mut out = split_conjuncts(TypedExpr {
                expr: *left,
                data_type: DataType::Bool,
                nullable: expr.nullable,
            });
            out.extend(split_conjuncts(TypedExpr {
                expr: *right,
                data_type: DataType::Bool,
                nullable: expr.nullable,
            }));
            out
        }
        other => vec![TypedExpr {
            expr: other,
            data_type: expr.data_type,
            nullable: expr.nullable,
        }],
    }
}

fn combine_conjuncts(parts: Vec<TypedExpr>) -> Option<TypedExpr> {
    let mut iter = parts.into_iter();
    let mut acc = iter.next()?;
    for next in iter {
        acc = TypedExpr {
            expr: BoundExpr::Binary {
                left: Box::new(acc.expr),
                op: BinaryOperator::And,
                right: Box::new(next.expr),
            },
            data_type: DataType::Bool,
            nullable: acc.nullable || next.nullable,
        };
    }
    Some(acc)
}

fn merge_predicates(existing: Option<TypedExpr>, new_pred: TypedExpr) -> TypedExpr {
    match existing {
        None => new_pred,
        Some(prev) => TypedExpr {
            expr: BoundExpr::Binary {
                left: Box::new(prev.expr),
                op: BinaryOperator::And,
                right: Box::new(new_pred.expr),
            },
            data_type: DataType::Bool,
            nullable: prev.nullable || new_pred.nullable,
        },
    }
}

fn extract_col_lit_cmp(expr: &BoundExpr) -> Option<(usize, BinaryOperator, ScalarValue)> {
    let BoundExpr::Binary { left, op, right } = expr else {
        return None;
    };
    if !matches!(
        op,
        BinaryOperator::Eq
            | BinaryOperator::Lt
            | BinaryOperator::Lte
            | BinaryOperator::Gt
            | BinaryOperator::Gte
    ) {
        return None;
    }
    match (left.as_ref(), right.as_ref()) {
        (BoundExpr::Column(c), BoundExpr::Literal(v)) => Some((*c, *op, v.clone())),
        (BoundExpr::Literal(v), BoundExpr::Column(c)) => {
            let flipped = match op {
                BinaryOperator::Eq => BinaryOperator::Eq,
                BinaryOperator::Lt => BinaryOperator::Gt,
                BinaryOperator::Lte => BinaryOperator::Gte,
                BinaryOperator::Gt => BinaryOperator::Lt,
                BinaryOperator::Gte => BinaryOperator::Lte,
                _ => unreachable!(),
            };
            Some((*c, flipped, v.clone()))
        }
        _ => None,
    }
}

/// Cast a literal to an indexed column's type only when the cast is exact and lossless
/// (never truncating floats like `5.5` into `5`, overflowing ints, or matching NULL/NaN).
fn lossless_cast_for_index(lit: &ScalarValue, target: &DataType) -> Option<ScalarValue> {
    if lit.is_null() {
        return None;
    }
    if matches!(lit, ScalarValue::Float32(f) if f.is_nan())
        || matches!(lit, ScalarValue::Float64(f) if f.is_nan())
    {
        return None;
    }
    let casted = lit.cast_to(target).ok()?;
    if casted.compare(lit).ok()? == std::cmp::Ordering::Equal {
        Some(casted)
    } else {
        None
    }
}

fn tighten_low(current: Bound<CompositeKey>, next: Bound<CompositeKey>) -> Bound<CompositeKey> {
    match (&current, &next) {
        (Bound::Unbounded, _) => next,
        (_, Bound::Unbounded) => current,
        (Bound::Included(a), Bound::Included(b)) => {
            if b > a {
                next
            } else {
                current
            }
        }
        (Bound::Included(a), Bound::Excluded(b)) => {
            if b >= a {
                next
            } else {
                current
            }
        }
        (Bound::Excluded(a), Bound::Included(b)) | (Bound::Excluded(a), Bound::Excluded(b)) => {
            if b > a { next } else { current }
        }
    }
}

fn tighten_high(current: Bound<CompositeKey>, next: Bound<CompositeKey>) -> Bound<CompositeKey> {
    match (&current, &next) {
        (Bound::Unbounded, _) => next,
        (_, Bound::Unbounded) => current,
        (Bound::Included(a), Bound::Included(b)) => {
            if b < a {
                next
            } else {
                current
            }
        }
        (Bound::Included(a), Bound::Excluded(b)) => {
            if b <= a {
                next
            } else {
                current
            }
        }
        (Bound::Excluded(a), Bound::Included(b)) | (Bound::Excluded(a), Bound::Excluded(b)) => {
            if b < a { next } else { current }
        }
    }
}

/// Extract an equi-join key pair `(left_expr, right_expr)` where `left_expr` only references
/// columns `< left_len` and `right_expr` only references columns `>= left_len` (re-indexed to 0..right_len).
fn extract_equi_join_pair(pred: &TypedExpr, left_len: usize) -> Option<(TypedExpr, TypedExpr)> {
    let BoundExpr::Binary {
        left,
        op: BinaryOperator::Eq,
        right,
    } = &pred.expr
    else {
        return None;
    };
    let l_refs = collect_column_refs(left);
    let r_refs = collect_column_refs(right);
    if l_refs.is_empty() || r_refs.is_empty() {
        return None;
    }
    if l_refs.iter().all(|&c| c < left_len) && r_refs.iter().all(|&c| c >= left_len) {
        let lk = TypedExpr {
            expr: *left.clone(),
            data_type: DataType::Int64,
            nullable: true,
        };
        let rk = TypedExpr {
            expr: shift_bound_expr(right, -(left_len as isize)),
            data_type: DataType::Int64,
            nullable: true,
        };
        Some((lk, rk))
    } else if r_refs.iter().all(|&c| c < left_len) && l_refs.iter().all(|&c| c >= left_len) {
        let lk = TypedExpr {
            expr: *right.clone(),
            data_type: DataType::Int64,
            nullable: true,
        };
        let rk = TypedExpr {
            expr: shift_bound_expr(left, -(left_len as isize)),
            data_type: DataType::Int64,
            nullable: true,
        };
        Some((lk, rk))
    } else {
        None
    }
}

fn collect_column_refs(expr: &BoundExpr) -> Vec<usize> {
    let mut out = Vec::new();
    fn visit(e: &BoundExpr, out: &mut Vec<usize>) {
        match e {
            BoundExpr::Column(i) => out.push(*i),
            BoundExpr::Binary { left, right, .. } => {
                visit(left, out);
                visit(right, out);
            }
            BoundExpr::Unary { expr, .. } | BoundExpr::Cast { expr, .. } => visit(expr, out),
            BoundExpr::FuncCall { args, .. } => {
                for a in args {
                    visit(a, out);
                }
            }
            BoundExpr::Between {
                expr, low, high, ..
            } => {
                visit(expr, out);
                visit(low, out);
                visit(high, out);
            }
            BoundExpr::InList { expr, list, .. } => {
                visit(expr, out);
                for i in list {
                    visit(i, out);
                }
            }
            BoundExpr::InSubquery { expr, subquery, .. } => {
                visit(expr, out);
                collect_outer_refs_in_plan(subquery, 0, out);
            }
            BoundExpr::ScalarSubquery(subquery) | BoundExpr::Exists { subquery, .. } => {
                collect_outer_refs_in_plan(subquery, 0, out);
            }
            BoundExpr::Case {
                operand,
                when_clauses,
                else_clause,
            } => {
                if let Some(o) = operand {
                    visit(o, out);
                }
                for (w, t) in when_clauses {
                    visit(w, out);
                    visit(t, out);
                }
                if let Some(el) = else_clause {
                    visit(el, out);
                }
            }
            BoundExpr::OuterColumn { .. } | BoundExpr::Literal(_) | BoundExpr::Wildcard => {}
        }
    }
    visit(expr, &mut out);
    out
}

fn shift_typed_expr(typed: &TypedExpr, delta: isize) -> TypedExpr {
    TypedExpr {
        expr: shift_bound_expr(&typed.expr, delta),
        data_type: typed.data_type.clone(),
        nullable: typed.nullable,
    }
}

fn shift_bound_expr(expr: &BoundExpr, delta: isize) -> BoundExpr {
    match expr {
        BoundExpr::Column(i) => BoundExpr::Column((*i as isize + delta) as usize),
        BoundExpr::Binary { left, op, right } => BoundExpr::Binary {
            left: Box::new(shift_bound_expr(left, delta)),
            op: *op,
            right: Box::new(shift_bound_expr(right, delta)),
        },
        BoundExpr::Unary { op, expr } => BoundExpr::Unary {
            op: *op,
            expr: Box::new(shift_bound_expr(expr, delta)),
        },
        BoundExpr::FuncCall {
            name,
            distinct,
            args,
        } => BoundExpr::FuncCall {
            name: name.clone(),
            distinct: *distinct,
            args: args.iter().map(|a| shift_bound_expr(a, delta)).collect(),
        },
        BoundExpr::Cast {
            expr,
            data_type,
            max_len,
        } => BoundExpr::Cast {
            expr: Box::new(shift_bound_expr(expr, delta)),
            data_type: data_type.clone(),
            max_len: *max_len,
        },
        BoundExpr::Between {
            expr,
            low,
            high,
            negated,
        } => BoundExpr::Between {
            expr: Box::new(shift_bound_expr(expr, delta)),
            low: Box::new(shift_bound_expr(low, delta)),
            high: Box::new(shift_bound_expr(high, delta)),
            negated: *negated,
        },
        BoundExpr::InList {
            expr,
            list,
            negated,
        } => BoundExpr::InList {
            expr: Box::new(shift_bound_expr(expr, delta)),
            list: list.iter().map(|i| shift_bound_expr(i, delta)).collect(),
            negated: *negated,
        },
        BoundExpr::InSubquery {
            expr,
            subquery,
            negated,
        } => BoundExpr::InSubquery {
            expr: Box::new(shift_bound_expr(expr, delta)),
            subquery: Box::new(shift_outer_refs_in_plan(subquery, 0, delta)),
            negated: *negated,
        },
        BoundExpr::ScalarSubquery(subquery) => {
            BoundExpr::ScalarSubquery(Box::new(shift_outer_refs_in_plan(subquery, 0, delta)))
        }
        BoundExpr::Exists { subquery, negated } => BoundExpr::Exists {
            subquery: Box::new(shift_outer_refs_in_plan(subquery, 0, delta)),
            negated: *negated,
        },
        BoundExpr::Case {
            operand,
            when_clauses,
            else_clause,
        } => BoundExpr::Case {
            operand: operand
                .as_ref()
                .map(|o| Box::new(shift_bound_expr(o, delta))),
            when_clauses: when_clauses
                .iter()
                .map(|(w, t)| (shift_bound_expr(w, delta), shift_bound_expr(t, delta)))
                .collect(),
            else_clause: else_clause
                .as_ref()
                .map(|e| Box::new(shift_bound_expr(e, delta))),
        },
        other => other.clone(),
    }
}

/// Top-down Projection Pruning optimization pass.
/// Eliminates unused columns from `SeqScan`, `IndexScan`, `HashJoin`, `NestedLoopJoin`, `Project`,
/// `Filter`, `HashAggregate`, `Window`, `Sort`, `TopN`, `Limit`, and `CteScan` so storage scans
/// skip unneeded columns (avoiding String/Vec allocations and unnecessary copies during OLAP/joins).
fn prune_projections(plan: PhysicalPlan) -> PhysicalPlan {
    let needed = vec![true; plan.schema().len()];
    let (pruned, _) = prune_plan(plan, &needed);
    pruned
}

fn mark_refs(expr: &BoundExpr, needed: &mut [bool]) {
    for idx in collect_column_refs(expr) {
        if idx < needed.len() {
            needed[idx] = true;
        }
    }
}

fn remap_schema(
    old_schema: Vec<OutputColumn>,
    remap: &[Option<usize>],
    new_len: usize,
) -> Vec<OutputColumn> {
    let mut out: Vec<Option<OutputColumn>> = vec![None; new_len];
    for (old_i, col) in old_schema.into_iter().enumerate() {
        if let Some(new_i) = remap[old_i] {
            out[new_i] = Some(col);
        }
    }
    out.into_iter().map(Option::unwrap).collect()
}

fn prune_plan(plan: PhysicalPlan, needed: &[bool]) -> (PhysicalPlan, Vec<Option<usize>>) {
    match plan {
        PhysicalPlan::SeqScan {
            table_id,
            table_name,
            alias,
            schema,
            projection,
            predicate,
            estimated_rows,
            cost,
        } => {
            let mut keep = needed.to_vec();
            if let Some(pred) = &predicate {
                mark_refs(&pred.expr, &mut keep);
            }
            let mut remap = vec![None; schema.len()];
            let mut new_schema = Vec::new();
            let mut new_projection = Vec::new();
            for (old_i, (col, &orig_ord)) in schema.into_iter().zip(projection.iter()).enumerate() {
                if keep[old_i] {
                    remap[old_i] = Some(new_schema.len());
                    new_schema.push(col);
                    new_projection.push(orig_ord);
                }
            }
            let new_predicate = predicate.map(|p| remap_typed_expr(&p, &remap));
            (
                PhysicalPlan::SeqScan {
                    table_id,
                    table_name,
                    alias,
                    schema: new_schema,
                    projection: new_projection,
                    predicate: new_predicate,
                    estimated_rows,
                    cost,
                },
                remap,
            )
        }
        PhysicalPlan::IndexScan {
            index_name,
            table_id,
            table_name,
            alias,
            schema,
            projection,
            bounds,
            residual_predicate,
            estimated_rows,
            cost,
        } => {
            let mut keep = needed.to_vec();
            if let Some(pred) = &residual_predicate {
                mark_refs(&pred.expr, &mut keep);
            }
            let mut remap = vec![None; schema.len()];
            let mut new_schema = Vec::new();
            let mut new_projection = Vec::new();
            for (old_i, (col, &orig_ord)) in schema.into_iter().zip(projection.iter()).enumerate() {
                if keep[old_i] {
                    remap[old_i] = Some(new_schema.len());
                    new_schema.push(col);
                    new_projection.push(orig_ord);
                }
            }
            let new_residual = residual_predicate.map(|p| remap_typed_expr(&p, &remap));
            (
                PhysicalPlan::IndexScan {
                    index_name,
                    table_id,
                    table_name,
                    alias,
                    schema: new_schema,
                    projection: new_projection,
                    bounds,
                    residual_predicate: new_residual,
                    estimated_rows,
                    cost,
                },
                remap,
            )
        }
        PhysicalPlan::Filter {
            input,
            predicate,
            schema,
            estimated_rows,
            cost,
        } => {
            let mut child_needed = needed.to_vec();
            mark_refs(&predicate.expr, &mut child_needed);
            let (new_input, child_remap) = prune_plan(*input, &child_needed);
            let new_pred = remap_typed_expr(&predicate, &child_remap);
            let new_schema = remap_schema(schema, &child_remap, new_input.schema().len());
            (
                PhysicalPlan::Filter {
                    input: Box::new(new_input),
                    predicate: new_pred,
                    schema: new_schema,
                    estimated_rows,
                    cost,
                },
                child_remap,
            )
        }
        PhysicalPlan::Project {
            input,
            expressions,
            schema,
            estimated_rows,
            cost,
        } => {
            let mut remap = vec![None; schema.len()];
            let mut kept_exprs = Vec::new();
            let mut kept_schema = Vec::new();
            let mut child_needed = vec![false; input.schema().len()];
            for (old_i, (expr, col)) in expressions.into_iter().zip(schema).enumerate() {
                if needed[old_i] {
                    remap[old_i] = Some(kept_exprs.len());
                    mark_refs(&expr.expr, &mut child_needed);
                    kept_exprs.push(expr);
                    kept_schema.push(col);
                }
            }
            let (new_input, child_remap) = prune_plan(*input, &child_needed);
            let new_exprs = kept_exprs
                .into_iter()
                .map(|e| remap_typed_expr(&e, &child_remap))
                .collect();
            (
                PhysicalPlan::Project {
                    input: Box::new(new_input),
                    expressions: new_exprs,
                    schema: kept_schema,
                    estimated_rows,
                    cost,
                },
                remap,
            )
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
            estimated_rows,
            cost,
            reason,
        } => {
            let left_len = left.schema().len();
            let right_len = right.schema().len();
            let mut left_needed = needed[..left_len].to_vec();
            let mut right_needed = needed[left_len..left_len + right_len].to_vec();
            for lk in &left_keys {
                mark_refs(&lk.expr, &mut left_needed);
            }
            for rk in &right_keys {
                mark_refs(&rk.expr, &mut right_needed);
            }
            if let Some(res) = &residual_condition {
                for idx in collect_column_refs(&res.expr) {
                    if idx < left_len {
                        left_needed[idx] = true;
                    } else if idx - left_len < right_len {
                        right_needed[idx - left_len] = true;
                    }
                }
            }
            let (new_left, left_remap) = prune_plan(*left, &left_needed);
            let (new_right, right_remap) = prune_plan(*right, &right_needed);
            let new_left_len = new_left.schema().len();
            let new_total = new_left_len + new_right.schema().len();
            let mut combined_remap = Vec::with_capacity(left_len + right_len);
            combined_remap.extend(left_remap.iter().copied());
            combined_remap.extend(right_remap.iter().map(|o| o.map(|i| new_left_len + i)));
            let new_left_keys = left_keys
                .into_iter()
                .map(|k| remap_typed_expr(&k, &left_remap))
                .collect();
            let new_right_keys = right_keys
                .into_iter()
                .map(|k| remap_typed_expr(&k, &right_remap))
                .collect();
            let new_residual = residual_condition.map(|r| remap_typed_expr(&r, &combined_remap));
            let new_schema = remap_schema(schema, &combined_remap, new_total);
            (
                PhysicalPlan::HashJoin {
                    left: Box::new(new_left),
                    right: Box::new(new_right),
                    join_type,
                    build_left,
                    left_keys: new_left_keys,
                    right_keys: new_right_keys,
                    residual_condition: new_residual,
                    early_limit,
                    schema: new_schema,
                    estimated_rows,
                    cost,
                    reason,
                },
                combined_remap,
            )
        }
        PhysicalPlan::NestedLoopJoin {
            left,
            right,
            join_type,
            condition,
            early_limit,
            schema,
            estimated_rows,
            cost,
            reason,
        } => {
            let left_len = left.schema().len();
            let right_len = right.schema().len();
            let mut left_needed = needed[..left_len].to_vec();
            let mut right_needed = needed[left_len..left_len + right_len].to_vec();
            if let Some(cond) = &condition {
                for idx in collect_column_refs(&cond.expr) {
                    if idx < left_len {
                        left_needed[idx] = true;
                    } else if idx - left_len < right_len {
                        right_needed[idx - left_len] = true;
                    }
                }
            }
            let (new_left, left_remap) = prune_plan(*left, &left_needed);
            let (new_right, right_remap) = prune_plan(*right, &right_needed);
            let new_left_len = new_left.schema().len();
            let new_total = new_left_len + new_right.schema().len();
            let mut combined_remap = Vec::with_capacity(left_len + right_len);
            combined_remap.extend(left_remap.iter().copied());
            combined_remap.extend(right_remap.iter().map(|o| o.map(|i| new_left_len + i)));
            let new_cond = condition.map(|c| remap_typed_expr(&c, &combined_remap));
            let new_schema = remap_schema(schema, &combined_remap, new_total);
            (
                PhysicalPlan::NestedLoopJoin {
                    left: Box::new(new_left),
                    right: Box::new(new_right),
                    join_type,
                    condition: new_cond,
                    early_limit,
                    schema: new_schema,
                    estimated_rows,
                    cost,
                    reason,
                },
                combined_remap,
            )
        }
        PhysicalPlan::HashAggregate {
            input,
            group_keys,
            aggregates,
            having,
            schema,
            estimated_rows,
            cost,
        } => {
            let mut child_needed = vec![false; input.schema().len()];
            for gk in &group_keys {
                mark_refs(&gk.expr, &mut child_needed);
            }
            for agg in &aggregates {
                for a in &agg.args {
                    mark_refs(&a.expr, &mut child_needed);
                }
            }
            let (new_input, child_remap) = prune_plan(*input, &child_needed);
            let new_group_keys = group_keys
                .into_iter()
                .map(|g| remap_typed_expr(&g, &child_remap))
                .collect();
            let new_aggregates = aggregates
                .into_iter()
                .map(|mut a| {
                    a.args = a
                        .args
                        .into_iter()
                        .map(|arg| remap_typed_expr(&arg, &child_remap))
                        .collect();
                    a
                })
                .collect();
            let remap: Vec<Option<usize>> = (0..schema.len()).map(Some).collect();
            (
                PhysicalPlan::HashAggregate {
                    input: Box::new(new_input),
                    group_keys: new_group_keys,
                    aggregates: new_aggregates,
                    having,
                    schema,
                    estimated_rows,
                    cost,
                },
                remap,
            )
        }
        PhysicalPlan::Window {
            input,
            windows,
            schema,
            estimated_rows,
            cost,
        } => {
            let in_len = input.schema().len();
            let mut child_needed = needed[..in_len].to_vec();
            for w in &windows {
                for a in &w.args {
                    mark_refs(&a.expr, &mut child_needed);
                }
                for p in &w.partition_by {
                    mark_refs(&p.expr, &mut child_needed);
                }
                for o in &w.order_by {
                    mark_refs(&o.expr.expr, &mut child_needed);
                }
            }
            let (new_input, child_remap) = prune_plan(*input, &child_needed);
            let new_in_len = new_input.schema().len();
            let new_windows = windows
                .into_iter()
                .map(|mut w| {
                    w.args = w
                        .args
                        .into_iter()
                        .map(|a| remap_typed_expr(&a, &child_remap))
                        .collect();
                    w.partition_by = w
                        .partition_by
                        .into_iter()
                        .map(|p| remap_typed_expr(&p, &child_remap))
                        .collect();
                    w.order_by = w
                        .order_by
                        .into_iter()
                        .map(|mut o| {
                            o.expr = remap_typed_expr(&o.expr, &child_remap);
                            o
                        })
                        .collect();
                    w
                })
                .collect();
            let win_count = schema.len() - in_len;
            let mut remap = child_remap;
            for wi in 0..win_count {
                remap.push(Some(new_in_len + wi));
            }
            let new_schema = remap_schema(schema, &remap, new_in_len + win_count);
            (
                PhysicalPlan::Window {
                    input: Box::new(new_input),
                    windows: new_windows,
                    schema: new_schema,
                    estimated_rows,
                    cost,
                },
                remap,
            )
        }
        PhysicalPlan::Sort {
            input,
            items,
            schema,
            estimated_rows,
            cost,
        } => {
            let mut child_needed = needed.to_vec();
            for it in &items {
                mark_refs(&it.expr.expr, &mut child_needed);
            }
            let (new_input, child_remap) = prune_plan(*input, &child_needed);
            let new_items = items
                .into_iter()
                .map(|mut it| {
                    it.expr = remap_typed_expr(&it.expr, &child_remap);
                    it
                })
                .collect();
            let new_schema = remap_schema(schema, &child_remap, new_input.schema().len());
            (
                PhysicalPlan::Sort {
                    input: Box::new(new_input),
                    items: new_items,
                    schema: new_schema,
                    estimated_rows,
                    cost,
                },
                child_remap,
            )
        }
        PhysicalPlan::TopN {
            input,
            items,
            limit,
            offset,
            schema,
            estimated_rows,
            cost,
        } => {
            let mut child_needed = needed.to_vec();
            for it in &items {
                mark_refs(&it.expr.expr, &mut child_needed);
            }
            let (new_input, child_remap) = prune_plan(*input, &child_needed);
            let new_items = items
                .into_iter()
                .map(|mut it| {
                    it.expr = remap_typed_expr(&it.expr, &child_remap);
                    it
                })
                .collect();
            let new_schema = remap_schema(schema, &child_remap, new_input.schema().len());
            (
                PhysicalPlan::TopN {
                    input: Box::new(new_input),
                    items: new_items,
                    limit,
                    offset,
                    schema: new_schema,
                    estimated_rows,
                    cost,
                },
                child_remap,
            )
        }
        PhysicalPlan::Limit {
            input,
            limit,
            offset,
            schema,
            estimated_rows,
            cost,
        } => {
            let (new_input, child_remap) = prune_plan(*input, needed);
            let new_schema = remap_schema(schema, &child_remap, new_input.schema().len());
            (
                PhysicalPlan::Limit {
                    input: Box::new(new_input),
                    limit,
                    offset,
                    schema: new_schema,
                    estimated_rows,
                    cost,
                },
                child_remap,
            )
        }
        PhysicalPlan::CteScan {
            cte_name,
            alias,
            plan,
            schema,
            estimated_rows,
            cost,
        } => {
            let (new_plan, child_remap) = prune_plan(*plan, needed);
            let new_schema = remap_schema(schema, &child_remap, new_plan.schema().len());
            (
                PhysicalPlan::CteScan {
                    cte_name,
                    alias,
                    plan: Box::new(new_plan),
                    schema: new_schema,
                    estimated_rows,
                    cost,
                },
                child_remap,
            )
        }
        PhysicalPlan::Distinct {
            input,
            schema,
            estimated_rows,
            cost,
        } => {
            let all_true = vec![true; input.schema().len()];
            let (new_input, _) = prune_plan(*input, &all_true);
            let remap = (0..schema.len()).map(Some).collect();
            (
                PhysicalPlan::Distinct {
                    input: Box::new(new_input),
                    schema,
                    estimated_rows,
                    cost,
                },
                remap,
            )
        }
        PhysicalPlan::SetOp {
            op,
            left,
            right,
            schema,
            estimated_rows,
            cost,
        } => {
            let left_all = vec![true; left.schema().len()];
            let right_all = vec![true; right.schema().len()];
            let (new_left, _) = prune_plan(*left, &left_all);
            let (new_right, _) = prune_plan(*right, &right_all);
            let remap = (0..schema.len()).map(Some).collect();
            (
                PhysicalPlan::SetOp {
                    op,
                    left: Box::new(new_left),
                    right: Box::new(new_right),
                    schema,
                    estimated_rows,
                    cost,
                },
                remap,
            )
        }
        other @ PhysicalPlan::Values { .. } => {
            let remap = (0..other.schema().len()).map(Some).collect();
            (other, remap)
        }
    }
}

fn remap_typed_expr(typed: &TypedExpr, remap: &[Option<usize>]) -> TypedExpr {
    TypedExpr {
        expr: remap_bound_expr(&typed.expr, remap),
        data_type: typed.data_type.clone(),
        nullable: typed.nullable,
    }
}

fn remap_bound_expr(expr: &BoundExpr, remap: &[Option<usize>]) -> BoundExpr {
    match expr {
        BoundExpr::Column(i) => {
            let mapped = remap
                .get(*i)
                .and_then(|o| *o)
                .expect("referenced column must remain in pruned schema");
            BoundExpr::Column(mapped)
        }
        BoundExpr::Binary { left, op, right } => BoundExpr::Binary {
            left: Box::new(remap_bound_expr(left, remap)),
            op: *op,
            right: Box::new(remap_bound_expr(right, remap)),
        },
        BoundExpr::Unary { op, expr } => BoundExpr::Unary {
            op: *op,
            expr: Box::new(remap_bound_expr(expr, remap)),
        },
        BoundExpr::FuncCall {
            name,
            distinct,
            args,
        } => BoundExpr::FuncCall {
            name: name.clone(),
            distinct: *distinct,
            args: args.iter().map(|a| remap_bound_expr(a, remap)).collect(),
        },
        BoundExpr::Cast {
            expr,
            data_type,
            max_len,
        } => BoundExpr::Cast {
            expr: Box::new(remap_bound_expr(expr, remap)),
            data_type: data_type.clone(),
            max_len: *max_len,
        },
        BoundExpr::Between {
            expr,
            low,
            high,
            negated,
        } => BoundExpr::Between {
            expr: Box::new(remap_bound_expr(expr, remap)),
            low: Box::new(remap_bound_expr(low, remap)),
            high: Box::new(remap_bound_expr(high, remap)),
            negated: *negated,
        },
        BoundExpr::InList {
            expr,
            list,
            negated,
        } => BoundExpr::InList {
            expr: Box::new(remap_bound_expr(expr, remap)),
            list: list.iter().map(|i| remap_bound_expr(i, remap)).collect(),
            negated: *negated,
        },
        BoundExpr::InSubquery {
            expr,
            subquery,
            negated,
        } => BoundExpr::InSubquery {
            expr: Box::new(remap_bound_expr(expr, remap)),
            subquery: Box::new(remap_outer_refs_in_plan(
                &prune_projections((**subquery).clone()),
                0,
                remap,
            )),
            negated: *negated,
        },
        BoundExpr::ScalarSubquery(sub) => BoundExpr::ScalarSubquery(Box::new(
            remap_outer_refs_in_plan(&prune_projections((**sub).clone()), 0, remap),
        )),
        BoundExpr::Exists { subquery, negated } => BoundExpr::Exists {
            subquery: Box::new(remap_outer_refs_in_plan(
                &prune_projections((**subquery).clone()),
                0,
                remap,
            )),
            negated: *negated,
        },
        BoundExpr::Case {
            operand,
            when_clauses,
            else_clause,
        } => BoundExpr::Case {
            operand: operand
                .as_ref()
                .map(|o| Box::new(remap_bound_expr(o, remap))),
            when_clauses: when_clauses
                .iter()
                .map(|(w, t)| (remap_bound_expr(w, remap), remap_bound_expr(t, remap)))
                .collect(),
            else_clause: else_clause
                .as_ref()
                .map(|e| Box::new(remap_bound_expr(e, remap))),
        },
        other => other.clone(),
    }
}

impl PhysicalPlan {
    /// Returns true if any expression inside this plan references an enclosing query's columns.
    pub fn has_outer_refs(&self) -> bool {
        let mut found = false;
        visit_plan_outer_refs(self, 0, &mut |depth, _| {
            if depth == 0 {
                found = true;
            }
        });
        found
    }

    /// Instantiate a correlated subquery plan for a specific outer row by substituting
    /// `OuterColumn { depth: 0, col_idx }` with `Literal(outer_row[col_idx])` and decrementing
    /// any deeper outer references (`depth > 0`) by 1.
    pub fn bind_outer_row(&self, outer_row: &[ScalarValue]) -> PhysicalPlan {
        transform_plan_outer_refs(self, 0, &|depth, col_idx, target_depth| {
            if depth == target_depth {
                BoundExpr::Literal(outer_row.get(col_idx).cloned().unwrap_or(ScalarValue::Null))
            } else if depth > target_depth {
                BoundExpr::OuterColumn {
                    depth: depth - 1,
                    col_idx,
                }
            } else {
                BoundExpr::OuterColumn { depth, col_idx }
            }
        })
    }
}

fn collect_outer_refs_in_plan(plan: &PhysicalPlan, target_depth: usize, out: &mut Vec<usize>) {
    visit_plan_outer_refs(plan, target_depth, &mut |depth, col_idx| {
        if depth == target_depth {
            out.push(col_idx);
        }
    });
}

fn shift_outer_refs_in_plan(
    plan: &PhysicalPlan,
    target_depth: usize,
    delta: isize,
) -> PhysicalPlan {
    transform_plan_outer_refs(plan, target_depth, &|depth, col_idx, cur_target| {
        if depth == cur_target {
            BoundExpr::OuterColumn {
                depth,
                col_idx: (col_idx as isize + delta) as usize,
            }
        } else {
            BoundExpr::OuterColumn { depth, col_idx }
        }
    })
}

fn remap_outer_refs_in_plan(
    plan: &PhysicalPlan,
    target_depth: usize,
    remap: &[Option<usize>],
) -> PhysicalPlan {
    transform_plan_outer_refs(plan, target_depth, &|depth, col_idx, cur_target| {
        if depth == cur_target {
            let mapped = remap
                .get(col_idx)
                .and_then(|o| *o)
                .expect("referenced outer column must remain in pruned schema");
            BoundExpr::OuterColumn {
                depth,
                col_idx: mapped,
            }
        } else {
            BoundExpr::OuterColumn { depth, col_idx }
        }
    })
}

fn visit_expr_outer_refs<F: FnMut(usize, usize)>(
    expr: &BoundExpr,
    target_depth: usize,
    cb: &mut F,
) {
    match expr {
        BoundExpr::OuterColumn { depth, col_idx } => cb(*depth, *col_idx),
        BoundExpr::Binary { left, right, .. } => {
            visit_expr_outer_refs(left, target_depth, cb);
            visit_expr_outer_refs(right, target_depth, cb);
        }
        BoundExpr::Unary { expr, .. } | BoundExpr::Cast { expr, .. } => {
            visit_expr_outer_refs(expr, target_depth, cb);
        }
        BoundExpr::FuncCall { args, .. } => {
            for a in args {
                visit_expr_outer_refs(a, target_depth, cb);
            }
        }
        BoundExpr::Between {
            expr, low, high, ..
        } => {
            visit_expr_outer_refs(expr, target_depth, cb);
            visit_expr_outer_refs(low, target_depth, cb);
            visit_expr_outer_refs(high, target_depth, cb);
        }
        BoundExpr::InList { expr, list, .. } => {
            visit_expr_outer_refs(expr, target_depth, cb);
            for item in list {
                visit_expr_outer_refs(item, target_depth, cb);
            }
        }
        BoundExpr::InSubquery { expr, subquery, .. } => {
            visit_expr_outer_refs(expr, target_depth, cb);
            visit_plan_outer_refs(subquery, target_depth + 1, cb);
        }
        BoundExpr::ScalarSubquery(subquery) | BoundExpr::Exists { subquery, .. } => {
            visit_plan_outer_refs(subquery, target_depth + 1, cb);
        }
        BoundExpr::Case {
            operand,
            when_clauses,
            else_clause,
        } => {
            if let Some(o) = operand {
                visit_expr_outer_refs(o, target_depth, cb);
            }
            for (w, t) in when_clauses {
                visit_expr_outer_refs(w, target_depth, cb);
                visit_expr_outer_refs(t, target_depth, cb);
            }
            if let Some(el) = else_clause {
                visit_expr_outer_refs(el, target_depth, cb);
            }
        }
        BoundExpr::Column(_) | BoundExpr::Literal(_) | BoundExpr::Wildcard => {}
    }
}

fn visit_plan_outer_refs<F: FnMut(usize, usize)>(
    plan: &PhysicalPlan,
    target_depth: usize,
    cb: &mut F,
) {
    match plan {
        PhysicalPlan::Values { rows, .. } => {
            for r in rows {
                for e in r {
                    visit_expr_outer_refs(&e.expr, target_depth, cb);
                }
            }
        }
        PhysicalPlan::SeqScan { predicate, .. } => {
            if let Some(p) = predicate {
                visit_expr_outer_refs(&p.expr, target_depth, cb);
            }
        }
        PhysicalPlan::IndexScan {
            residual_predicate, ..
        } => {
            if let Some(p) = residual_predicate {
                visit_expr_outer_refs(&p.expr, target_depth, cb);
            }
        }
        PhysicalPlan::CteScan { plan, .. } => visit_plan_outer_refs(plan, target_depth, cb),
        PhysicalPlan::Filter {
            input, predicate, ..
        } => {
            visit_plan_outer_refs(input, target_depth, cb);
            visit_expr_outer_refs(&predicate.expr, target_depth, cb);
        }
        PhysicalPlan::Project {
            input, expressions, ..
        } => {
            visit_plan_outer_refs(input, target_depth, cb);
            for e in expressions {
                visit_expr_outer_refs(&e.expr, target_depth, cb);
            }
        }
        PhysicalPlan::NestedLoopJoin {
            left,
            right,
            condition,
            ..
        } => {
            visit_plan_outer_refs(left, target_depth, cb);
            visit_plan_outer_refs(right, target_depth, cb);
            if let Some(c) = condition {
                visit_expr_outer_refs(&c.expr, target_depth, cb);
            }
        }
        PhysicalPlan::HashJoin {
            left,
            right,
            left_keys,
            right_keys,
            residual_condition,
            ..
        } => {
            visit_plan_outer_refs(left, target_depth, cb);
            visit_plan_outer_refs(right, target_depth, cb);
            for k in left_keys {
                visit_expr_outer_refs(&k.expr, target_depth, cb);
            }
            for k in right_keys {
                visit_expr_outer_refs(&k.expr, target_depth, cb);
            }
            if let Some(c) = residual_condition {
                visit_expr_outer_refs(&c.expr, target_depth, cb);
            }
        }
        PhysicalPlan::HashAggregate {
            input,
            group_keys,
            aggregates,
            having,
            ..
        } => {
            visit_plan_outer_refs(input, target_depth, cb);
            for k in group_keys {
                visit_expr_outer_refs(&k.expr, target_depth, cb);
            }
            for agg in aggregates {
                for a in &agg.args {
                    visit_expr_outer_refs(&a.expr, target_depth, cb);
                }
            }
            if let Some(h) = having {
                visit_expr_outer_refs(&h.expr, target_depth, cb);
            }
        }
        PhysicalPlan::Window { input, windows, .. } => {
            visit_plan_outer_refs(input, target_depth, cb);
            for w in windows {
                for a in &w.args {
                    visit_expr_outer_refs(&a.expr, target_depth, cb);
                }
                for p in &w.partition_by {
                    visit_expr_outer_refs(&p.expr, target_depth, cb);
                }
                for o in &w.order_by {
                    visit_expr_outer_refs(&o.expr.expr, target_depth, cb);
                }
            }
        }
        PhysicalPlan::Distinct { input, .. } | PhysicalPlan::Limit { input, .. } => {
            visit_plan_outer_refs(input, target_depth, cb);
        }
        PhysicalPlan::Sort { input, items, .. } | PhysicalPlan::TopN { input, items, .. } => {
            visit_plan_outer_refs(input, target_depth, cb);
            for it in items {
                visit_expr_outer_refs(&it.expr.expr, target_depth, cb);
            }
        }
        PhysicalPlan::SetOp { left, right, .. } => {
            visit_plan_outer_refs(left, target_depth, cb);
            visit_plan_outer_refs(right, target_depth, cb);
        }
    }
}

fn transform_typed_outer_refs<F: Fn(usize, usize, usize) -> BoundExpr>(
    typed: &TypedExpr,
    target_depth: usize,
    f: &F,
) -> TypedExpr {
    TypedExpr {
        expr: transform_expr_outer_refs(&typed.expr, target_depth, f),
        data_type: typed.data_type.clone(),
        nullable: typed.nullable,
    }
}

fn transform_expr_outer_refs<F: Fn(usize, usize, usize) -> BoundExpr>(
    expr: &BoundExpr,
    target_depth: usize,
    f: &F,
) -> BoundExpr {
    match expr {
        BoundExpr::OuterColumn { depth, col_idx } => f(*depth, *col_idx, target_depth),
        BoundExpr::Binary { left, op, right } => BoundExpr::Binary {
            left: Box::new(transform_expr_outer_refs(left, target_depth, f)),
            op: *op,
            right: Box::new(transform_expr_outer_refs(right, target_depth, f)),
        },
        BoundExpr::Unary { op, expr } => BoundExpr::Unary {
            op: *op,
            expr: Box::new(transform_expr_outer_refs(expr, target_depth, f)),
        },
        BoundExpr::FuncCall {
            name,
            distinct,
            args,
        } => BoundExpr::FuncCall {
            name: name.clone(),
            distinct: *distinct,
            args: args
                .iter()
                .map(|a| transform_expr_outer_refs(a, target_depth, f))
                .collect(),
        },
        BoundExpr::Cast {
            expr,
            data_type,
            max_len,
        } => BoundExpr::Cast {
            expr: Box::new(transform_expr_outer_refs(expr, target_depth, f)),
            data_type: data_type.clone(),
            max_len: *max_len,
        },
        BoundExpr::Between {
            expr,
            low,
            high,
            negated,
        } => BoundExpr::Between {
            expr: Box::new(transform_expr_outer_refs(expr, target_depth, f)),
            low: Box::new(transform_expr_outer_refs(low, target_depth, f)),
            high: Box::new(transform_expr_outer_refs(high, target_depth, f)),
            negated: *negated,
        },
        BoundExpr::InList {
            expr,
            list,
            negated,
        } => BoundExpr::InList {
            expr: Box::new(transform_expr_outer_refs(expr, target_depth, f)),
            list: list
                .iter()
                .map(|i| transform_expr_outer_refs(i, target_depth, f))
                .collect(),
            negated: *negated,
        },
        BoundExpr::InSubquery {
            expr,
            subquery,
            negated,
        } => BoundExpr::InSubquery {
            expr: Box::new(transform_expr_outer_refs(expr, target_depth, f)),
            subquery: Box::new(transform_plan_outer_refs(subquery, target_depth + 1, f)),
            negated: *negated,
        },
        BoundExpr::ScalarSubquery(subquery) => BoundExpr::ScalarSubquery(Box::new(
            transform_plan_outer_refs(subquery, target_depth + 1, f),
        )),
        BoundExpr::Exists { subquery, negated } => BoundExpr::Exists {
            subquery: Box::new(transform_plan_outer_refs(subquery, target_depth + 1, f)),
            negated: *negated,
        },
        BoundExpr::Case {
            operand,
            when_clauses,
            else_clause,
        } => BoundExpr::Case {
            operand: operand
                .as_ref()
                .map(|o| Box::new(transform_expr_outer_refs(o, target_depth, f))),
            when_clauses: when_clauses
                .iter()
                .map(|(w, t)| {
                    (
                        transform_expr_outer_refs(w, target_depth, f),
                        transform_expr_outer_refs(t, target_depth, f),
                    )
                })
                .collect(),
            else_clause: else_clause
                .as_ref()
                .map(|e| Box::new(transform_expr_outer_refs(e, target_depth, f))),
        },
        other => other.clone(),
    }
}

fn transform_plan_outer_refs<F: Fn(usize, usize, usize) -> BoundExpr>(
    plan: &PhysicalPlan,
    target_depth: usize,
    f: &F,
) -> PhysicalPlan {
    match plan {
        PhysicalPlan::Values {
            rows,
            schema,
            estimated_rows,
            cost,
        } => PhysicalPlan::Values {
            rows: rows
                .iter()
                .map(|r| {
                    r.iter()
                        .map(|e| transform_typed_outer_refs(e, target_depth, f))
                        .collect()
                })
                .collect(),
            schema: schema.clone(),
            estimated_rows: *estimated_rows,
            cost: *cost,
        },
        PhysicalPlan::SeqScan {
            table_id,
            table_name,
            alias,
            schema,
            projection,
            predicate,
            estimated_rows,
            cost,
        } => PhysicalPlan::SeqScan {
            table_id: *table_id,
            table_name: table_name.clone(),
            alias: alias.clone(),
            schema: schema.clone(),
            projection: projection.clone(),
            predicate: predicate
                .as_ref()
                .map(|p| transform_typed_outer_refs(p, target_depth, f)),
            estimated_rows: *estimated_rows,
            cost: *cost,
        },
        PhysicalPlan::IndexScan {
            index_name,
            table_id,
            table_name,
            alias,
            schema,
            projection,
            bounds,
            residual_predicate,
            estimated_rows,
            cost,
        } => PhysicalPlan::IndexScan {
            index_name: index_name.clone(),
            table_id: *table_id,
            table_name: table_name.clone(),
            alias: alias.clone(),
            schema: schema.clone(),
            projection: projection.clone(),
            bounds: bounds.clone(),
            residual_predicate: residual_predicate
                .as_ref()
                .map(|p| transform_typed_outer_refs(p, target_depth, f)),
            estimated_rows: *estimated_rows,
            cost: *cost,
        },
        PhysicalPlan::CteScan {
            cte_name,
            alias,
            plan,
            schema,
            estimated_rows,
            cost,
        } => PhysicalPlan::CteScan {
            cte_name: cte_name.clone(),
            alias: alias.clone(),
            plan: Box::new(transform_plan_outer_refs(plan, target_depth, f)),
            schema: schema.clone(),
            estimated_rows: *estimated_rows,
            cost: *cost,
        },
        PhysicalPlan::Filter {
            input,
            predicate,
            schema,
            estimated_rows,
            cost,
        } => PhysicalPlan::Filter {
            input: Box::new(transform_plan_outer_refs(input, target_depth, f)),
            predicate: transform_typed_outer_refs(predicate, target_depth, f),
            schema: schema.clone(),
            estimated_rows: *estimated_rows,
            cost: *cost,
        },
        PhysicalPlan::Project {
            input,
            expressions,
            schema,
            estimated_rows,
            cost,
        } => PhysicalPlan::Project {
            input: Box::new(transform_plan_outer_refs(input, target_depth, f)),
            expressions: expressions
                .iter()
                .map(|e| transform_typed_outer_refs(e, target_depth, f))
                .collect(),
            schema: schema.clone(),
            estimated_rows: *estimated_rows,
            cost: *cost,
        },
        PhysicalPlan::NestedLoopJoin {
            left,
            right,
            join_type,
            condition,
            early_limit,
            schema,
            estimated_rows,
            cost,
            reason,
        } => PhysicalPlan::NestedLoopJoin {
            left: Box::new(transform_plan_outer_refs(left, target_depth, f)),
            right: Box::new(transform_plan_outer_refs(right, target_depth, f)),
            join_type: *join_type,
            condition: condition
                .as_ref()
                .map(|c| transform_typed_outer_refs(c, target_depth, f)),
            early_limit: *early_limit,
            schema: schema.clone(),
            estimated_rows: *estimated_rows,
            cost: *cost,
            reason: reason.clone(),
        },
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
            estimated_rows,
            cost,
            reason,
        } => PhysicalPlan::HashJoin {
            left: Box::new(transform_plan_outer_refs(left, target_depth, f)),
            right: Box::new(transform_plan_outer_refs(right, target_depth, f)),
            join_type: *join_type,
            build_left: *build_left,
            left_keys: left_keys
                .iter()
                .map(|k| transform_typed_outer_refs(k, target_depth, f))
                .collect(),
            right_keys: right_keys
                .iter()
                .map(|k| transform_typed_outer_refs(k, target_depth, f))
                .collect(),
            residual_condition: residual_condition
                .as_ref()
                .map(|c| transform_typed_outer_refs(c, target_depth, f)),
            early_limit: *early_limit,
            schema: schema.clone(),
            estimated_rows: *estimated_rows,
            cost: *cost,
            reason: reason.clone(),
        },
        PhysicalPlan::HashAggregate {
            input,
            group_keys,
            aggregates,
            having,
            schema,
            estimated_rows,
            cost,
        } => PhysicalPlan::HashAggregate {
            input: Box::new(transform_plan_outer_refs(input, target_depth, f)),
            group_keys: group_keys
                .iter()
                .map(|k| transform_typed_outer_refs(k, target_depth, f))
                .collect(),
            aggregates: aggregates
                .iter()
                .map(|agg| AggregateCall {
                    func: agg.func,
                    distinct: agg.distinct,
                    args: agg
                        .args
                        .iter()
                        .map(|a| transform_typed_outer_refs(a, target_depth, f))
                        .collect(),
                    output_type: agg.output_type.clone(),
                })
                .collect(),
            having: having
                .as_ref()
                .map(|h| transform_typed_outer_refs(h, target_depth, f)),
            schema: schema.clone(),
            estimated_rows: *estimated_rows,
            cost: *cost,
        },
        PhysicalPlan::Window {
            input,
            windows,
            schema,
            estimated_rows,
            cost,
        } => PhysicalPlan::Window {
            input: Box::new(transform_plan_outer_refs(input, target_depth, f)),
            windows: windows
                .iter()
                .map(|w| BoundWindowCall {
                    func: w.func,
                    args: w
                        .args
                        .iter()
                        .map(|a| transform_typed_outer_refs(a, target_depth, f))
                        .collect(),
                    partition_by: w
                        .partition_by
                        .iter()
                        .map(|p| transform_typed_outer_refs(p, target_depth, f))
                        .collect(),
                    order_by: w
                        .order_by
                        .iter()
                        .map(|o| BoundOrderItem {
                            expr: transform_typed_outer_refs(&o.expr, target_depth, f),
                            direction: o.direction,
                            nulls_first: o.nulls_first,
                        })
                        .collect(),
                    output_type: w.output_type.clone(),
                    nullable: w.nullable,
                })
                .collect(),
            schema: schema.clone(),
            estimated_rows: *estimated_rows,
            cost: *cost,
        },
        PhysicalPlan::Distinct {
            input,
            schema,
            estimated_rows,
            cost,
        } => PhysicalPlan::Distinct {
            input: Box::new(transform_plan_outer_refs(input, target_depth, f)),
            schema: schema.clone(),
            estimated_rows: *estimated_rows,
            cost: *cost,
        },
        PhysicalPlan::Sort {
            input,
            items,
            schema,
            estimated_rows,
            cost,
        } => PhysicalPlan::Sort {
            input: Box::new(transform_plan_outer_refs(input, target_depth, f)),
            items: items
                .iter()
                .map(|it| BoundOrderItem {
                    expr: transform_typed_outer_refs(&it.expr, target_depth, f),
                    direction: it.direction,
                    nulls_first: it.nulls_first,
                })
                .collect(),
            schema: schema.clone(),
            estimated_rows: *estimated_rows,
            cost: *cost,
        },
        PhysicalPlan::TopN {
            input,
            items,
            limit,
            offset,
            schema,
            estimated_rows,
            cost,
        } => PhysicalPlan::TopN {
            input: Box::new(transform_plan_outer_refs(input, target_depth, f)),
            items: items
                .iter()
                .map(|it| BoundOrderItem {
                    expr: transform_typed_outer_refs(&it.expr, target_depth, f),
                    direction: it.direction,
                    nulls_first: it.nulls_first,
                })
                .collect(),
            limit: *limit,
            offset: *offset,
            schema: schema.clone(),
            estimated_rows: *estimated_rows,
            cost: *cost,
        },
        PhysicalPlan::Limit {
            input,
            limit,
            offset,
            schema,
            estimated_rows,
            cost,
        } => PhysicalPlan::Limit {
            input: Box::new(transform_plan_outer_refs(input, target_depth, f)),
            limit: *limit,
            offset: *offset,
            schema: schema.clone(),
            estimated_rows: *estimated_rows,
            cost: *cost,
        },
        PhysicalPlan::SetOp {
            op,
            left,
            right,
            schema,
            estimated_rows,
            cost,
        } => PhysicalPlan::SetOp {
            op: *op,
            left: Box::new(transform_plan_outer_refs(left, target_depth, f)),
            right: Box::new(transform_plan_outer_refs(right, target_depth, f)),
            schema: schema.clone(),
            estimated_rows: *estimated_rows,
            cost: *cost,
        },
    }
}

fn explain_plan(plan: &PhysicalPlan, depth: usize, out: &mut String) {
    let indent = "  ".repeat(depth);
    match plan {
        PhysicalPlan::Values {
            rows,
            estimated_rows,
            cost,
            ..
        } => {
            out.push_str(&format!(
                "{}Values rows={} (est={}, cost={:.1})\n",
                indent,
                rows.len(),
                estimated_rows,
                cost
            ));
        }
        PhysicalPlan::SeqScan {
            table_name,
            alias,
            projection,
            predicate,
            estimated_rows,
            cost,
            ..
        } => {
            out.push_str(&format!(
                "{}SeqScan on {} AS {} (proj={:?}, rows={}, cost={:.1}, filter={})\n",
                indent,
                table_name,
                alias,
                projection,
                estimated_rows,
                cost,
                predicate.is_some()
            ));
        }
        PhysicalPlan::IndexScan {
            index_name,
            table_name,
            alias,
            projection,
            bounds,
            residual_predicate,
            estimated_rows,
            cost,
            ..
        } => {
            out.push_str(&format!(
                "{}IndexScan using {} on {} AS {} (proj={:?}, bounds={:?}, residual={}, rows={}, cost={:.1})\n",
                indent,
                index_name,
                table_name,
                alias,
                projection,
                bounds,
                residual_predicate.is_some(),
                estimated_rows,
                cost
            ));
        }
        PhysicalPlan::CteScan {
            cte_name,
            alias,
            plan,
            estimated_rows,
            cost,
            ..
        } => {
            out.push_str(&format!(
                "{}Subquery/CTEScan {} AS {} (rows={}, cost={:.1})\n",
                indent, cte_name, alias, estimated_rows, cost
            ));
            explain_plan(plan, depth + 1, out);
        }
        PhysicalPlan::Filter {
            input,
            estimated_rows,
            cost,
            ..
        } => {
            out.push_str(&format!(
                "{}Filter (rows={}, cost={:.1})\n",
                indent, estimated_rows, cost
            ));
            explain_plan(input, depth + 1, out);
        }
        PhysicalPlan::Project {
            input,
            expressions,
            estimated_rows,
            cost,
            ..
        } => {
            out.push_str(&format!(
                "{}Project cols={} (rows={}, cost={:.1})\n",
                indent,
                expressions.len(),
                estimated_rows,
                cost
            ));
            explain_plan(input, depth + 1, out);
        }
        PhysicalPlan::NestedLoopJoin {
            left,
            right,
            join_type,
            estimated_rows,
            cost,
            reason,
            ..
        } => {
            out.push_str(&format!(
                "{}NestedLoopJoin {:?} (rows={}, cost={:.1}, reason={})\n",
                indent, join_type, estimated_rows, cost, reason
            ));
            explain_plan(left, depth + 1, out);
            explain_plan(right, depth + 1, out);
        }
        PhysicalPlan::HashJoin {
            left,
            right,
            join_type,
            build_left,
            estimated_rows,
            cost,
            reason,
            ..
        } => {
            out.push_str(&format!(
                "{}HashJoin {:?} build={} (rows={}, cost={:.1}, reason={})\n",
                indent,
                join_type,
                if *build_left { "left" } else { "right" },
                estimated_rows,
                cost,
                reason
            ));
            explain_plan(left, depth + 1, out);
            explain_plan(right, depth + 1, out);
        }
        PhysicalPlan::HashAggregate {
            input,
            group_keys,
            aggregates,
            having,
            estimated_rows,
            cost,
            ..
        } => {
            out.push_str(&format!(
                "{}HashAggregate groups={} aggs={} having={} (rows={}, cost={:.1})\n",
                indent,
                group_keys.len(),
                aggregates.len(),
                having.is_some(),
                estimated_rows,
                cost
            ));
            explain_plan(input, depth + 1, out);
        }
        PhysicalPlan::Window {
            input,
            windows,
            estimated_rows,
            cost,
            ..
        } => {
            out.push_str(&format!(
                "{}Window funcs={} (rows={}, cost={:.1})\n",
                indent,
                windows.len(),
                estimated_rows,
                cost
            ));
            explain_plan(input, depth + 1, out);
        }
        PhysicalPlan::Distinct {
            input,
            estimated_rows,
            cost,
            ..
        } => {
            out.push_str(&format!(
                "{}HashDistinct (rows={}, cost={:.1})\n",
                indent, estimated_rows, cost
            ));
            explain_plan(input, depth + 1, out);
        }
        PhysicalPlan::Sort {
            input,
            estimated_rows,
            cost,
            ..
        } => {
            out.push_str(&format!(
                "{}Sort (rows={}, cost={:.1})\n",
                indent, estimated_rows, cost
            ));
            explain_plan(input, depth + 1, out);
        }
        PhysicalPlan::TopN {
            input,
            limit,
            offset,
            estimated_rows,
            cost,
            ..
        } => {
            out.push_str(&format!(
                "{}TopN limit={} offset={} (rows={}, cost={:.1})\n",
                indent, limit, offset, estimated_rows, cost
            ));
            explain_plan(input, depth + 1, out);
        }
        PhysicalPlan::Limit {
            input,
            limit,
            offset,
            estimated_rows,
            cost,
            ..
        } => {
            out.push_str(&format!(
                "{}Limit limit={:?} offset={} (rows={}, cost={:.1})\n",
                indent, limit, offset, estimated_rows, cost
            ));
            explain_plan(input, depth + 1, out);
        }
        PhysicalPlan::SetOp {
            op,
            left,
            right,
            estimated_rows,
            cost,
            ..
        } => {
            out.push_str(&format!(
                "{}SetOp {:?} (rows={}, cost={:.1})\n",
                indent, op, estimated_rows, cost
            ));
            explain_plan(left, depth + 1, out);
            explain_plan(right, depth + 1, out);
        }
    }
}

/// Infer 1-indexed PostgreSQL `$1`, `$2`, ... parameter data types from the SQL AST and catalog.
/// Used by the Extended Query Protocol (`Parse` / `Describe` / `Bind`) so clients such as
/// `psycopg3`, `tokio-postgres`, and `pgx` receive accurate parameter OIDs and avoid
/// mis-coercing text values like `'007'` into integers.
pub fn infer_param_types(stmt: &Statement, catalog: &Catalog) -> Vec<Option<DataType>> {
    let mut out: Vec<Option<DataType>> = Vec::new();
    infer_stmt_params(stmt, catalog, &mut out);
    out
}

fn record_param_type(out: &mut Vec<Option<DataType>>, idx: usize, expected: Option<&DataType>) {
    if idx == 0 {
        return;
    }
    if out.len() < idx {
        out.resize(idx, None);
    }
    if out[idx - 1].is_none()
        && let Some(dt) = expected
    {
        out[idx - 1] = Some(dt.clone());
    }
}

fn infer_stmt_params(stmt: &Statement, catalog: &Catalog, out: &mut Vec<Option<DataType>>) {
    match stmt {
        Statement::Explain(ex) => infer_stmt_params(&ex.statement, catalog, out),
        Statement::Select(sel) => infer_select_params(sel, catalog, &[], out),
        Statement::Insert(ins) => {
            let (schema, name) = ins.table.schema_and_name();
            let table = catalog.lookup_table(&schema, &name);
            let mut scope: Vec<(String, Vec<(String, DataType)>)> = Vec::new();
            let mut target_types: Vec<Option<DataType>> = Vec::new();
            if let Some(t) = table {
                let cols: Vec<(String, DataType)> = t
                    .columns
                    .iter()
                    .map(|c| (c.name.clone(), c.data_type.clone()))
                    .collect();
                scope.push((t.name.clone(), cols.clone()));
                scope.push(("excluded".to_string(), cols));
                if ins.columns.is_empty() {
                    target_types = t
                        .columns
                        .iter()
                        .map(|c| Some(c.data_type.clone()))
                        .collect();
                } else {
                    for col_name in &ins.columns {
                        let dt = t
                            .columns
                            .iter()
                            .find(|c| c.name.eq_ignore_ascii_case(col_name))
                            .map(|c| c.data_type.clone());
                        target_types.push(dt);
                    }
                }
            }
            match &ins.source {
                InsertSource::Values(rows) => {
                    for row in rows {
                        for (i, expr) in row.iter().enumerate() {
                            let expected = target_types.get(i).and_then(|t| t.as_ref());
                            infer_expr_params(expr, catalog, &scope, expected, out);
                        }
                    }
                }
                InsertSource::Select(sel) => infer_select_params(sel, catalog, &scope, out),
            }
            if let Some(OnConflictAction::DoUpdate(assignments)) = &ins.on_conflict {
                for a in assignments {
                    let expected = table.and_then(|t| {
                        t.columns
                            .iter()
                            .find(|c| c.name.eq_ignore_ascii_case(&a.column))
                            .map(|c| c.data_type.clone())
                    });
                    infer_expr_params(&a.value, catalog, &scope, expected.as_ref(), out);
                }
            }
            for item in &ins.returning {
                if let SelectItem::Expr { expr, .. } = item {
                    infer_expr_params(expr, catalog, &scope, None, out);
                }
            }
        }
        Statement::Update(upd) => {
            let (schema, name) = upd.table.schema_and_name();
            let table = catalog.lookup_table(&schema, &name);
            let mut scope: Vec<(String, Vec<(String, DataType)>)> = Vec::new();
            if let Some(t) = table {
                let cols: Vec<(String, DataType)> = t
                    .columns
                    .iter()
                    .map(|c| (c.name.clone(), c.data_type.clone()))
                    .collect();
                let alias = upd.alias.clone().unwrap_or_else(|| t.name.clone());
                scope.push((alias, cols));
            }
            for a in &upd.assignments {
                let expected = table.and_then(|t| {
                    t.columns
                        .iter()
                        .find(|c| c.name.eq_ignore_ascii_case(&a.column))
                        .map(|c| c.data_type.clone())
                });
                infer_expr_params(&a.value, catalog, &scope, expected.as_ref(), out);
            }
            if let Some(w) = &upd.where_clause {
                infer_expr_params(&w.predicate, catalog, &scope, Some(&DataType::Bool), out);
            }
            for item in &upd.returning {
                if let SelectItem::Expr { expr, .. } = item {
                    infer_expr_params(expr, catalog, &scope, None, out);
                }
            }
        }
        Statement::Delete(del) => {
            let (schema, name) = del.table.schema_and_name();
            let mut scope: Vec<(String, Vec<(String, DataType)>)> = Vec::new();
            if let Some(t) = catalog.lookup_table(&schema, &name) {
                let cols: Vec<(String, DataType)> = t
                    .columns
                    .iter()
                    .map(|c| (c.name.clone(), c.data_type.clone()))
                    .collect();
                let alias = del.alias.clone().unwrap_or_else(|| t.name.clone());
                scope.push((alias, cols));
            }
            if let Some(w) = &del.where_clause {
                infer_expr_params(&w.predicate, catalog, &scope, Some(&DataType::Bool), out);
            }
            for item in &del.returning {
                if let SelectItem::Expr { expr, .. } = item {
                    infer_expr_params(expr, catalog, &scope, None, out);
                }
            }
        }
        _ => {}
    }
}

fn collect_factor_scope(
    factor: &TableFactor,
    catalog: &Catalog,
    outer_scope: &[(String, Vec<(String, DataType)>)],
    scope: &mut Vec<(String, Vec<(String, DataType)>)>,
    out: &mut Vec<Option<DataType>>,
) {
    match factor {
        TableFactor::Table { name, alias } => {
            let (schema, tname) = name.schema_and_name();
            if let Some(t) = catalog.lookup_table(&schema, &tname) {
                let cols: Vec<(String, DataType)> = t
                    .columns
                    .iter()
                    .map(|c| (c.name.clone(), c.data_type.clone()))
                    .collect();
                let key = alias.clone().unwrap_or_else(|| t.name.clone());
                scope.push((key, cols));
            }
        }
        TableFactor::Derived { query, .. } => {
            infer_select_params(query, catalog, outer_scope, out);
        }
    }
}

fn infer_select_params(
    sel: &SelectStmt,
    catalog: &Catalog,
    outer_scope: &[(String, Vec<(String, DataType)>)],
    out: &mut Vec<Option<DataType>>,
) {
    for cte in &sel.with {
        infer_select_params(&cte.query, catalog, outer_scope, out);
    }
    let mut scope: Vec<(String, Vec<(String, DataType)>)> = Vec::new();
    if let Some(from) = &sel.from {
        collect_factor_scope(&from.base, catalog, outer_scope, &mut scope, out);
        for j in &from.joins {
            collect_factor_scope(&j.table, catalog, outer_scope, &mut scope, out);
        }
    }
    scope.extend(outer_scope.iter().cloned());
    if let Some(from) = &sel.from {
        for j in &from.joins {
            if let Some(cond) = &j.condition {
                infer_expr_params(cond, catalog, &scope, Some(&DataType::Bool), out);
            }
        }
    }
    if let Some(w) = &sel.where_clause {
        infer_expr_params(&w.predicate, catalog, &scope, Some(&DataType::Bool), out);
    }
    if let Some(gb) = &sel.group_by {
        for e in &gb.expressions {
            infer_expr_params(e, catalog, &scope, None, out);
        }
    }
    if let Some(h) = &sel.having {
        infer_expr_params(&h.predicate, catalog, &scope, Some(&DataType::Bool), out);
    }
    for item in &sel.projection {
        if let SelectItem::Expr { expr, .. } = item {
            infer_expr_params(expr, catalog, &scope, None, out);
        }
    }
    if let Some(ob) = &sel.order_by {
        for item in &ob.items {
            infer_expr_params(&item.expr, catalog, &scope, None, out);
        }
    }
    if let Some(set_op) = &sel.set_op {
        infer_select_params(&set_op.right, catalog, outer_scope, out);
    }
}

fn guess_expr_type(expr: &Expr, scope: &[(String, Vec<(String, DataType)>)]) -> Option<DataType> {
    match expr {
        Expr::Literal(lit) => lit.value.data_type(),
        Expr::Cast(c) => Some(c.data_type.clone()),
        Expr::ColumnRef(cr) => {
            if cr.parts.len() == 1 {
                let col_name = &cr.parts[0];
                for (_, cols) in scope {
                    if let Some((_, dt)) =
                        cols.iter().find(|(n, _)| n.eq_ignore_ascii_case(col_name))
                    {
                        return Some(dt.clone());
                    }
                }
                None
            } else if cr.parts.len() >= 2 {
                let tbl = &cr.parts[cr.parts.len() - 2];
                let col_name = &cr.parts[cr.parts.len() - 1];
                for (tname, cols) in scope {
                    if tname.eq_ignore_ascii_case(tbl)
                        && let Some((_, dt)) =
                            cols.iter().find(|(n, _)| n.eq_ignore_ascii_case(col_name))
                    {
                        return Some(dt.clone());
                    }
                }
                None
            } else {
                None
            }
        }
        Expr::Unary(u) => match u.op {
            UnaryOperator::Not => Some(DataType::Bool),
            UnaryOperator::Plus | UnaryOperator::Minus => guess_expr_type(&u.expr, scope),
        },
        Expr::Binary(b) => match b.op {
            BinaryOperator::Add
            | BinaryOperator::Sub
            | BinaryOperator::Mul
            | BinaryOperator::Div
            | BinaryOperator::Mod => {
                let l = guess_expr_type(&b.left, scope);
                let r = guess_expr_type(&b.right, scope);
                match (l, r) {
                    (Some(lt), Some(rt)) => Some(DataType::promote_numeric(&lt, &rt)),
                    (Some(t), None) | (None, Some(t)) => Some(t),
                    (None, None) => None,
                }
            }
            BinaryOperator::Concat => Some(DataType::Text),
            BinaryOperator::L2Distance | BinaryOperator::CosineDistance => Some(DataType::Float64),
            _ => Some(DataType::Bool),
        },
        _ => None,
    }
}

fn infer_expr_params(
    expr: &Expr,
    catalog: &Catalog,
    scope: &[(String, Vec<(String, DataType)>)],
    expected: Option<&DataType>,
    out: &mut Vec<Option<DataType>>,
) {
    match expr {
        Expr::Parameter(idx) => record_param_type(out, *idx, expected),
        Expr::Cast(c) => infer_expr_params(&c.expr, catalog, scope, Some(&c.data_type), out),
        Expr::Unary(u) => {
            let exp = match u.op {
                UnaryOperator::Not => Some(&DataType::Bool),
                UnaryOperator::Plus | UnaryOperator::Minus => expected,
            };
            infer_expr_params(&u.expr, catalog, scope, exp, out);
        }
        Expr::Binary(b) => match b.op {
            BinaryOperator::Eq
            | BinaryOperator::NotEq
            | BinaryOperator::Lt
            | BinaryOperator::Lte
            | BinaryOperator::Gt
            | BinaryOperator::Gte
            | BinaryOperator::Add
            | BinaryOperator::Sub
            | BinaryOperator::Mul
            | BinaryOperator::Div
            | BinaryOperator::Mod
            | BinaryOperator::L2Distance
            | BinaryOperator::CosineDistance => {
                let lt = guess_expr_type(&b.left, scope);
                let rt = guess_expr_type(&b.right, scope);
                infer_expr_params(&b.left, catalog, scope, rt.as_ref().or(expected), out);
                infer_expr_params(&b.right, catalog, scope, lt.as_ref().or(expected), out);
            }
            BinaryOperator::Like | BinaryOperator::ILike | BinaryOperator::Concat => {
                infer_expr_params(&b.left, catalog, scope, Some(&DataType::Text), out);
                infer_expr_params(&b.right, catalog, scope, Some(&DataType::Text), out);
            }
            BinaryOperator::And | BinaryOperator::Or => {
                infer_expr_params(&b.left, catalog, scope, Some(&DataType::Bool), out);
                infer_expr_params(&b.right, catalog, scope, Some(&DataType::Bool), out);
            }
            BinaryOperator::Is | BinaryOperator::IsNot => {
                infer_expr_params(&b.left, catalog, scope, None, out);
                infer_expr_params(&b.right, catalog, scope, None, out);
            }
        },
        Expr::Between(b) => {
            let t = guess_expr_type(&b.expr, scope);
            infer_expr_params(&b.expr, catalog, scope, None, out);
            infer_expr_params(&b.low, catalog, scope, t.as_ref(), out);
            infer_expr_params(&b.high, catalog, scope, t.as_ref(), out);
        }
        Expr::InList(il) => {
            let t = guess_expr_type(&il.expr, scope);
            infer_expr_params(&il.expr, catalog, scope, None, out);
            match &il.source {
                InListSource::ExprList(list) => {
                    for item in list {
                        infer_expr_params(item, catalog, scope, t.as_ref(), out);
                    }
                }
                InListSource::Subquery(sub) => infer_select_params(sub, catalog, scope, out),
            }
        }
        Expr::Case(c) => {
            let op_t = c.operand.as_ref().and_then(|e| guess_expr_type(e, scope));
            if let Some(op) = &c.operand {
                infer_expr_params(op, catalog, scope, None, out);
            }
            for (when_expr, then_expr) in &c.when_clauses {
                let w_exp = op_t.as_ref().or(Some(&DataType::Bool));
                infer_expr_params(when_expr, catalog, scope, w_exp, out);
                infer_expr_params(then_expr, catalog, scope, expected, out);
            }
            if let Some(el) = &c.else_clause {
                infer_expr_params(el, catalog, scope, expected, out);
            }
        }
        Expr::FuncCall(f) => {
            let upper = f.name.to_ascii_uppercase();
            match upper.as_str() {
                "COALESCE" | "IFNULL" | "NULLIF" => {
                    let inferred = expected
                        .cloned()
                        .or_else(|| f.args.iter().find_map(|a| guess_expr_type(a, scope)));
                    for a in &f.args {
                        infer_expr_params(a, catalog, scope, inferred.as_ref(), out);
                    }
                }
                "UPPER" | "LOWER" | "TRIM" | "LTRIM" | "RTRIM" | "LENGTH" | "CHAR_LENGTH"
                | "CONCAT" | "REPLACE" => {
                    for a in &f.args {
                        infer_expr_params(a, catalog, scope, Some(&DataType::Text), out);
                    }
                }
                _ => {
                    for a in &f.args {
                        infer_expr_params(a, catalog, scope, None, out);
                    }
                }
            }
        }
        Expr::Window(w) => {
            for a in &w.func.args {
                infer_expr_params(a, catalog, scope, None, out);
            }
            for p in &w.over.partition_by {
                infer_expr_params(p, catalog, scope, None, out);
            }
            for o in &w.over.order_by {
                infer_expr_params(&o.expr, catalog, scope, None, out);
            }
        }
        Expr::Subquery(sq) => infer_select_params(&sq.query, catalog, scope, out),
        Expr::Exists(ex) => infer_select_params(&ex.query, catalog, scope, out),
        Expr::ColumnRef(_) | Expr::Literal(_) | Expr::Wildcard | Expr::Default => {}
    }
}

/// Push `LIMIT N OFFSET M` early-termination hints down through `Project` directly into
/// `NestedLoopJoin` and `HashJoin` so queries like `SELECT 1 FROM r a, r b LIMIT 1` stop
/// after emitting `N + M` joined rows instead of materializing the full Cartesian product!
fn push_limit_hints(plan: PhysicalPlan) -> PhysicalPlan {
    apply_limit_hint(plan, None)
}

fn apply_limit_hint(plan: PhysicalPlan, limit_hint: Option<usize>) -> PhysicalPlan {
    match plan {
        PhysicalPlan::Limit {
            input,
            limit,
            offset,
            schema,
            estimated_rows,
            cost,
        } => {
            let own_need = limit.map(|l| l.saturating_add(offset));
            let combined = match (own_need, limit_hint) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b.saturating_add(offset)),
                (None, None) => None,
            };
            PhysicalPlan::Limit {
                input: Box::new(apply_limit_hint(*input, combined)),
                limit,
                offset,
                schema,
                estimated_rows,
                cost,
            }
        }
        PhysicalPlan::Project {
            input,
            expressions,
            schema,
            estimated_rows,
            cost,
        } => PhysicalPlan::Project {
            input: Box::new(apply_limit_hint(*input, limit_hint)),
            expressions,
            schema,
            estimated_rows,
            cost,
        },
        PhysicalPlan::NestedLoopJoin {
            left,
            right,
            join_type,
            condition,
            early_limit,
            schema,
            estimated_rows,
            cost,
            reason,
        } => {
            let merged = match (early_limit, limit_hint) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            };
            PhysicalPlan::NestedLoopJoin {
                left: Box::new(apply_limit_hint(*left, None)),
                right: Box::new(apply_limit_hint(*right, None)),
                join_type,
                condition,
                early_limit: merged,
                schema,
                estimated_rows,
                cost,
                reason,
            }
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
            estimated_rows,
            cost,
            reason,
        } => {
            let merged = match (early_limit, limit_hint) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            };
            PhysicalPlan::HashJoin {
                left: Box::new(apply_limit_hint(*left, None)),
                right: Box::new(apply_limit_hint(*right, None)),
                join_type,
                build_left,
                left_keys,
                right_keys,
                residual_condition,
                early_limit: merged,
                schema,
                estimated_rows,
                cost,
                reason,
            }
        }
        PhysicalPlan::CteScan {
            cte_name,
            alias,
            plan,
            schema,
            estimated_rows,
            cost,
        } => PhysicalPlan::CteScan {
            cte_name,
            alias,
            plan: Box::new(apply_limit_hint(*plan, limit_hint)),
            schema,
            estimated_rows,
            cost,
        },
        PhysicalPlan::Filter {
            input,
            predicate,
            schema,
            estimated_rows,
            cost,
        } => PhysicalPlan::Filter {
            input: Box::new(apply_limit_hint(*input, None)),
            predicate,
            schema,
            estimated_rows,
            cost,
        },
        PhysicalPlan::HashAggregate {
            input,
            group_keys,
            aggregates,
            having,
            schema,
            estimated_rows,
            cost,
        } => PhysicalPlan::HashAggregate {
            input: Box::new(apply_limit_hint(*input, None)),
            group_keys,
            aggregates,
            having,
            schema,
            estimated_rows,
            cost,
        },
        PhysicalPlan::Window {
            input,
            windows,
            schema,
            estimated_rows,
            cost,
        } => PhysicalPlan::Window {
            input: Box::new(apply_limit_hint(*input, None)),
            windows,
            schema,
            estimated_rows,
            cost,
        },
        PhysicalPlan::Distinct {
            input,
            schema,
            estimated_rows,
            cost,
        } => PhysicalPlan::Distinct {
            input: Box::new(apply_limit_hint(*input, None)),
            schema,
            estimated_rows,
            cost,
        },
        PhysicalPlan::Sort {
            input,
            items,
            schema,
            estimated_rows,
            cost,
        } => PhysicalPlan::Sort {
            input: Box::new(apply_limit_hint(*input, None)),
            items,
            schema,
            estimated_rows,
            cost,
        },
        PhysicalPlan::TopN {
            input,
            items,
            limit,
            offset,
            schema,
            estimated_rows,
            cost,
        } => PhysicalPlan::TopN {
            input: Box::new(apply_limit_hint(*input, None)),
            items,
            limit,
            offset,
            schema,
            estimated_rows,
            cost,
        },
        PhysicalPlan::SetOp {
            op,
            left,
            right,
            schema,
            estimated_rows,
            cost,
        } => PhysicalPlan::SetOp {
            op,
            left: Box::new(apply_limit_hint(*left, None)),
            right: Box::new(apply_limit_hint(*right, None)),
            schema,
            estimated_rows,
            cost,
        },
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        catalog::{Catalog, ColumnSchema},
        sql::parser::parse_sql,
    };

    fn test_catalog() -> Catalog {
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
                        is_serial: false,
                        check_expr: None,
                        missing_default: None,
                        max_len: None,
                    },
                    ColumnSchema {
                        column_id: 2,
                        name: "email".to_string(),
                        data_type: DataType::Text,
                        nullable: false,
                        default_value: None,
                        ordinal_pos: 2,
                        is_primary_key: false,
                        is_unique: true,
                        is_serial: false,
                        check_expr: None,
                        missing_default: None,
                        max_len: None,
                    },
                ],
            )
            .unwrap();
        txn.create_index(
            &catalog,
            "my_arbitrary_email_index",
            users_id,
            &["email".to_string()],
            true,
            false,
        )
        .unwrap();
        txn.update_row_count(users_id, 100_000);
        catalog.commit(txn).unwrap();
        catalog
    }

    #[test]
    fn cbo_selects_custom_named_index_and_fuses_top_n() {
        let catalog = test_catalog();
        let stmts = parse_sql(
            "SELECT id FROM users WHERE email = 'ada@dappsql.io' ORDER BY id DESC LIMIT 5",
        )
        .unwrap();
        let Statement::Select(sel) = &stmts[0] else {
            panic!();
        };
        let mut planner = QueryPlanner::new(&catalog);
        let plan = planner.plan_select(sel).unwrap();
        let explained = planner.explain(&plan);
        assert!(explained.contains("IndexScan using my_arbitrary_email_index"));
        assert!(explained.contains("TopN limit=5"));
    }
}
