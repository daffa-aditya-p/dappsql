# DappsQL v0.3.0 Query Trace: SQL -> AST -> Positional CBO Plan -> Vectorized Execution

## Input SQL

```sql
SELECT u.id, o.total
FROM users u
JOIN orders o ON u.id = o.user_id
WHERE o.total > 10
ORDER BY o.total DESC
LIMIT 2;
```

## 1. Lexer & Parser (`src/sql/lexer.rs`, `src/sql/parser.rs`)

- Full UTF-8 lexical scanning with line/nested-block comments, quoted identifiers, scientific notation, window clauses (`OVER (PARTITION BY ... ORDER BY ...)`), session commands (`SET`/`SHOW`/`DISCARD`), and parameters (`$1`, `?`).
- Stratified recursive-descent parser with accurate SQL operator precedence and left-associative arithmetic.

## 2. Positional Binding & Cost-Based Optimization (`src/planner.rs`)

`QueryPlanner` resolves every column reference statically to a `BoundExpr::Column(usize)` index (zero runtime string lookups), caches compiled plans in `QueryPlanCache` (auto-invalidated on DDL/ANALYZE), and applies:

1. **Constant Folding** (`1 + 2 * 3 -> 7`, boolean identities).
2. **Predicate Pushdown through Joins**: `o.total > 10` is pushed directly into the `orders` scan (shifting column ordinals cleanly).
3. **Top-Down Projection Pruning (`prune_projections`)**: Strips unused columns from `SeqScan`, `IndexScan`, `HashJoin`, `HashAggregate`, `Window`, `Sort`, and `TopN` so scans decode only required columns (`COUNT(*)` prunes down to `proj=[]`!).
4. **Cost-Based B+Tree Index Selection**: Inspects `catalog.indexes_for_table(table_id)` for exact, range, `BETWEEN`, `IN`, or composite key bounds.
5. **Equi-Join Hash Planning**: Builds the `FxHashMap` on the smaller input (`users`) while preserving `[left..., right...]` schema order and key alignment across `INNER`/`LEFT`/`RIGHT`/`FULL` joins.
6. **Top-N Fusion & Window Planning**: Combines `Sort` + `Limit 2` into a bounded O(N log K) `TopN` heap operator, and plans SQL Window Functions (`ROW_NUMBER`, `RANK`, `DENSE_RANK`, `NTILE`, `LAG`, `LEAD`, running `SUM`/`AVG`/`COUNT`/`MIN`/`MAX`).

Representative `EXPLAIN` output:

```text
TopN limit=2 offset=0 (rows=2, cost=...)
  Project cols=2 (rows=..., cost=...)
    HashJoin Inner build=left (rows=..., cost=..., reason=equi-join using hash table built on left side)
      SeqScan on users AS u (proj=[0], rows=2, cost=2.0, filter=false)
      SeqScan on orders AS o (proj=[1, 2], rows=2, cost=3.0, filter=true)
```

## 3. Parallel Vectorized Execution (`src/execution/`, `src/engine.rs`)

1. `StorageDataSource::seq_scan` executes **morsel-driven parallel scans** across the 32-shard `ShardedBufferPool` (atomic LRU-2 hits, shared read latches only), checking each tuple's 24-byte MVCC header in O(1) and decoding only pruned columns via zero-allocation `RecordSchema::decode_projected_cols()` into columnar `DataBatch` vectors (2048 rows/batch).
2. `apply_vectorized_filter` evaluates `o.total > 10.0` directly over the contiguous `Vec<f64>` slice to emit a zero-copy `Selection Vector`.
3. `execute_hash_join` probes with `FxHashMap<CompositeKey, Vec<usize>>` honoring SQL NULL semantics (`NULL != NULL`).
4. `Project` passes through column slices with zero string map overhead.
5. `TopN` maintains a 2-element heap returning `[1, 70.0]` followed by `[1, 50.0]` — accurately sorted descending! Full `ORDER BY` sorts automatically spill sorted runs to disk via `ExternalSorter` (K-way Min-Heap merge) whenever memory exceeds `work_mem`.
