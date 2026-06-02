# Query Trace: SQL -> Tokens -> AST -> Plan -> Execution

This trace follows the query used in the execution/planner tests.

## Input SQL

```sql
SELECT u.id, o.total
FROM users u
JOIN orders o ON u.id = o.user_id
WHERE o.total > 10
ORDER BY o.total DESC
LIMIT 2;
```

## 1. Lexer Output

Representative token stream produced by `src/sql/lexer.rs`:

1. `SELECT`
2. `IDENT(u)`
3. `.`
4. `IDENT(id)`
5. `,`
6. `IDENT(o)`
7. `.`
8. `IDENT(total)`
9. `FROM`
10. `IDENT(users)`
11. `IDENT(u)`
12. `JOIN`
13. `IDENT(orders)`
14. `IDENT(o)`
15. `ON`
16. `IDENT(u)`
17. `.`
18. `IDENT(id)`
19. `=`
20. `IDENT(o)`
21. `.`
22. `IDENT(user_id)`
23. `WHERE`
24. `IDENT(o)`
25. `.`
26. `IDENT(total)`
27. `>`
28. `INTEGER(10)`
29. `ORDER`
30. `BY`
31. `IDENT(o)`
32. `.`
33. `IDENT(total)`
34. `DESC`
35. `LIMIT`
36. `INTEGER(2)`

## 2. AST Shape

High-level AST emitted by `src/sql/parser.rs`:

- `SelectStmt`
  - `projection`
    - `ColumnRef(parts=["u", "id"])`
    - `ColumnRef(parts=["o", "total"])`
  - `from`
    - base table: `users AS u`
    - join: `INNER JOIN orders AS o ON BinaryOp(Eq, u.id, o.user_id)`
  - `where_clause`
    - `BinaryOp(Gt, o.total, Literal(10))`
  - `order_by`
    - `o.total DESC`
  - `limit`
    - `limit=2, offset=0`

## 3. Semantic Analysis

`src/planner.rs::SemanticAnalyzer` resolves the AST against catalog metadata.

Bound relations in the test fixture:

- `users(id INT32, name TEXT)`
- `orders(id INT32, user_id INT32, total FLOAT64)`

Results of semantic analysis:

- `u.id` resolves to `INT32`
- `o.total` resolves to `FLOAT64`
- join predicate resolves to `BOOL`
- where predicate resolves to `BOOL`
- ambiguous unqualified references would be rejected at this step

## 4. Logical Plan

Logical tree produced after semantic analysis:

```text
Limit
  Sort
    Projection
      Filter
        Join(inner, on u.id = o.user_id)
          Scan(users as u)
          Scan(orders as o)
```

## 5. Rule-Based Physical Plan

`RuleBasedPlanner` applies compact v1 rules:

- predicate pushdown into scans where possible
- hash join chosen for equality join
- sort kept above join/filter/projection
- limit applied last for early stop

Representative physical plan string:

```text
Limit rows=2 cost=...
  Sort rows=... cost=...
    Project rows=... cost=...
      HashJoin rows=... cost=... reason=equality join allows hash build on smaller input
        SeqScan table_id=... alias=u rows=... cost=...
        SeqScan table_id=... alias=o rows=... cost=... predicate=true
```

## 6. Execution Flow

The execution test in `src/execution.rs` feeds two in-memory relations:

### `users`

| id | name |
|---:|---|
| 1 | Ada |
| 2 | Linus |

### `orders`

| id | user_id | total |
|---:|---:|---:|
| 10 | 1 | 50.0 |
| 11 | 1 | 70.0 |
| 12 | 2 | 5.0 |

Execution steps:

1. `SeqScan(users)` yields two rows.
2. `SeqScan(orders)` yields three rows.
3. `HashJoin` builds on the smaller side and probes by `u.id = o.user_id`.
4. `Filter` / pushed scan predicate removes the `total = 5.0` row.
5. `Project` keeps `u.id` and `o.total`.
6. `Sort DESC` orders by `o.total`.
7. `Limit 2` returns the first two rows.

## 7. Result Output

Final rows returned by the test executor:

| col_1 | col_2 |
|---:|---:|
| 1 | 70.0 |
| 1 | 50.0 |

## Notes

This trace is fully consistent with the current source tree and unit tests. It reflects the implemented baseline, not the aspirational full v1 roadmap.
