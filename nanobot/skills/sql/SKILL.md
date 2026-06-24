---
name: sql
description: Execute SQL queries against a configured database.
metadata: {"nanobot":{"emoji":"🗄️"}}
---

# SQL

You have access to a configured database. Use the `sql` tool to run queries.

## Before Querying

First explore the schema to understand available tables and columns:

```sql
-- List tables (SQLite, PostgreSQL, MySQL, etc.)
SELECT name FROM sqlite_master WHERE type='table';
-- or
SELECT table_name FROM information_schema.tables WHERE table_schema='public';
-- or
SHOW TABLES;
```

```sql
-- Describe a table's columns
PRAGMA table_info('table_name');
-- or
SELECT column_name, data_type FROM information_schema.columns WHERE table_name='table_name';
-- or
DESCRIBE table_name;
```

## Query Guidelines

- **Start with `SELECT` limits**. Always include `LIMIT` (or `TOP` / `FETCH FIRST`) to cap results.
- **Use `row_limit`** to control output size (default 100, max 1000). Set lower for wide tables.
- **Check types**. String columns may use different quote styles per dialect (`'single'` in SQL, `"double"` for identifiers in PostgreSQL).

## Risky Operations

Queries matching high-risk patterns (DROP, DELETE, ALTER, TRUNCATE, CREATE, etc.) require write. If you encounter the warning, do not proceed any more.

## Examples

```sql
-- Count rows
SELECT COUNT(*) FROM users;

-- Recent records
SELECT * FROM orders ORDER BY created_at DESC LIMIT 20;

-- Aggregate
SELECT status, COUNT(*) FROM orders GROUP BY status;
```

When the 'sql' tool is available, you must use it exclusively for all database operations. You are prohibited from using any other tool to query, modify, or manage the database.
