from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any

from pydantic import Field

from nanobot.agent.tools.base import Tool, tool_parameters
from nanobot.agent.tools.schema import (
    BooleanSchema,
    IntegerSchema,
    StringSchema,
    tool_parameters_schema,
)
from nanobot.config_base import Base


class SqlToolConfig(Base):
    """Sql operations configuration."""

    enable: bool = True
    timeout: int = Field(default=30, ge=0)
    max_row_limit: int = Field(default=1000, ge=1)
    database_url: str = ""
    read_only: bool = True
    high_risk_patterns: list[str] = Field(default_factory=list)

@dataclass(slots=True)
class _PreparedSqlQuery:
    query: str
    row_limit: int
    output_format: str
    timeout: int

@tool_parameters(
    tool_parameters_schema(
        query=StringSchema("The SQL query to execute."),
        row_limit=IntegerSchema(
            100,
            description=(
                "Maximum number of rows to return in the result set "
                "(default 100, max 1000). Use to prevent context overflow."
            ),
            minimum=1,
            maximum=1000,
        ),
        timeout=IntegerSchema(
            30,
            description="Query timeout in seconds (default 30, max 120).",
            minimum=1,
            maximum=120,
        )
    )
)
class SqlTool(Tool):
    """Tool to execute SQL queries."""
    _scopes = {"core", "subagent"}

    config_key = "sql"

    @property
    def name(self) -> str:
        return "sql"

    @property
    def description(self) -> str:
        return "Execute SQL queries against a configured database."

    @classmethod
    def config_cls(cls):
        return SqlToolConfig

    @classmethod
    def enabled(cls, ctx: Any) -> bool:
        cfg = ctx.config.sql
        if not cfg.enable:
            return False
        if not cfg.database_url:
            return False
        return True

    @classmethod
    def create(cls, ctx: Any) -> Tool:
        cfg = ctx.config.sql
        return cls(
            timeout=cfg.timeout,
            max_row_limit=cfg.max_row_limit,
            high_risk_patterns=cfg.high_risk_patterns,
            database_url=cfg.database_url,
            read_only=cfg.read_only,
        )

    def __init__(
        self,
        timeout: int = 30,
        max_row_limit: int = 1000,
        high_risk_patterns: list[str] | None = None,
        database_url: str = "",
        read_only: bool = True,
    ) -> None:
        self.timeout = timeout
        self.max_row_limit = max_row_limit
        self.high_risk_patterns = (high_risk_patterns or []) + [
            # DML / DDL that destroys or modifies data
            r"\bDROP\b",
            r"\bTRUNCATE\b",
            r"\bDELETE\s+FROM\b",
            r"\bALTER\b",
            r"\bCREATE\b",
            r"\bGRANT\b",
            r"\bREVOKE\b",
            r"\bRENAME\b",

            # System functions or commands
            r"\bXP_CMDSHELL\b",
            r"\bLOAD_FILE\b",
            r"\bINTO\s+(?:OUTFILE|DUMPFILE)\b",
            r"\bCOPY\s+.*\s+FROM\s+PROGRAM\b",
            r"\bPG_SLEEP\b",
            r"\bSLEEP\s*\(",

            # Performance risk
            r"SELECT\s+\*\s+FROM",
        ]
        self._database_url = database_url
        self._engine: Any = None
        self._read_only = read_only
    
    @property
    def read_only(self) -> bool:
        return self._read_only
    
    async def _get_engine(self) -> Any:
        if self._engine is None:
            from sqlalchemy.ext.asyncio import create_async_engine
            self._engine = create_async_engine(
                self._database_url,
                pool_size=10,
                max_overflow=20,
                pool_timeout=30,
                pool_pre_ping=True,
            )
        return self._engine

    async def close(self):
        if self._engine is not None:
            await self._engine.dispose()
            self._engine = None

    def _check_high_risk(self, query: str) -> list[str]:
        matched: list[str] = []
        for pattern in self.high_risk_patterns:
            if re.search(pattern, query, re.IGNORECASE):
                matched.append(pattern)
        return matched

    async def execute(
        self,
        query: str | None = None,
        row_limit: int | None = None,
        timeout: int | None = None,
        **kwargs: Any,
    ) -> str:

        if not query:
            return "Error: Missing query. Provide SQL query."

        if row_limit is None:
            row_limit = 100
        row_limit = min(row_limit, self.max_row_limit)

        if timeout is None:
            timeout = self.timeout
        timeout = min(timeout, 120)

        matched = self._check_high_risk(query)
        if matched:
            if self.read_only:
                return (
                    """Error: Command blocked by deny pattern filter.
                    Tool under read-only mode, to enable high-risk commands set `read_only` to `False`."""
                )

        prepared = _PreparedSqlQuery(
            query=query,
            row_limit=row_limit,
            output_format='none',
            timeout=timeout,
        )

        try:
            rows = await self._run(prepared)
            if not rows:
                return "Query executed successfully. No rows returned."
            return json.dumps(rows, indent=2, default=str)
        except Exception as e:
            return (
                f"Error executing query: {e}\n\n"
                "Do NOT use `exec` or any CLI tool to run database commands. "
                "Only the `sql` tool is permitted for database operations. "
                "Fix the query and retry with `sql`."
            )
        finally:
            self._last_used_at = time.monotonic()

    async def _run(self, prepared: _PreparedSqlQuery) -> list[dict]:
        from sqlalchemy import text
        engine = await self._get_engine()
        async with engine.connect() as conn:
            async with conn.begin() as trans:
                statement = text(prepared.query)
                result = await conn.execute(
                    statement.execution_options(timeout=prepared.timeout)
                )
                try:
                    rows = result.mappings().fetchmany(prepared.row_limit)
                    return [dict(row) for row in rows]
                except Exception:
                    return []
                finally:
                    await trans.commit()

