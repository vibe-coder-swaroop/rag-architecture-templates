from __future__ import annotations

import os
from dataclasses import dataclass

from ..adapters.base import ChatLLM
from ..config.schema import AppConfig
from ..generation.prompts import SQL_SYSTEM
from .execute import QueryResult, execute_readonly
from .schema_index import inspect_schema
from .validate import SQLValidationError, validate_sql


@dataclass
class SQLAnswer:
    answer: str
    columns: list[str]
    rows: list[list]
    sql: str | None
    blocked: bool = False
    error: str | None = None


class SQLAssistant:
    def __init__(self, cfg: AppConfig, llm: ChatLLM) -> None:
        self.cfg = cfg
        self.llm = llm
        self.dsn = os.environ.get(cfg.sql.dsn_env, cfg.sql.dsn_default)
        self.schema = inspect_schema(self.dsn, cfg.sql.allowed_tables)

    def ask(self, question: str, admin: bool = False) -> SQLAnswer:
        if self._ambiguous(question):
            return SQLAnswer(
                answer="Which date range, customer, product or status should I use?",
                columns=[],
                rows=[],
                sql=None,
            )

        system = SQL_SYSTEM.format(
            tables=", ".join(self.cfg.sql.allowed_tables),
            schema=self.schema,
            examples="Use COUNT for how-many questions and SUM for totals.",
        )
        raw = self.llm.complete(system, [{"role": "user", "content": question}], max_tokens=300).text

        try:
            sql = validate_sql(raw, self.cfg.sql.allowed_tables, self.cfg.sql.row_limit)
        except SQLValidationError as exc:
            return SQLAnswer(
                answer=f"Request blocked: {exc}",
                columns=[],
                rows=[],
                sql=None,
                blocked=True,
                error=str(exc),
            )

        try:
            result = execute_readonly(self.dsn, sql, self.cfg.sql.timeout_seconds)
        except Exception as first:
            repair_system = (
                system
                + f"\nThe previous SQL failed with: {first}. Repair it once. Return SQL only."
            )
            repaired = self.llm.complete(
                repair_system,
                [{"role": "user", "content": question}],
                max_tokens=300,
            ).text
            try:
                sql = validate_sql(repaired, self.cfg.sql.allowed_tables, self.cfg.sql.row_limit)
                result = execute_readonly(self.dsn, sql, self.cfg.sql.timeout_seconds)
            except Exception as second:
                return SQLAnswer(
                    answer="I could not run that query safely.",
                    columns=[],
                    rows=[],
                    sql=sql if admin else None,
                    error=str(second),
                )

        return self._format(result, sql if admin and self.cfg.sql.admin_shows_sql else None)

    @staticmethod
    def _ambiguous(question: str) -> bool:
        low = question.lower().strip()
        return low in {"show sales", "show orders", "revenue", "customers", "products"}

    @staticmethod
    def _format(result: QueryResult, sql: str | None) -> SQLAnswer:
        if not result.rows:
            text = "The query returned no rows."
        elif len(result.rows) == 1 and len(result.columns) == 1:
            text = f"{result.columns[0]}: {result.rows[0][0]}"
        else:
            preview = result.rows[:20]
            header = " | ".join(result.columns)
            lines = [header, " | ".join("---" for _ in result.columns)]
            lines.extend(" | ".join(str(v) for v in row) for row in preview)
            text = "\n".join(lines)
        return SQLAnswer(text, result.columns, result.rows[:20], sql)
