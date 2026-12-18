from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from urllib.parse import urlparse


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[list]
    row_count: int


def sqlite_path_from_dsn(dsn: str) -> str:
    if dsn.startswith("sqlite:///"):
        return dsn.removeprefix("sqlite:///").split("?", 1)[0]
    parsed = urlparse(dsn)
    return parsed.path


def execute_readonly(dsn: str, sql: str, timeout_seconds: int = 10) -> QueryResult:
    path = sqlite_path_from_dsn(dsn)
    uri = f"file:{path}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=timeout_seconds)
    try:
        conn.execute("PRAGMA query_only = ON")
        cursor = conn.execute(sql)
        rows = [list(row) for row in cursor.fetchall()]
        columns = [d[0] for d in cursor.description or []]
        return QueryResult(columns=columns, rows=rows, row_count=len(rows))
    finally:
        conn.close()
