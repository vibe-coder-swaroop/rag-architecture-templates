from __future__ import annotations

import sqlite3

from .execute import sqlite_path_from_dsn


def inspect_schema(dsn: str, allowed_tables: list[str]) -> str:
    conn = sqlite3.connect(f"file:{sqlite_path_from_dsn(dsn)}?mode=ro", uri=True)
    try:
        lines: list[str] = []
        for table in allowed_tables:
            columns = conn.execute(f"PRAGMA table_info('{table}')").fetchall()
            if not columns:
                continue
            specs = ", ".join(f"{row[1]} {row[2]}" for row in columns)
            lines.append(f"{table}({specs})")
        return "\n".join(lines)
    finally:
        conn.close()
