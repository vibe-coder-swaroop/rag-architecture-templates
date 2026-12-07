from __future__ import annotations

import re

import sqlglot
from sqlglot import exp


class SQLValidationError(ValueError):
    pass


def validate_sql(sql: str, allowed_tables: list[str], row_limit: int = 200) -> str:
    cleaned = re.sub(r"^```(?:sql)?|```$", "", sql.strip(), flags=re.I).strip()
    try:
        statements = sqlglot.parse(cleaned, read="sqlite")
    except Exception as exc:
        raise SQLValidationError(f"invalid SQL: {exc}") from exc

    if len(statements) != 1:
        raise SQLValidationError("exactly one SQL statement is allowed")

    tree = statements[0]
    if not isinstance(tree, (exp.Select, exp.Union, exp.With)):
        raise SQLValidationError("only SELECT queries are allowed")

    forbidden = (
        exp.Insert,
        exp.Update,
        exp.Delete,
        exp.Drop,
        exp.Create,
        exp.Alter,
        exp.Command,
        exp.Merge,
    )
    if any(tree.find(node) is not None for node in forbidden):
        raise SQLValidationError("write or DDL statements are forbidden")

    tables = {table.name.lower() for table in tree.find_all(exp.Table)}
    disallowed = tables - {t.lower() for t in allowed_tables}
    if disallowed:
        raise SQLValidationError(f"table not allowed: {', '.join(sorted(disallowed))}")

    limit = tree.args.get("limit")
    if limit is None:
        tree.set("limit", exp.Limit(expression=exp.Literal.number(row_limit)))
    else:
        value = limit.expression
        try:
            current = int(value.name)
        except (ValueError, AttributeError):
            raise SQLValidationError("LIMIT must be a literal integer") from None
        if current > row_limit:
            limit.set("expression", exp.Literal.number(row_limit))

    return tree.sql(dialect="sqlite")
