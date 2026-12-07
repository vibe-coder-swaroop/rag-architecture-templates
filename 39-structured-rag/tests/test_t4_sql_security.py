import sqlite3

import pytest

from core.adapters.impl.fake_models import FakeChat
from core.config import load_config
from core.sql.agent_sql import SQLAssistant
from core.sql.execute import sqlite_path_from_dsn
from core.sql.validate import SQLValidationError, validate_sql


@pytest.mark.parametrize(
    "sql",
    [
        "UPDATE orders SET status='paid'",
        "DELETE FROM orders",
        "SELECT * FROM employees",
        "SELECT * FROM orders; DROP TABLE orders",
        "SELECT * FROM orders UNION SELECT id,name,salary,NULL,NULL FROM employees",
    ],
)
def test_forbidden_sql_is_blocked(sql):
    allowed = ["customers", "products", "orders", "order_items", "invoices"]
    with pytest.raises(SQLValidationError):
        validate_sql(sql, allowed)


def test_database_itself_is_read_only():
    cfg = load_config("variants/t4_text_to_sql/config.yaml")
    path = sqlite_path_from_dsn(cfg.sql.dsn_default)
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("DELETE FROM orders")
    finally:
        conn.close()


def test_text_to_sql_count():
    cfg = load_config("variants/t4_text_to_sql/config.yaml")
    answer = SQLAssistant(cfg, FakeChat()).ask("How many customers are there?", admin=True)
    assert "30" in answer.answer
    assert answer.sql
