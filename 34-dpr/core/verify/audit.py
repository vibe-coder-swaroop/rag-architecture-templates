from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path


class AuditStore:
    def __init__(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.execute(
            """CREATE TABLE IF NOT EXISTS audit (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                tenant_id TEXT, question TEXT, answer TEXT, evidence TEXT,
                verification TEXT, model TEXT, config_hash TEXT, created_at REAL
            )"""
        )
        self.conn.execute(
            """CREATE TABLE IF NOT EXISTS review_queue (
                audit_id INTEGER PRIMARY KEY, reason TEXT, created_at REAL
            )"""
        )
        self.conn.commit()

    def save(
        self,
        question: str,
        answer: str,
        evidence: list[dict],
        verification: list[dict],
        model: str,
        config_hash: str,
        tenant_id: str = "default",
        needs_review: bool = False,
    ) -> int:
        cur = self.conn.execute(
            "INSERT INTO audit VALUES (NULL,?,?,?,?,?,?,?,?)",
            (
                tenant_id,
                question,
                answer,
                json.dumps(evidence),
                json.dumps(verification),
                model,
                config_hash,
                time.time(),
            ),
        )
        audit_id = int(cur.lastrowid or 0)
        if needs_review:
            self.conn.execute(
                "INSERT OR REPLACE INTO review_queue VALUES (?,?,?)",
                (audit_id, "verification failed or confidence low", time.time()),
            )
        self.conn.commit()
        return audit_id

    def purge(self, retention_days: int) -> int:
        cutoff = time.time() - retention_days * 86400
        ids = [row[0] for row in self.conn.execute("SELECT id FROM audit WHERE created_at < ?", (cutoff,))]
        if ids:
            marks = ",".join("?" for _ in ids)
            self.conn.execute(f"DELETE FROM review_queue WHERE audit_id IN ({marks})", ids)
            self.conn.execute(f"DELETE FROM audit WHERE id IN ({marks})", ids)
            self.conn.commit()
        return len(ids)

    def delete_tenant(self, tenant_id: str) -> int:
        ids = [row[0] for row in self.conn.execute("SELECT id FROM audit WHERE tenant_id = ?", (tenant_id,))]
        if ids:
            marks = ",".join("?" for _ in ids)
            self.conn.execute(f"DELETE FROM review_queue WHERE audit_id IN ({marks})", ids)
            self.conn.execute("DELETE FROM audit WHERE tenant_id = ?", (tenant_id,))
            self.conn.commit()
        return len(ids)

    def review_items(self) -> list[dict]:
        rows = self.conn.execute(
            """SELECT a.id, a.question, a.answer, r.reason
               FROM review_queue r JOIN audit a ON a.id = r.audit_id ORDER BY a.id"""
        ).fetchall()
        return [{"id": r[0], "question": r[1], "answer": r[2], "reason": r[3]} for r in rows]
