from __future__ import annotations

import threading
from collections import deque


class TraceStore:
    def __init__(self, maxlen: int = 1000) -> None:
        self._items: deque[dict] = deque(maxlen=maxlen)
        self._lock = threading.Lock()

    def add(self, trace: dict) -> None:
        with self._lock:
            self._items.append(trace)

    def list(self, limit: int = 100, tenant_id: str | None = None) -> list[dict]:
        with self._lock:
            items = list(self._items)
        if tenant_id:
            items = [item for item in items if item.get("tenant_id") == tenant_id]
        return items[-limit:]
