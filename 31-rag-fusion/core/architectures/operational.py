from __future__ import annotations

import time
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any

from ..store.base import Chunk, Filters
from .base import ArchitectureStrategy, StrategyResult


@dataclass
class StreamEvent:
    path: str
    text: str
    operation: str = "upsert"
    event_id: str = ""
    received_at: str = ""


class StreamingStrategy(ArchitectureStrategy):
    """Apply idempotent real-time events directly to the searchable index."""

    def prepare(self) -> dict[str, Any]:
        self.applied_events: set[str] = set()
        self.event_log: list[dict[str, Any]] = []
        self.index_stats = {"chunks": self.store.count(), "events_applied": 0, "duplicate_events": 0}
        return self.index_stats

    def apply(self, event: StreamEvent) -> dict[str, Any]:
        if not hasattr(self, "applied_events"):
            self.prepare()
        event.event_id = event.event_id or uuid.uuid4().hex
        event.received_at = datetime.now(UTC).isoformat()
        if event.event_id in self.applied_events:
            self.index_stats["duplicate_events"] += 1
            return {"status": "duplicate", "event_id": event.event_id}
        if event.operation == "delete":
            deleted = self.store.delete_by_doc([event.path])
            written = 0
        elif event.operation == "upsert":
            chunk = Chunk(
                chunk_id=f"stream-{event.event_id}",
                text=event.text,
                doc_id=event.path,
                file=event.path,
                doc_type="stream",
                content_hash=event.event_id,
                extra={"received_at": event.received_at},
            )
            vector = self.retrieval.embedder.embed([event.text])[0]
            written = self.store.upsert([chunk], [vector])
            deleted = 0
        else:
            raise ValueError("operation must be upsert or delete")
        self.applied_events.add(event.event_id)
        record = asdict(event) | {"written": written, "deleted": deleted}
        self.event_log.append(record)
        self.index_stats.update({"chunks": self.store.count(), "events_applied": len(self.applied_events)})
        return {"status": "applied", **record}

    def run(self, question: str, filters: Filters | None = None) -> StrategyResult:
        started = time.perf_counter()
        result = self.direct(question, filters)
        result.trace.insert(0, {"node": "fresh_index_search", "events": self.index_stats.get("events_applied", 0)})
        result.details = {"indexed_events": self.index_stats.get("events_applied", 0), "query_latency_ms": (time.perf_counter() - started) * 1000}
        return result
