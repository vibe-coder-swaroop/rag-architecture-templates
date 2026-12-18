from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field


@dataclass
class Session:
    turns: list[dict] = field(default_factory=list)
    summary: str = ""
    expires_at: float = 0.0
    handed_off: bool = False
    low_confidence_count: int = 0


class MemorySessionStore:
    def __init__(self, ttl_seconds: int = 3600, rate_limit: int = 10) -> None:
        self.ttl = ttl_seconds
        self.rate_limit = rate_limit
        self.sessions: dict[str, Session] = {}
        self.requests: dict[str, list[float]] = defaultdict(list)

    def get(self, session_id: str) -> Session:
        now = time.time()
        session = self.sessions.get(session_id)
        if session is None or session.expires_at <= now:
            session = Session(expires_at=now + self.ttl)
            self.sessions[session_id] = session
        session.expires_at = now + self.ttl
        return session

    def add_turn(self, session_id: str, role: str, content: str) -> None:
        session = self.get(session_id)
        session.turns.append({"role": role, "content": content})
        session.turns = session.turns[-20:]

    def allowed(self, key: str) -> bool:
        now = time.time()
        self.requests[key] = [t for t in self.requests[key] if now - t < 60]
        if len(self.requests[key]) >= self.rate_limit:
            return False
        self.requests[key].append(now)
        return True

    def delete(self, session_id: str) -> None:
        self.sessions.pop(session_id, None)
        self.requests.pop(session_id, None)
