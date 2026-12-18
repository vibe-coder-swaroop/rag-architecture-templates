from __future__ import annotations

from ..adapters.base import ChatLLM
from ..generation.prompts import REWRITE_SYSTEM


def rewrite_follow_up(llm: ChatLLM, query: str, turns: list[dict], last_turns: int = 6) -> str:
    if not turns:
        return query
    history = "\n".join(f"{t['role']}: {t['content']}" for t in turns[-last_turns:])
    system = REWRITE_SYSTEM.format(history=history)
    result = llm.complete(system, [{"role": "user", "content": query}], max_tokens=120)
    return result.text.strip() or query
