from __future__ import annotations

import json
from dataclasses import dataclass, field

from ..adapters.base import ChatLLM
from ..generation.generate import Generator
from ..generation.guardrails import build_context
from ..generation.prompts import GRADE_SYSTEM, ROUTE_SYSTEM
from ..retrieval.pipeline import RetrievalPipeline
from ..sql.agent_sql import SQLAssistant
from ..store.base import Filters
from .limits import Limits


@dataclass
class AgentResult:
    answer: str
    route: str
    partial: bool = False
    steps: list[dict] = field(default_factory=list)
    citations: list[dict] = field(default_factory=list)
    tokens: int = 0


class AgentGraph:
    def __init__(
        self,
        llm: ChatLLM,
        retrieval: RetrievalPipeline,
        generator: Generator,
        sql: SQLAssistant | None,
        max_steps: int = 5,
        max_retries: int = 1,
        max_tokens: int = 8000,
    ) -> None:
        self.llm = llm
        self.retrieval = retrieval
        self.generator = generator
        self.sql = sql
        self.max_steps = max_steps
        self.max_retries = max_retries
        self.max_tokens = max_tokens

    def run(self, question: str, filters: Filters | None = None) -> AgentResult:
        limits = Limits(self.max_steps, self.max_retries, self.max_tokens)
        trace: list[dict] = []

        routed = self.llm.complete(
            ROUTE_SYSTEM,
            [{"role": "user", "content": question}],
            max_tokens=20,
        )
        limits.step(routed.input_tokens + routed.output_tokens)
        route = routed.text.strip()
        trace.append({"node": "router", "route": route})

        if route == "no_retrieval":
            return AgentResult(
                answer="Hello. Ask me about the supplied documents or business data.",
                route=route,
                steps=trace,
                tokens=limits.tokens,
            )

        if route == "sql" and self.sql:
            sql_answer = self.sql.ask(question)
            trace.append({"node": "sql", "blocked": sql_answer.blocked})
            return AgentResult(
                answer=sql_answer.answer,
                route=route,
                partial=False,
                steps=trace,
                tokens=limits.tokens,
            )

        query = question
        retrieval = self.retrieval.retrieve(query, filters)
        trace.append({"node": "retrieve", "chunks": retrieval.chunk_ids})
        if not limits.step():
            return AgentResult("Query limit reached before completion.", route, True, trace, tokens=limits.tokens)

        context, _, _ = build_context(retrieval.hits)
        grade = self.llm.complete(
            GRADE_SYSTEM.format(context=context),
            [{"role": "user", "content": question}],
            max_tokens=80,
        )
        limits.step(grade.input_tokens + grade.output_tokens)
        try:
            grade_data = json.loads(grade.text)
        except json.JSONDecodeError:
            grade_data = {"sufficient": bool(retrieval.hits), "missing": "grader returned invalid JSON"}
        trace.append({"node": "grade", **grade_data})

        if not grade_data.get("sufficient") and limits.retry():
            query = f"{question} {grade_data.get('missing', '')}".strip()
            retrieval = self.retrieval.retrieve(query, filters)
            trace.append({"node": "rewrite_retry", "query": query, "chunks": retrieval.chunk_ids})
            if not limits.step():
                return AgentResult("I found partial evidence but hit the query limit.", route, True, trace)

        answer = self.generator.generate(question, retrieval)
        trace.append({"node": "generate", "refused": answer.refused})
        limits.step(answer.input_tokens + answer.output_tokens)

        return AgentResult(
            answer=answer.text,
            route=route,
            partial=limits.steps > limits.max_steps or limits.tokens > limits.max_tokens,
            steps=trace,
            citations=[
                {"file": c.file, "page": c.page, "chunk_id": c.chunk_id}
                for c in answer.citations
            ],
            tokens=limits.tokens,
        )
