from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass, field


@dataclass
class LLMResult:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None
    meta: dict = field(default_factory=dict)


class ChatLLM(ABC):
    name: str

    @abstractmethod
    def complete(
        self,
        system: str,
        messages: list[dict],
        max_tokens: int = 700,
        temperature: float = 0.0,
    ) -> LLMResult: ...

    def stream(
        self,
        system: str,
        messages: list[dict],
        max_tokens: int = 700,
        temperature: float = 0.0,
    ) -> Iterator[str]:
        yield self.complete(system, messages, max_tokens, temperature).text


class Embedder(ABC):
    name: str
    dim: int

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class Reranker(ABC):
    name: str

    @abstractmethod
    def score(self, query: str, passages: list[str]) -> list[float]: ...


class Entailment(ABC):
    name: str

    @abstractmethod
    def entails(self, premise: str, hypothesis: str) -> float: ...
