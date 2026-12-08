"""Contracts for the modular RAG pipeline.

A modular pipeline is five stages in a fixed order:

    routing -> retrieval -> reasoning -> generation -> postprocess

Every stage is a small object with a ``run`` method that receives one
:class:`ModuleContext` and returns it. The context is the only thing passed
between stages, so a stage can be replaced without touching its neighbours:
the contract is the context, not the code around it.

Modules are looked up by ``(stage, name)`` in :mod:`core.modular.registry`,
which means the assembly of a pipeline can live in configuration instead of
in code.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from ..adapters.base import ChatLLM
from ..config.schema import AppConfig
from ..generation.generate import Answer, Generator
from ..retrieval.pipeline import RetrievalPipeline, RetrievalResult
from ..store.base import Filters
from ..verify.claims import Verifier


@dataclass
class ModuleContext:
    """The state that travels down the pipeline."""

    query: str
    filters: Filters = field(default_factory=Filters)
    route: str = "retrieve"
    retrieval: RetrievalResult = field(default_factory=RetrievalResult)
    answer: Answer | None = None
    text: str = ""
    refused: bool = False
    citations: list[dict[str, Any]] = field(default_factory=list)
    claims: list[dict[str, Any]] = field(default_factory=list)
    needs_review: bool = False
    coverage: float = 0.0
    notes: list[str] = field(default_factory=list)
    trace: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class ModuleDeps:
    """The collaborators a stage is allowed to reach for."""

    cfg: AppConfig
    llm: ChatLLM
    retrieval: RetrievalPipeline
    generator: Generator
    verifier: Verifier | None = None


class Stage(ABC):
    """Base class for every pipeline module.

    ``stage`` and ``name`` are filled in by the
    :func:`core.modular.registry.register` decorator, which is what puts a
    module into the catalogue.
    """

    stage: str = ""
    name: str = ""
    description: str = ""

    def __init__(self, **params: Any) -> None:
        """Accept the stage parameters, whatever the module does with them."""
        self.params = dict(params)

    @abstractmethod
    def run(self, ctx: ModuleContext, deps: ModuleDeps) -> ModuleContext:
        """Process the context and return it."""
