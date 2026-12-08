"""Assemble and run a chain of stages."""

from __future__ import annotations

import time
from typing import Any

from ..config.schema import AppConfig
from ..store.base import Filters
from .base import ModuleContext, ModuleDeps
from .registry import STAGES, build


class ModularPipeline:
    """A pipeline whose five stages are chosen by name.

    The assembly is a mapping of stage to module name. Replacing one stage
    means changing one entry in that mapping; nothing else in the pipeline is
    aware of which implementation is behind it.
    """

    def __init__(
        self,
        cfg: AppConfig,
        deps: ModuleDeps,
        assembly: dict[str, str],
        params: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        self.cfg = cfg
        self.deps = deps
        self.assembly = dict(assembly)
        self.params = {stage: dict(values) for stage, values in (params or {}).items()}
        self.modules = self._assemble()

    def _assemble(self) -> dict[str, Any]:
        modules: dict[str, Any] = {}
        for stage in STAGES:
            name = self.assembly.get(stage)
            if not name:
                raise ValueError(f"assembly is missing a module for stage {stage!r}")
            modules[stage] = build(stage, name, **self.params.get(stage, {}))
        return modules

    def with_assembly(self, assembly: dict[str, str]) -> ModularPipeline:
        """Return a copy of this pipeline with some stages replaced."""
        merged = {**self.assembly, **assembly}
        return ModularPipeline(self.cfg, self.deps, merged, self.params)

    def run(self, query: str, filters: Filters | None = None) -> ModuleContext:
        """Run the five stages in order and return the final context."""
        ctx = ModuleContext(query=query, filters=filters or Filters())
        for stage in STAGES:
            module = self.modules[stage]
            started = time.perf_counter()
            ctx = module.run(ctx, self.deps)
            ctx.trace.append(
                {
                    "stage": stage,
                    "module": module.name,
                    "ms": round((time.perf_counter() - started) * 1000, 3),
                }
            )
        return ctx

    def describe(self) -> dict[str, Any]:
        """Describe the assembled pipeline, for the API and the docs."""
        return {
            "assembly": dict(self.assembly),
            "stages": [
                {"stage": stage, "module": module.name}
                for stage, module in self.modules.items()
            ],
        }
