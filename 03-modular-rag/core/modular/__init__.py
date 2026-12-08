"""Modular RAG: five pipeline stages that can be swapped independently."""

from .base import ModuleContext, ModuleDeps, Stage
from .pipeline import ModularPipeline
from .registry import STAGES, build, catalogue, get, register

__all__ = [
    "STAGES",
    "ModuleContext",
    "ModuleDeps",
    "ModularPipeline",
    "Stage",
    "build",
    "catalogue",
    "get",
    "register",
]
