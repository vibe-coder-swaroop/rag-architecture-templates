"""Registry of pipeline modules.

Each module declares the stage it belongs to and the name it is selected by.
The name is what appears in configuration, so swapping a module is a
configuration change rather than a code change.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .base import Stage

# The five stages of the pipeline, in the order they run.
STAGES: tuple[str, ...] = ("routing", "retrieval", "reasoning", "generation", "postprocess")

_MODULES: dict[tuple[str, str], type[Stage]] = {}


def register(stage: str, name: str, description: str = "") -> Callable[[type[Stage]], type[Stage]]:
    """Class decorator that files a module under ``(stage, name)``."""
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}; expected one of {STAGES}")

    def decorate(cls: type[Stage]) -> type[Stage]:
        summary = description or (cls.__doc__ or "").strip().splitlines()[0]
        cls.stage = stage
        cls.name = name
        cls.description = summary
        _MODULES[(stage, name)] = cls
        return cls

    return decorate


def get(stage: str, name: str) -> type[Stage]:
    """Return the module class registered for ``(stage, name)``."""
    try:
        return _MODULES[(stage, name)]
    except KeyError:
        raise KeyError(f"no module {name!r} for stage {stage!r}") from None


def catalogue(stage: str | None = None) -> list[dict[str, str]]:
    """List the registered modules, optionally for one stage only."""
    return [
        {"stage": st, "name": name, "description": cls.description}
        for (st, name), cls in sorted(_MODULES.items())
        if stage is None or st == stage
    ]


def build(stage: str, name: str, **params: Any) -> Stage:
    """Instantiate a module with its stage parameters."""
    return get(stage, name)(**params)


# Importing the built-in modules registers them. It sits at the bottom of the
# file so that ``register`` already exists when the modules import it back.
from . import stages as _stages  # noqa: E402,F401
