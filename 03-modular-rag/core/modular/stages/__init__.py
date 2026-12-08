"""Built-in pipeline modules.

Importing this package registers every shipped module in the registry, so
``catalogue()`` lists them.
"""

from . import generation, postprocess, reasoning, retrieval, routing  # noqa: F401

__all__ = ["generation", "postprocess", "reasoning", "retrieval", "routing"]
