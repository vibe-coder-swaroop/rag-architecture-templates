from __future__ import annotations

import json
import logging
import sys


def configure(level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger("rag-suite")
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


def log_query(logger: logging.Logger, **fields) -> None:
    logger.info(json.dumps(fields, sort_keys=True, default=str))
