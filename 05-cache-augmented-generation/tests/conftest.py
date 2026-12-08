from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from core.api.app_factory import create_app
from core.config.loader import load_config


@pytest.fixture(scope="session", autouse=True)
def generated_data():
    if not Path("data/generated/northwind/orders.db").exists():
        subprocess.run([sys.executable, "data/synthetic/generate.py"], check=True)


@pytest.fixture
def app_for():
    def factory(config_path: str):
        cfg = load_config(config_path)
        app = create_app(cfg)
        runtime = app.state.runtime
        if not cfg.tenancy.enabled and not cfg.sql.enabled:
            runtime.ingest.ingest_path(cfg.docs_path)
            # The cache holds the encoded corpus, so it is built when the
            # corpus is indexed, not when the first question arrives.
            if runtime.cache is not None:
                runtime.cache.build(runtime.store.all_chunks())
        return app

    return factory


@pytest.fixture
def client_for(app_for):
    def factory(config_path: str):
        return TestClient(app_for(config_path))

    return factory
