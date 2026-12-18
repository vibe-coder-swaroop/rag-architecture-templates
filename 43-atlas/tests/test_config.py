import pytest
from pydantic import ValidationError

from core.config.schema import AppConfig


def test_unknown_config_key_is_rejected():
    with pytest.raises(ValidationError):
        AppConfig(variant="x", made_up=True)


def test_config_hash_is_stable():
    a = AppConfig(variant="x")
    b = AppConfig(variant="x")
    assert a.config_hash() == b.config_hash()
