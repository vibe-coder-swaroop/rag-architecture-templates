from pathlib import Path

from core.api import create_app
from core.config import load_config

app = create_app(load_config(Path(__file__).with_name("config.yaml")))
