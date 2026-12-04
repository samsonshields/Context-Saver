"""Load settings from config.toml at the project root."""

import tomllib
from dataclasses import dataclass
from pathlib import Path

# src/context_saver/config.py -> parents[2] is the project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config.toml"


@dataclass(frozen=True)
class ChatConfig:
    backend: str = "lmstudio"
    base_url: str = "http://localhost:1235/v1"
    model: str = "qwen3.5-9b-mlx"
    temperature: float = 0.2
    max_tokens: int = 800
    timeout_s: float = 120
    skip_thinking: bool = True
    strip_thinking: bool = True


@dataclass(frozen=True)
class Config:
    chat: ChatConfig


def load_config(path: Path = CONFIG_PATH) -> Config:
    data = tomllib.loads(path.read_text()) if path.exists() else {}
    return Config(chat=ChatConfig(**data.get("chat", {})))