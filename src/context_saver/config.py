"""Load settings from config.toml at the project root."""

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

# src/context_saver/config.py -> parents[2] is the project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
# CONTEXT_SAVER_CONFIG lets a run use another config file (the benchmarks use this).
CONFIG_PATH = Path(os.environ.get("CONTEXT_SAVER_CONFIG", PROJECT_ROOT / "config.toml"))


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
class SafetyConfig:
    allowed_roots: list[str] = field(default_factory=list)  # empty = nothing is readable
    max_file_bytes: int = 2_000_000
    ignore: list[str] = field(default_factory=lambda: [
        ".git", "node_modules", ".venv", "__pycache__", "dist", "build"])
    deny_patterns: list[str] = field(default_factory=lambda: [
        ".env", ".env.*", "*.pem", "*.key", "*.p12", "id_rsa*", "id_ed25519*", "id_ecdsa*",
        ".ssh", ".aws", ".netrc", "*credentials*", "*secret*"])


@dataclass(frozen=True)
class ChunkingConfig:
    chunk_chars: int = 12_000    # size of each piece sent to the model (~3,000 tokens)
    overlap_chars: int = 300     # repeated between pieces when a block has to be cut
    map_workers: int = 2         # pieces summarized at the same time


@dataclass(frozen=True)
class EmbeddingsConfig:
    base_url: str = "http://localhost:1235/v1"
    model: str = "text-embedding-nomic-embed-text-v1.5"
    timeout_s: float = 60


@dataclass(frozen=True)
class NotesConfig:
    root: str = ""                                 # default folder for search_notes
    index_path: str = "~/.context-saver/index.sqlite"


@dataclass(frozen=True)
class MetricsConfig:
    path: str = "~/.context-saver/metrics.jsonl"


@dataclass(frozen=True)
class Config:
    chat: ChatConfig
    safety: SafetyConfig
    chunking: ChunkingConfig
    embeddings: EmbeddingsConfig
    notes: NotesConfig
    metrics: MetricsConfig


def load_config(path: Path = CONFIG_PATH) -> Config:
    data = tomllib.loads(path.read_text()) if path.exists() else {}
    return Config(
        chat=ChatConfig(**data.get("chat", {})),
        safety=SafetyConfig(**data.get("safety", {})),
        chunking=ChunkingConfig(**data.get("chunking", {})),
        embeddings=EmbeddingsConfig(**data.get("embeddings", {})),
        notes=NotesConfig(**data.get("notes", {})),
        metrics=MetricsConfig(**data.get("metrics", {})),
    )