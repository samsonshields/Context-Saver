"""Decide which files the tools may read. Every file read goes through PathGuard.read()."""

from fnmatch import fnmatch
from pathlib import Path
from .config import SafetyConfig


class PathError(Exception):
    """The file may not be read. The message is written to be shown to the agent."""


class PathGuard:
    def __init__(self, cfg: SafetyConfig):
        self.cfg = cfg
        # resolve() turns roots into real absolute paths, so the comparison below is like-for-like
        self.roots = [Path(r).expanduser().resolve() for r in cfg.allowed_roots]

    def check(self, path: str) -> Path:
        """Return the real path of a file that may be read, or raise PathError explaining why not."""
        p = Path(path).expanduser()
        if not p.is_absolute():
            raise PathError(f"Use an absolute path (got '{path}').")

        # resolve() follows symlinks and removes '..', so tricks can't escape the allowed roots
        real = p.resolve()
        root = next((r for r in self.roots if real.is_relative_to(r)), None)
        if root is None:
            allowed = ", ".join(str(r) for r in self.roots) or "none configured"
            raise PathError(f"{path} is outside the allowed folders ({allowed}).")

        for part in real.relative_to(root).parts:
            if part in self.cfg.ignore:
                raise PathError(f"{path} is inside an ignored folder ('{part}').")
            if any(fnmatch(part.lower(), pat.lower()) for pat in self.cfg.deny_patterns):
                raise PathError(f"{path} looks like a secret or credentials file; refusing to read it.")

        if not real.is_file():
            raise PathError(f"{path} is not a file.")
        size = real.stat().st_size
        if size > self.cfg.max_file_bytes:
            raise PathError(f"{path} is {size:,} bytes; the limit is {self.cfg.max_file_bytes:,}.")
        with real.open("rb") as f:
            if b"\0" in f.read(8192):
                raise PathError(f"{path} looks like a binary file.")
        return real

    def read(self, path: str) -> str:
        real = self.check(path)
        try:
            return real.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            raise PathError(f"{path} is not a UTF-8 text file.") from None