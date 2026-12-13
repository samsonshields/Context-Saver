"""digest_logs: turn a noisy log file into a short list of distinct issues.

Most of the work is plain Python (no model): strip colors, keep lines at the chosen
level, group repeated messages, count them. The model only suggests likely causes.
"""

import re
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from ..llm import LLM, LLMError
from ..metrics import note
from ..pathguard import PathError, PathGuard

PROMPT = (Path(__file__).parent.parent / "prompts" / "logs_digest.md").read_text()

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
LEVEL = re.compile(r"\b(TRACE|DEBUG|INFO|NOTICE|WARN|WARNING|ERROR|ERR|SEVERE|FATAL|CRITICAL)\b",
                   re.IGNORECASE)
RANK = {"TRACE": 0, "DEBUG": 0, "INFO": 1, "NOTICE": 1, "WARN": 2, "WARNING": 2,
        "ERROR": 3, "ERR": 3, "SEVERE": 3, "FATAL": 4, "CRITICAL": 4}
MIN_RANK = {"all": -1, "warn": 2, "error": 3}
LABEL = {"all": "log", "warn": "warning/error", "error": "error"}
TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}")

VARIABLE_PARTS = [
    (re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.IGNORECASE), "<uuid>"),
    (re.compile(r"\b0x[0-9a-f]+\b|\b[0-9a-f]{8,}\b", re.IGNORECASE), "<hex>"),
    (re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b"), "<ip>"),
    (re.compile(r"\d+"), "<n>"),
]

MAX_GROUPS = 25


@dataclass
class Entry:
    level: str
    timestamp: str | None
    line: str
    last_detail: str = ""


@dataclass
class Group:
    level: str
    example: Entry
    count: int = 0
    first_seen: str | None = None
    last_seen: str | None = None


def parse_entries(text: str) -> list[Entry]:
    """One Entry per log line that has a level. Lines without a level (tracebacks,
    wrapped text) are continuations of the entry above them."""
    entries: list[Entry] = []
    for raw in text.splitlines():
        line = ANSI.sub("", raw).rstrip()
        if not line:
            continue
        match = LEVEL.search(line)
        if match:
            ts = TIMESTAMP.search(line)
            entries.append(Entry(match.group(1).upper(), ts.group(0) if ts else None, line))
        elif entries:
            entries[-1].last_detail = line.strip()
    return entries


def signature(entry: Entry) -> str:
    """The message with timestamps, ids and numbers blanked out, so repeats look identical."""
    text = TIMESTAMP.sub("", entry.line)
    for pattern, placeholder in VARIABLE_PARTS:
        text = pattern.sub(placeholder, text)
    return " ".join(text.split()) + " | " + entry.last_detail


def _parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("T", " ")[:19])


def group_entries(entries: list[Entry], level: str = "error", since: str | None = None) -> list[Group]:
    """Keep entries at or above `level` (and at/after `since`), grouped by signature,
    most severe and most frequent first."""
    min_rank = MIN_RANK[level]
    since_dt = _parse_time(since) if since else None
    groups: dict[str, Group] = {}
    for e in entries:
        if RANK[e.level] < min_rank:
            continue
        if since_dt and e.timestamp and _parse_time(e.timestamp) < since_dt:
            continue
        g = groups.setdefault(signature(e), Group(level=e.level, example=e))
        g.count += 1
        if e.timestamp:
            g.first_seen = g.first_seen or e.timestamp
            g.last_seen = e.timestamp
    return sorted(groups.values(), key=lambda g: (-RANK[g.level], -g.count))


def render(groups: list[Group]) -> str:
    lines = []
    for i, g in enumerate(groups[:MAX_GROUPS], 1):
        seen = f"{g.first_seen} → {g.last_seen}" if g.first_seen else "no timestamps"
        lines.append(f"{i}. [{g.level}] ×{g.count} · {seen}")
        lines.append(f"   {g.example.line[:300]}")
        if g.example.last_detail:
            lines.append(f"   ↳ {g.example.last_detail[:200]}")
    if len(groups) > MAX_GROUPS:
        lines.append(f"(+{len(groups) - MAX_GROUPS} more distinct issues not shown)")
    return "\n".join(lines)


def digest_logs(llm: LLM, guard: PathGuard, path: str,
                level: str = "error", since: str | None = None) -> str:
    start = time.perf_counter()
    if level not in MIN_RANK:
        return "Error: level must be 'error', 'warn' or 'all'."
    if since:
        try:
            _parse_time(since)
        except ValueError:
            return f"Error: could not read since={since!r}; use a format like 2026-12-01 14:00:00."
    try:
        text = guard.read(path)
    except PathError as e:
        return f"Error: {e}"

    note(input_chars=len(text))
    entries = parse_entries(text)
    groups = group_entries(entries, level, since)
    if not groups:
        return f"No {LABEL[level]} entries found in {Path(path).name} ({len(entries):,} entries scanned)."

    table = render(groups)
    try:
        causes = llm.chat(PROMPT, table)
    except LLMError as e:
        causes = f"(local model unavailable: {e})"

    seconds = time.perf_counter() - start
    matched = sum(g.count for g in groups)
    return (f"{len(groups)} distinct {LABEL[level]} issue(s) in {Path(path).name} "
            f"({matched:,} matching entries out of {len(entries):,}):\n\n"
            f"{table}\n\n"
            f"Likely causes (local model's guess, check before acting):\n{causes}\n\n"
            f"[source: {len(text):,} chars → digest: {len(table) + len(causes):,} chars · "
            f"{seconds:.1f}s · model {llm.cfg.model}]")