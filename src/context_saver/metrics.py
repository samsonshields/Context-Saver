"""Record one line of metrics per tool call in metrics.jsonl, and add them up.

How the numbers get filled in:
- run() wraps a tool call: it times it, measures the reply, and writes the line.
- Inside the tool, note(input_chars=..., chunks=...) adds what only the tool knows,
  such as how much text it read. Outside run() (e.g. in tests) note() does nothing.

Writing metrics must never break a tool, so write errors are only reported on stderr.
"""

import json
import math
import sys
import threading
import time
from collections.abc import Callable
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path

CHARS_PER_TOKEN = 4  # rough rule of thumb for English text and code (spec §9.2)

_current: ContextVar[dict | None] = ContextVar("metrics_record", default=None)
_write_lock = threading.Lock()


def estimate_tokens(chars: int) -> int:
    return math.ceil(chars / CHARS_PER_TOKEN)


def note(**fields) -> None:
    """Add fields to the metrics line of the tool call in progress (no-op outside run())."""
    record = _current.get()
    if record is not None:
        record.update(fields)


class Metrics:
    def __init__(self, path: str, backend: str):
        self.path = Path(path).expanduser()
        self.backend = backend

    def run(self, tool: str, model: str, call: Callable[[], str]) -> str:
        """Run one tool call and append its metrics line. Returns the tool's reply unchanged."""
        record: dict = {"tool": tool, "model": model, "backend": self.backend}
        token = _current.set(record)
        start = time.perf_counter()
        try:
            reply = call()
        except Exception as e:
            record.update(ok=False, error=type(e).__name__, output_chars=0)
            raise
        else:
            record.update(ok=not reply.startswith("Error:"), output_chars=len(reply))
            return reply
        finally:
            _current.reset(token)
            record["latency_ms"] = round((time.perf_counter() - start) * 1000)
            self._write(record)

    def _write(self, record: dict) -> None:
        line = {"ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), **record}
        if "input_chars" in line:
            line["input_tokens_est"] = estimate_tokens(line["input_chars"])
        line["output_tokens_est"] = estimate_tokens(line.get("output_chars", 0))
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with _write_lock, self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(line) + "\n")
        except OSError as e:
            print(f"context-saver: could not write metrics to {self.path}: {e}", file=sys.stderr)


def read_records(path: str) -> list[dict]:
    """Every readable line of the metrics file; broken lines are skipped."""
    file = Path(path).expanduser()
    if not file.exists():
        return []
    records = []
    for line in file.read_text(encoding="utf-8").splitlines():
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile: the smallest value that pct% of values are at or below."""
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]


def summarize(records: list[dict]) -> dict:
    """Totals over all calls. Savings only count calls that read something (input_chars).

    Two kinds of reduction, because they answer different questions:
    - overall: 1 - (all tokens out / all tokens in). Dominated by the biggest inputs.
    - average per call: the mean of each call's own reduction (the spec's definition, §9.2).
    """
    tokens_in = tokens_out = 0
    per_call: list[float] = []
    by_tool: dict[str, dict] = {}
    for r in records:
        t = by_tool.setdefault(r["tool"], {"calls": 0, "failed": 0, "in": 0, "out": 0})
        t["calls"] += 1
        t["failed"] += 0 if r.get("ok") else 1
        if r.get("ok") and "input_chars" in r:  # only calls that read something can save tokens
            t["in"] += r["input_tokens_est"]
            t["out"] += r["output_tokens_est"]
            tokens_in += r["input_tokens_est"]
            tokens_out += r["output_tokens_est"]
            if r["input_tokens_est"]:
                per_call.append(1 - r["output_tokens_est"] / r["input_tokens_est"])
    latencies = [r["latency_ms"] for r in records if r.get("ok")]
    return {
        "calls": len(records),
        "failed": sum(1 for r in records if not r.get("ok")),
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "reduction": 1 - tokens_out / tokens_in if tokens_in else None,
        "avg_reduction": sum(per_call) / len(per_call) if per_call else None,
        "p50_ms": percentile(latencies, 50) if latencies else None,
        "p95_ms": percentile(latencies, 95) if latencies else None,
        "by_tool": by_tool,
    }
