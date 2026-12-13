"""server_status: one report on whether Context Saver is ready to use.

Checks the model server and whether each configured model is loaded, which folders
are readable, the notes index, and the main settings. It never raises: every part
reports its own problem so the rest of the report still appears.
"""

import json
import sqlite3
import time
import urllib.request
from contextlib import closing
from pathlib import Path
from urllib.error import HTTPError, URLError

from ..config import Config
from ..metrics import read_records, summarize

TIMEOUT_S = 3


def _get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=TIMEOUT_S) as resp:
        return json.load(resp)


def model_states(base_url: str) -> dict[str, str] | None:
    """Map each model id on the server to 'loaded', 'not-loaded' or 'available'.
    Returns None if nothing answers at base_url."""
    root = base_url.rstrip("/").removesuffix("/v1")
    try:
        # LM Studio / Bionic's own API also says whether each model is loaded in memory.
        data = _get_json(f"{root}/api/v0/models")
        return {m["id"]: m.get("state", "available") for m in data["data"]}
    except HTTPError:
        pass  # a server answered, but not with that API: try the standard one below
    except (URLError, TimeoutError):
        return None  # nothing is listening
    except (ValueError, KeyError, TypeError):
        pass  # unexpected reply: try the standard one below
    try:
        # The standard OpenAI-compatible list: which models exist, not whether they are loaded.
        data = _get_json(f"{base_url.rstrip('/')}/models")
        return {m["id"]: "available" for m in data["data"]}
    except (URLError, TimeoutError, ValueError, KeyError, TypeError):
        return None


def _model_line(label: str, model: str, base_url: str, states: dict[str, str] | None) -> str:
    where = f"{model} at {base_url}"
    if states is None:
        return (f"{label}: {where}: SERVER NOT REACHABLE. Open Bionic and start the server, "
                "or run `lms server start --port 1235`.")
    state = states.get(model)
    if state is None:
        others = ", ".join(sorted(states)) or "none"
        return f"{label}: {where}: MODEL NOT FOUND. The server has: {others}."
    if state == "loaded":
        return f"{label}: {where}: loaded"
    if state == "not-loaded":
        return (f"{label}: {where}: downloaded but NOT LOADED. The first request will load it "
                f"(slow), or run `lms load {model}`.")
    return f"{label}: {where}: available (this server does not report whether it is loaded)"


def _index_line(index_path: str) -> str:
    path = Path(index_path).expanduser()
    if not path.exists():
        return f"notes index: {path}: not built yet (search_notes builds it on first use)"
    try:
        # mode=ro opens the database read-only: checking status never changes anything
        with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as con:
            files = con.execute("SELECT COUNT(*) FROM files").fetchone()[0]
            passages = con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    except sqlite3.Error as e:
        return f"notes index: {path}: UNREADABLE ({e}). Run index_notes with force=true."
    size_kb = path.stat().st_size / 1024
    return f"notes index: {path}: {files} files, {passages} passages, {size_kb:,.0f} KB"


def _folder_state(folder: str) -> str:
    path = Path(folder).expanduser()
    return f"{folder} ({'ok' if path.is_dir() else 'MISSING'})"


def _change(reduction: float) -> str:
    """0.9 -> '90.0% fewer'; -0.15 -> '15.0% more' (the reply was bigger than the input)."""
    return f"{reduction:.1%} fewer" if reduction >= 0 else f"{-reduction:.1%} more"


def _calls(n: int) -> str:
    return f"{n} call{'s' if n != 1 else ''}"


def _savings_lines(metrics_path: str) -> list[str]:
    path = Path(metrics_path).expanduser()
    s = summarize(read_records(metrics_path))
    if not s["calls"]:
        return [f"  no tool calls recorded yet ({path})"]
    lines = [f"  {_calls(s['calls'])} ({s['failed']} failed), logged in {path}"]
    if s["reduction"] is not None:
        lines.append(f"  {s['tokens_in']:,} estimated tokens read locally → {s['tokens_out']:,} sent "
                     f"to Claude: {_change(s['reduction'])} overall, "
                     f"{_change(s['avg_reduction'])} on average per call")
    lines.append(f"  latency: p50 {s['p50_ms'] / 1000:.1f}s · p95 {s['p95_ms'] / 1000:.1f}s"
                 if s["p50_ms"] is not None else "  latency: no successful calls yet")
    for tool, t in sorted(s["by_tool"].items()):
        saved = f", {_change(1 - t['out'] / t['in'])} tokens" if t["in"] else ""
        failed = f", {t['failed']} failed" if t["failed"] else ""
        lines.append(f"  - {tool}: {_calls(t['calls'])}{failed}{saved}")
    return lines


def server_status(config: Config) -> str:
    start = time.perf_counter()
    chat, emb, safety, notes, chunking = (config.chat, config.embeddings, config.safety,
                                          config.notes, config.chunking)

    states: dict[str, dict[str, str] | None] = {}  # one request per distinct server
    for url in {chat.base_url, emb.base_url}:
        states[url] = model_states(url)

    roots = ", ".join(_folder_state(r) for r in safety.allowed_roots) or "NONE (no file can be read)"
    notes_root = _folder_state(notes.root) if notes.root else "not set (pass `folder` to search_notes)"

    lines = [
        "Context Saver status",
        "",
        "Models",
        "  " + _model_line(f"chat ({chat.backend})", chat.model, chat.base_url, states[chat.base_url]),
        "  " + _model_line("embeddings", emb.model, emb.base_url, states[emb.base_url]),
        "",
        "Files",
        f"  allowed folders: {roots}",
        f"  notes folder: {notes_root}",
        "  " + _index_line(notes.index_path),
        "",
        "Settings",
        (f"  chunks: {chunking.chunk_chars:,} chars, {chunking.overlap_chars} overlap, "
        f"{chunking.map_workers} at a time · max file size {safety.max_file_bytes:,} bytes"),
        (f"  {len(safety.deny_patterns)} secret-file patterns and {len(safety.ignore)} ignored folder "
        "names are never read"),
        "",
        "Savings so far",
        *_savings_lines(config.metrics.path),
        "",
        f"[checked in {time.perf_counter() - start:.1f}s]",
    ]
    return "\n".join(lines)
