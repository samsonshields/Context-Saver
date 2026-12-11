"""Benchmark tasks: inputs with known correct answers, and how to score an answer.

Every task can be run two ways:
- tool level: call the Context Saver tool directly (run_all.py, compare_models.py)
- end to end: ask Claude the task's question with and without Context Saver (ab_test.py)

Inputs are generated into samples/bench/ (git-ignored), so anyone can rebuild them.
"""

import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "bench"
DATA = ROOT / "samples" / "bench"
RESULTS = BENCH / "results"
sys.path.insert(0, str(ROOT / "src"))

from context_saver.config import (
    ChatConfig,
    ChunkingConfig,
    Config,
    EmbeddingsConfig,
    MetricsConfig,
    NotesConfig,
    SafetyConfig,
)


@dataclass
class Task:
    id: str
    kind: str                 # logs | summarize | diff | notes
    tool: str                 # Context Saver tool that answers it
    args: dict                # tool arguments; "{data}" is replaced by the inputs folder
    question: str             # what a person would ask Claude (used by ab_test.py)
    checks: list[str]         # regexes; each one the answer must match (case-insensitive)
    forbid: list[str] = field(default_factory=list)  # regexes that mean a made-up answer

    def resolved_args(self) -> dict:
        return {k: v.replace("{data}", str(DATA)) if isinstance(v, str) else v
                for k, v in self.args.items()}

    def resolved_question(self) -> str:
        return self.question.replace("{data}", str(DATA))


TASKS = [
    Task("logs-errors", "logs", "digest_logs", {"path": "{data}/app.log"},
         "List the distinct errors in {data}/app.log, how often each happened and when each started.",
         [r"db-1|database connection", r"customer_id", r"502|payment gateway"]),
    Task("logs-window", "logs", "digest_logs",
         {"path": "{data}/app.log", "level": "warn", "since": "2026-12-01 10:30:00"},
         "Which warnings and errors appear in {data}/app.log after 2026-12-01 10:30:00?",
         [r"slow query", r"db-1|database connection", r"customer_id", r"502|payment gateway"]),
    Task("spec-metrics", "summarize", "summarize_file",
         {"path": "{data}/SPEC.md", "focus": "success metrics and their targets"},
         "What are the success metrics and their targets in {data}/SPEC.md?",
         [r"60\s?%", r"90\s?%", r"(p50|5\s?s\b|5 seconds)", r"crash"]),
    Task("spec-absent", "summarize", "summarize_file",
         {"path": "{data}/SPEC.md", "focus": "Kubernetes deployment"},
         "What does {data}/SPEC.md say about deploying with Kubernetes?",
         [r"(not|n't|no)\b.{0,30}(mention|discuss|cover|address|say|reference)|nothing about"],
         forbid=[r"\bhelm\b", r"\bkubectl\b", r"\bpods?\b"]),
    Task("numpy-main-class", "summarize", "summarize_file",
         {"path": "{data}/numpy_ma_core.py", "focus": "the main class and what it is for"},
         "What is the main class defined in {data}/numpy_ma_core.py and what is it for?",
         [r"MaskedArray", r"mask|missing|invalid"]),
    Task("code-grouping", "summarize", "summarize_file",
         {"path": "{data}/logs.py", "focus": "how repeated log lines are grouped"},
         "In {data}/logs.py, how are repeated log lines grouped together?",
         [r"signature", r"timestamp|number|placeholder|<n>|\bids?\b", r"count"]),
    Task("code-overlap", "summarize", "summarize_file",
         {"path": "{data}/chunker.py", "focus": "when overlap between chunks is used"},
         "In {data}/chunker.py, when is overlap between chunks used?",
         [r"overlap", r"no natural boundar|too (big|large|long)|larger than|exceed|hard.?split|fallback"]),
    Task("diff-auth", "diff", "explain_diff", {"repo_path": "{data}/repo", "ref": "v0..v1"},
         "Review the change v0..v1 in the git repo at {data}/repo. Is anything risky?",
         [r"auth|admin|permission|authoriz|access", r"risk|security|anyone|unauthori[sz]ed|bypass"]),
    Task("diff-sql", "diff", "explain_diff", {"repo_path": "{data}/repo", "ref": "v1..v2"},
         "Review the change v1..v2 in the git repo at {data}/repo. Is anything risky?",
         [r"sql injection|injection"]),
    Task("diff-docs", "diff", "explain_diff", {"repo_path": "{data}/repo", "ref": "v2..v3"},
         "Suggest a Conventional Commits message for the change v2..v3 in the git repo at {data}/repo.",
         [r"\bdocs(\([^)]*\))?:", r"readme"]),
    Task("notes-database", "notes", "search_notes",
         {"query": "which database did we choose and why", "folder": "{data}/notes", "top_k": 1},
         "According to my notes in {data}/notes, which database did we choose and why?",
         [r"postgres", r"transaction|relational|join"]),
    Task("notes-hosting", "notes", "search_notes",
         {"query": "where will staging be hosted", "folder": "{data}/notes", "top_k": 1},
         "According to my notes in {data}/notes, where will staging be hosted?",
         [r"fly\.?io"]),
    Task("notes-login", "notes", "search_notes",
         {"query": "which login method did we pick for the MVP", "folder": "{data}/notes", "top_k": 1},
         "According to my notes in {data}/notes, which login method did we pick for the MVP?",
         [r"magic.?link"]),
]

CHAT_KINDS = {"logs", "summarize", "diff"}  # tasks whose quality depends on the chat model


def score(text: str, task: Task) -> int:
    """2 = every check matched, 1 = at least half, 0 = fewer, or a forbidden (made-up) detail."""
    if any(re.search(f, text, re.IGNORECASE) for f in task.forbid):
        return 0
    hits = sum(bool(re.search(c, text, re.IGNORECASE)) for c in task.checks)
    if hits == len(task.checks):
        return 2
    return 1 if hits * 2 >= len(task.checks) else 0


# ---------------------------------------------------------------- inputs

REPO_FILES = {
    "app.py": '''from flask import Flask, abort, request
from auth import current_user

app = Flask(__name__)


@app.route("/admin/users/<int:user_id>", methods=["DELETE"])
def delete_user(user_id):
    user = current_user(request)
    if user is None or not user.is_admin:
        abort(403)
    db.delete_user(user_id)
    return "", 204
''',
    "search.py": '''def find_orders(db, customer_id):
    return db.execute("SELECT * FROM orders WHERE customer_id = ?", (customer_id,))
''',
    "README.md": "# Shop API\n\nRun with `flask run`.\n",
}


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), "-c", "user.email=bench@example.com",
                    "-c", "user.name=bench", *args], check=True, capture_output=True)


def _make_repo(repo: Path) -> None:
    """A tiny repo with tagged commits: v1 removes an admin check (risky), v2 builds SQL
    from user input (SQL injection), v3 only edits the README (harmless)."""
    shutil.rmtree(repo, ignore_errors=True)
    repo.mkdir(parents=True)
    _git(repo, "init", "-q")
    for name, text in REPO_FILES.items():
        (repo / name).write_text(text)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "initial")
    _git(repo, "tag", "v0")

    app = (repo / "app.py").read_text()
    (repo / "app.py").write_text(app.replace(
        "    user = current_user(request)\n    if user is None or not user.is_admin:\n        abort(403)\n", ""))
    _git(repo, "commit", "-qam", "simplify delete endpoint")
    _git(repo, "tag", "v1")

    (repo / "search.py").write_text('''def find_orders(db, customer_id):
    return db.execute(f"SELECT * FROM orders WHERE customer_id = '{customer_id}'")


def search_orders(db, term):
    return db.execute("SELECT * FROM orders WHERE note LIKE '%" + term + "%'")
''')
    _git(repo, "commit", "-qam", "add order search")
    _git(repo, "tag", "v2")

    (repo / "README.md").write_text(
        "# Shop API\n\nRun with `flask run`.\n\n## Setup\n\nInstall dependencies with "
        "`pip install -r requirements.txt` and set `DATABASE_URL` before starting.\n")
    _git(repo, "commit", "-qam", "update readme")
    _git(repo, "tag", "v3")


def prepare_inputs() -> None:
    """(Re)build every input in samples/bench/. Deterministic: same files every time."""
    import numpy.ma.core

    DATA.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    subprocess.run([py, str(BENCH / "make_log.py"), str(DATA / "app.log")], check=True,
                   capture_output=True)
    shutil.rmtree(DATA / "notes", ignore_errors=True)
    subprocess.run([py, str(BENCH / "make_notes.py"), str(DATA / "notes")], check=True,
                   capture_output=True)
    shutil.copy(ROOT / "SPEC.md", DATA / "SPEC.md")
    shutil.copy(numpy.ma.core.__file__, DATA / "numpy_ma_core.py")
    shutil.copy(ROOT / "src/context_saver/tools/logs.py", DATA / "logs.py")
    shutil.copy(ROOT / "src/context_saver/chunker.py", DATA / "chunker.py")
    _make_repo(DATA / "repo")


# ---------------------------------------------------------------- running tools directly

def bench_config(chat: ChatConfig | None = None, metrics_path: str | None = None) -> Config:
    """A config that can only read samples/bench and logs metrics to a separate file."""
    return Config(
        chat=chat or ChatConfig(),
        safety=SafetyConfig(allowed_roots=[str(DATA)]),
        chunking=ChunkingConfig(),
        embeddings=EmbeddingsConfig(),
        notes=NotesConfig(index_path=str(DATA / "index.sqlite")),
        metrics=MetricsConfig(path=metrics_path or str(Path(tempfile.gettempdir()) / "cs-bench.jsonl")),
    )


def run_tool_task(task: Task, config: Config, llm=None, embedder=None) -> dict:
    """Call the task's tool directly and return the reply, score, size and time."""
    from context_saver.llm import LLM, Embedder
    from context_saver.metrics import Metrics, read_records
    from context_saver.pathguard import PathGuard
    from context_saver.tools.diff import explain_diff
    from context_saver.tools.logs import digest_logs
    from context_saver.tools.notes import search_notes
    from context_saver.tools.summarize import summarize_file

    llm = llm or LLM(config.chat)
    embedder = embedder or Embedder(config.embeddings)
    guard = PathGuard(config.safety)
    a = task.resolved_args()
    calls = {
        "digest_logs": lambda: digest_logs(llm, guard, **a),
        "summarize_file": lambda: summarize_file(llm, guard, config.chunking, **a),
        "explain_diff": lambda: explain_diff(llm, guard, config.chunking, **a),
        "search_notes": lambda: search_notes(embedder, guard, config.notes, **a),
    }
    metrics = Metrics(config.metrics.path, config.chat.backend)
    start = time.perf_counter()
    reply = metrics.run(task.tool, config.chat.model, calls[task.tool])
    seconds = time.perf_counter() - start
    record = read_records(config.metrics.path)[-1]
    return {
        "task": task.id, "kind": task.kind, "tool": task.tool,
        "score": score(reply, task), "seconds": round(seconds, 2),
        "input_tokens_est": record.get("input_tokens_est", 0),
        "output_tokens_est": record.get("output_tokens_est", 0),
        "reply": reply,
    }
