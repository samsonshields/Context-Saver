# Context Saver

[![CI](https://github.com/samsonshields/LocalAgent/actions/workflows/ci.yml/badge.svg)](https://github.com/samsonshields/LocalAgent/actions/workflows/ci.yml)

An MCP server that lets Claude Code hand token-heavy reading jobs to a **local LLM**.
Claude gets back a short digest, not the whole log file, diff or module.

The local model is Qwen 3.5 9B (MLX, 4-bit), served by LM Studio on a MacBook. Reading
runs on your machine: the raw content never goes to the cloud model, and it doesn't fill
Claude's context window.

```
> What errors are in /var/log/app.log?

  context-saver · digest_logs        1.3 MB log → 1,100-char digest in 1.6 s

  3 distinct error issues (517 entries):
  1. [ERROR] ×466 · 08:40 → 10:38  db.pool: Database connection failed: timeout (host=db-1)
  2. [ERROR] ×41  · 09:20 → 10:37  api.orders: KeyError: 'customer_id'
  3. [ERROR] ×10  · 10:08 → 10:33  payments: Payment gateway returned 502
  Likely causes: …
```

## How it works

```mermaid
flowchart LR
    CC["Claude Code"] -- "MCP (JSON-RPC over stdio)" --> S["Context Saver<br/>server.py"]
    S --> T["Tools<br/>summarize_file · digest_logs<br/>explain_diff · search_notes"]
    T --> G{"PathGuard<br/>allowed folders,<br/>secret files denied"}
    G --> F[("Files, logs,<br/>git repos, notes")]
    T --> C["Chunker<br/>map-reduce, 2 workers"]
    C --> L["LM Studio :1235<br/>Qwen 3.5 9B MLX<br/>nomic embeddings"]
    T --> M[("metrics.jsonl")]
```

- **Plain Python does the exact work; the model only summarizes.** For example,
  `digest_logs` parses, filters and groups log lines itself (stripping ANSI codes, joining
  tracebacks to their error line, replacing IDs and numbers with placeholders), so counts
  and timestamps are exact. The model is only asked for likely causes.
- **Large files go through map-reduce.** They are split at natural boundaries (headings,
  top-level `def`/`class`); a fixed-size split with overlap is the fallback. Each chunk is
  summarized, two at a time, and the chunk summaries are merged.
- **Every read passes through PathGuard.** It enforces:
  - absolute paths only, resolved (symlinks included) before checking;
  - an allow-list of root folders;
  - a deny list for secrets (`.env*`, `*.pem`, `*.key`, `id_rsa*`, `.ssh`, `.aws`,
    `*credentials*`, …);
  - size and binary-file checks.
- **Git is hardened.** `explain_diff` only accepts refs that match a strict pattern. It
  passes arguments as a list (no shell), adds `--end-of-options`, and disables external
  diff tools, textconv and fsmonitor, so a malicious repo config can't run code.
- **Every tool call is logged.** Tokens in and out, latency and success go to
  `metrics.jsonl`. `server_status` reports the running totals.

## Tools

| Tool | What it does |
|---|---|
| `summarize_file(path, focus?, max_words?)` | Summary of a large text or code file, optionally focused on one topic |
| `digest_logs(path, level?, since?)` | Distinct issues with counts and first/last seen, plus likely causes |
| `explain_diff(repo_path, ref?, staged?)` | Summary, per-file changes, risks, and a Conventional Commits message |
| `search_notes(query, top_k?, folder?)` | Semantic search over Markdown/text notes (embeddings in SQLite, refreshed incrementally) |
| `index_notes(folder?, force?)` | Build or refresh the notes index |
| `server_status()` | Model load state, allowed folders, index stats and token savings so far |

## Results

Full tables and method: [bench/RESULTS.md](bench/RESULTS.md). There are 13 tasks with
known answers, and each answer is scored 0–2 by a rubric. The end-to-end test asked
Claude Code (Sonnet) each question in fresh headless sessions in three setups:
**A** without Context Saver, **B** with it installed, and **C** with it installed plus a
one-line CLAUDE.md hint.

**It helps when the input is large and the answer needs most of it.** On a 1.3 MB log,
setup C sent **51% fewer input tokens** to Claude and finished in less than half the
time. It was also the only setup to find a `KeyError` buried in a multi-line traceback.
The baseline grepped single lines, missed it, and miscounted the errors.

**It doesn't help with small files or pointed questions.** For those, Claude's own Grep
and Read are already cheap. Using an MCP tool also has a fixed cost of about 27k tokens.
Across the whole suite, input dropped only 10% and cost rose 12%. Quality held:
26/26 vs 25/26.

**Claude won't use it unless told to.** Claude Code defers MCP tools: only their names
are visible until it searches for them. Installed with no hint, Context Saver was used in
**0 of 13** sessions; with the CLAUDE.md line below, 5 of 13, on exactly the log and
notes tasks.

**Model choice.** The chat-model tasks were run on three local models:

| Model | Tokens/s | Rubric | Time for all tasks | Memory |
|---|---|---|---|---|
| **Qwen 3.5 9B · MLX 4-bit** (default) | 55.9 | 20/20 | 170 s | 6.0 GB |
| Qwen 3.5 9B · GGUF Q4_K_M | 45.5 | 20/20 | 248 s | 5.6 GB |
| LFM2.5 24B-A2B · MLX 4-bit | 123.7 | 14/20 | 195 s | 13.6 GB |

MLX runs the same weights 23% faster than GGUF on Apple silicon. LFM2.5 is fast because
only about 2B parameters are active per token. But it ignored focus instructions and
answered "Risks: None spotted" on a diff that concatenates user input into SQL.

**Known weakness: details can get lost in map-reduce.** Each chunk summary keeps what
seems important locally, and the merge step can drop a single critical line. Summarizing
Python's 115 KB `tarfile.py` (10 chunks, 49 s) described the extraction filters correctly
but missed that Python 3.12 uses *no* filter by default. Treat summaries as a map of the
file, and read the exact lines before acting on anything security-related.

## Setup

Requirements: macOS on Apple silicon (tested on an M5 Pro, 24 GB), [uv](https://docs.astral.sh/uv/),
[LM Studio](https://lmstudio.ai) with its `lms` CLI, and Claude Code.

```bash
git clone https://github.com/samsonshields/LocalAgent.git
cd LocalAgent
uv sync

# Models: chat + embeddings (or download both from the LM Studio app)
lms get lmstudio-community/Qwen3.5-9B-MLX-4bit
lms get nomic-ai/nomic-embed-text-v1.5-GGUF
lms server start --port 1235
lms load qwen3.5-9b-mlx --context-length 8192 -y
lms load text-embedding-nomic-embed-text-v1.5 -y

# Config: set allowed_roots to the folders Context Saver may read
cp config.example.toml config.toml

# Register with Claude Code
claude mcp add context-saver -- uv run --directory "$PWD" context-saver
```

Then add this line to your project's `CLAUDE.md` (or `~/.claude/CLAUDE.md`). Without it,
Claude rarely picks the tools:

```
For large files, log files, git diffs and searching notes, use the context-saver MCP tools (summarize_file, digest_logs, explain_diff, search_notes) instead of reading the raw content yourself.
```

In Claude Code, `/mcp` should show `context-saver` as connected. Ask it to run
`server_status` to check that the models are loaded. After changing the code, use `/mcp` →
Reconnect.

Other OpenAI-compatible servers should work through `base_url` in `config.toml`, but only
LM Studio has been tested. The `skip_thinking` setting is specific to Qwen 3.5.

## Development

```bash
uv run pytest            # 69 tests; models are faked, so no LM Studio needed
uv run ruff check .
uv run bench/run_all.py --skip-compare   # tool-level benchmark + RESULTS.md (needs the models)
uv run bench/run_all.py --ab             # also the Claude Code A/B test (uses API credits)
```

Code layout:
- `src/context_saver/`: `server.py` (tool registration), `pathguard.py`, `chunker.py`,
  `llm.py`, `metrics.py`, `config.py`, `tools/`, `prompts/`.
- `bench/`: task suite, model comparison and A/B scripts.
- `tests/`: unit tests.

The original design document is [SPEC.md](SPEC.md).
