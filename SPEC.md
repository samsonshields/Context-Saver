# Context Saver — Project Spec

> An MCP server that hands token-heavy reading jobs to a **local LLM**, so a frontier agent (Claude Code) gets short, high-signal summaries instead of raw files.

| | |
|---|---|
| **Status** | Draft v0.1 |
| **Owner** | _you_ |
| **Target hardware** | MacBook Pro, Apple M5 Pro, 24 GB unified memory |
| **Primary client** | Claude Code (any MCP-compatible client should work) |
| **Language** | Python 3.11+ |
| **Default model** | Qwen 3.5-9B, MLX 4-bit, served by LM Studio |

---

## 1. Problem

Agents like Claude Code are great at reasoning, but they spend a lot of their context window (and your usage limits) **reading**: long log files, big diffs, large source files, folders of notes. Most of that raw text is noise. A small local model can do the first pass of skimming and condensing for free, on-device and privately, and pass along only what matters.

## 2. Goals and non-goals

### Goals
1. Expose a small set of **MCP tools** that do summarizing, digesting and searching with a local model (default: **Qwen 3.5-9B MLX 4-bit** via **LM Studio**).
2. **Don't lock in a backend.** Talk to the model through the OpenAI-compatible API, so LM Studio, `mlx_lm.server` or Ollama can be swapped by changing config only.
3. Work in **Claude Code** with one `claude mcp add` command.
4. **Measure the effect**: tokens saved, latency, and answer quality compared with a baseline where Claude reads the raw content.
5. Be **safe by default**: only read from allowed folders, enforce size limits, never write or delete files.
6. Be **polished enough to show employers**: tests, a clean README, a demo video and reproducible benchmark numbers.

### Non-goals (for v1)
- Replacing Claude's reasoning. The local model condenses; Claude decides.
- Fine-tuning models (possible v2 idea, see §13).
- A GUI. This is a developer tool.
- Supporting non-Mac platforms (it'll probably work on Linux, but it isn't tested there).

## 3. Success metrics

| Metric | Target | How it's measured |
|---|---|---|
| Token reduction | **≥ 60%** fewer tokens reach Claude on benchmark tasks | Input chars/tokens vs. returned summary tokens (see §9) |
| Task quality | **≥ 90%** of baseline task success | Same tasks with and without the server, scored with a rubric |
| Latency | **p50 < 5 s**, p95 < 15 s per tool call on files up to 200 KB | Timing logged per call |
| Reliability | 0 crashes across the benchmark suite; graceful errors | Test suite + benchmark run |

These targets are starting guesses. Whatever you actually measure goes in the README, good or bad. Honest numbers are what impress people.

## 4. Architecture

```
┌──────────────────┐   MCP (stdio, JSON-RPC)   ┌────────────────────────┐
│   Claude Code    │ ────────────────────────▶ │  Context Saver server  │
│ (frontier model) │ ◀──────────────────────── │  (Python, FastMCP)     │
└──────────────────┘   short summaries         │                        │
                                               │  ┌──────────────────┐  │
                                               │  │ Path guard       │  │
                                               │  │ Chunker          │  │
                                               │  │ Prompt templates │  │
                                               │  │ Metrics logger   │──┼──▶ metrics.jsonl
                                               │  └────────┬─────────┘  │
                                               └───────────┼────────────┘
                                                           │ OpenAI-compatible HTTP
                                                           │ (localhost:1234/v1)
                                                  ┌────────▼─────────┐
                                                  │    LM Studio     │
                                                  │  Qwen 3.5-9B     │
                                                  │  (MLX 4-bit) +   │
                                                  │  embedding model │
                                                  └──────────────────┘
                                         (swappable: mlx_lm.server / Ollama)
```

**Flow for a typical call:**
1. Claude decides a file is big and calls `summarize_file(path, focus="auth errors")`.
2. The server checks the path is inside an allowed folder and under the size limit.
3. The server splits large input into chunks, summarizes each one with the local model, then merges the chunk summaries (map-reduce).
4. The server returns a compact summary plus metadata (original size, summary size, time taken).
5. The server appends a line of metrics to `metrics.jsonl`.

## 5. Model choices (for 24 GB M5 Pro)

Unified memory is shared between macOS, your apps and the model. Plan on roughly **12–14 GB available for models** while you have VS Code, a browser and Claude open.

| Role | Choice | Format | Approx. memory |
|---|---|---|---|
| **Default chat model** | **Qwen 3.5-9B** | MLX, 4-bit | ~5–6 GB |
| **"Quality" chat model** (optional) | A 12–14B model | MLX, 4-bit | ~8–10 GB |
| **Embedding model** | e.g. `nomic-embed-text` | whatever LM Studio offers | < 1 GB |
| **Comparison model** (benchmarks only) | Qwen 3.5-9B | GGUF Q4_K_M (Ollama or LM Studio) | ~5–6 GB |

**Why MLX:** MLX is Apple's machine-learning framework built for Apple Silicon. It usually generates text faster than GGUF/llama.cpp on the same Mac. That's a claim to **check in your benchmarks** (§9.4), not assume.

**Exact model names:** use the identifier LM Studio shows for the model you downloaded (search "Qwen3.5 9B MLX 4bit" in its model browser; community builds such as `mlx-community/...` are common). Put that string in `config.toml`.

**Thinking mode:** Qwen models can output reasoning text before the answer. For summarizing that's wasted time and tokens. Turn it off using the method in the model card (a chat-template flag or a system-prompt switch). If any reasoning still appears, strip it in `llm.py` (e.g. remove `<think>…</think>` blocks) before returning text.

**Context length:** set the context length to 8192 when you load the model in LM Studio. Larger contexts use much more memory. The chunker (§7.2) means you don't need a huge window.

### 5.1 Serving backends

| Backend | Chat (MLX) | Embeddings | `base_url` | When to use |
|---|---|---|---|---|
| **LM Studio** (default) | ✅ | ✅ | `http://localhost:1234/v1` | Everyday use; one app does everything |
| **`mlx_lm.server`** | ✅ | ❌ | `http://localhost:8080/v1` | Pure command-line setup; pair it with another embeddings backend |
| **Ollama** | ❌ (GGUF only) | ✅ | `http://localhost:11434/v1` | GGUF comparison runs, or embeddings only |

Chat and embeddings each have their own `base_url` in config, so you can mix backends (e.g. chat from `mlx_lm.server`, embeddings from Ollama).

## 6. MCP tools (v1)

General rules for every tool:
- **Read-only.** No tool writes, moves or deletes files.
- **Descriptions are written for the agent.** Say when to use the tool and when not to, because tool descriptions are how Claude picks tools.
- **Return structured text.** Start with a one-line summary, then sections, then a metadata footer.
- **Fail gracefully.** Return a clear error message (for example "path outside allowed roots") instead of raising an exception.

### 6.1 `summarize_file`
| | |
|---|---|
| **Purpose** | Condense one large text or code file |
| **Inputs** | `path: str` (required), `focus: str \| None` (optional: what to pay attention to), `max_words: int = 200` |
| **Output** | Summary text + footer: `[source: 48,210 chars → summary: 1,102 chars · 3.4s · model qwen3.5-9b-mlx-4bit]` |
| **When Claude should use it** | Files over ~300 lines, or when only a gist or specific aspect is needed |
| **When not to** | When Claude needs to edit the file or needs exact line contents |

### 6.2 `digest_logs`
| | |
|---|---|
| **Purpose** | Turn a noisy log file into a list of distinct issues |
| **Inputs** | `path: str`, `level: "error" \| "warn" \| "all" = "error"`, `since: str \| None` (timestamp filter, optional) |
| **Pre-processing (no LLM)** | Filter by level, collapse repeated lines (`×347`), strip ANSI colors. This alone saves a lot of tokens. |
| **Output** | Numbered list: issue · count · first/last seen · one example line · likely cause (from the model) |

### 6.3 `explain_diff`
| | |
|---|---|
| **Purpose** | Summarize a git diff and draft a commit message |
| **Inputs** | `repo_path: str`, `ref: str = "HEAD"` or `staged: bool = True` |
| **Implementation** | Run `git diff` via `subprocess` with fixed arguments (never build a shell string from inputs) |
| **Output** | Per-file bullet summary, risk notes, and a suggested commit message in Conventional Commits style |

### 6.4 `search_notes`
| | |
|---|---|
| **Purpose** | Local semantic search over a folder of docs or notes (Markdown, txt, PDF text) |
| **Inputs** | `query: str`, `top_k: int = 5`, `folder: str \| None` (defaults to the configured notes root) |
| **Index** | Embeddings stored locally (SQLite + numpy, or `chromadb`). Rebuild when file modification times change. |
| **Output** | Top matches: file path, heading, ~3-line snippet, similarity score |

### 6.5 `index_notes` (helper)
| | |
|---|---|
| **Purpose** | Build or refresh the embedding index for `search_notes` |
| **Inputs** | `folder: str \| None`, `force: bool = False` |
| **Output** | Count of files and chunks indexed, plus time taken |

### 6.6 `server_status` (helper)
Returns: backend name and whether it's reachable, configured chat/embedding models and whether they're loaded (via `GET /v1/models`), allowed folders, index stats, and running token-savings totals. Very useful for debugging and for demos.

## 7. Internals

### 7.1 Path guard
- `allowed_roots` comes from config. Resolve every path with `Path.resolve()` and reject it unless it falls inside an allowed root. This blocks `../` tricks and symlinks that escape.
- Reject files over `max_file_bytes` (default 2 MB) and binary files (check for null bytes in the first 8 KB).
- Skip `.git/`, `node_modules/`, `.venv/` and anything matched by a configurable ignore list.
- **Never read** `.env`, `*.pem`, `id_*`, or credential-looking files, even inside allowed roots. Keep a denylist.

### 7.2 Chunker (map-reduce)
- Split on natural boundaries: Markdown headings, blank lines, or function/class definitions for code. Fall back to a fixed size of about 6,000 characters with ~300 characters of overlap.
- **Map:** summarize each chunk, applying `focus` if given.
- **Reduce:** merge the chunk summaries into the final answer. If the merged text is still too long, reduce again.
- Run map calls with limited concurrency (2 at a time) so the machine stays responsive.

### 7.3 Prompt templates
- Store them in `prompts/*.md`, not as strings scattered through the code, so they're easy to iterate on and show off.
- Each template is explicit about format ("Return at most N bullets. No preamble.") and **forbids making things up**: "If the text doesn't mention X, say so."
- Use a low temperature (0.1–0.3) for repeatable summaries.

### 7.4 LLM client (backend-agnostic)
- Use the official `openai` Python package pointed at the local server: `OpenAI(base_url=cfg.chat.base_url, api_key="local")`. Local servers ignore the key, but the package requires one.
- Two calls cover everything: `client.chat.completions.create(...)` and `client.embeddings.create(...)`.
- Wrap them in a small `LLM` class (`chat()`, `embed()`, `health()`) so tools never touch the HTTP client directly. Tests mock this class.
- `health()` calls `GET /v1/models` to check the server is up and the configured model is available.
- Set timeouts and retry once if the connection fails. If the server is down, return a clear message such as "LM Studio server not reachable at localhost:1234; start it from the Developer tab or run `lms server start`".
- Strip any leftover reasoning blocks from replies (see §5, Thinking mode).
- Keep the model loaded between calls. In LM Studio, turn off auto-unload or give it a long idle time-to-live, so you don't pay load time on every request.

### 7.5 Logging (important!)
- With stdio transport, **stdout carries the MCP protocol**. Any stray `print()` will corrupt it. Send all logging to **stderr** or to a file.
- Metrics go to `metrics.jsonl`, one JSON object per tool call:
  ```json
  {"ts":"2026-12-01T14:03:22Z","tool":"digest_logs","model":"qwen3.5-9b-mlx-4bit","backend":"lmstudio",
   "input_chars":184220,"output_chars":2140,"input_tokens_est":46055,
   "output_tokens_est":535,"latency_ms":6120,"chunks":31,"ok":true}
  ```

## 8. Configuration

`config.toml` (checked into the repo as `config.example.toml`; the real file is gitignored):

```toml
[chat]
backend = "lmstudio"                       # label for metrics: lmstudio | mlx_lm | ollama
base_url = "http://localhost:1234/v1"
model = "qwen3.5-9b-mlx-4bit"              # use the exact id from GET /v1/models
quality_model = ""                         # optional 12–14B MLX model; used when quality=true
temperature = 0.2
max_tokens = 800
timeout_s = 120
strip_thinking = true

[embeddings]
base_url = "http://localhost:1234/v1"      # can point at a different backend than chat
model = "text-embedding-nomic-embed-text-v1.5"   # exact id from your server

[safety]
allowed_roots = ["~/code", "~/notes"]
max_file_bytes = 2_000_000
ignore = [".git", "node_modules", ".venv", "__pycache__", "dist", "build"]
deny_patterns = [".env*", "*.pem", "*.key", "id_*", "*credentials*"]

[notes]
root = "~/notes"
index_path = "~/.context-saver/index.sqlite"

[metrics]
path = "~/.context-saver/metrics.jsonl"
```

## 9. Measurement and benchmarks

This is the part that makes the project worth putting on a resume.

### 9.1 Benchmark tasks (`bench/tasks/`)
Create 10–15 realistic tasks, each with an input and a known correct answer. Examples:
- A 50k-line log with 3 planted distinct errors → "What are the distinct errors and when did they start?"
- A 1,500-line source file → "Where is input validation done and what's missing?"
- A 600-line diff → "Summarize the change and flag risky edits."
- A notes folder → "What did I decide about X?" (the answer is in one specific file)

Use open-source logs and repos, or synthetic data you generate. Don't use anything private.

### 9.2 Token estimates
- Rough estimate: `tokens ≈ chars / 4`.
- Better: use Anthropic's token-counting API endpoint on a sample to calibrate the estimate (optional, needs an API key).
- **Token reduction** = `1 − (output_tokens / input_tokens)` per call, averaged over tasks.

### 9.3 Quality evaluation
For each task, run it twice in Claude Code:
- **A (baseline):** Context Saver disabled; Claude reads the raw files.
- **B (treatment):** Context Saver enabled.

Score each answer 0–2 against the known answer (0 = wrong, 1 = partial, 2 = correct). Score by hand at first, then optionally automate the scoring with an LLM judge and spot-check it against your hand scores.

### 9.4 Model and backend comparison (`bench/compare_models.py`)
Run the tool-level tasks (no Claude involved) across several configurations and record quality score, latency, tokens/sec and peak memory:

| Config | Purpose |
|---|---|
| Qwen 3.5-9B **MLX 4-bit** (LM Studio) | Your default |
| Qwen 3.5-9B **GGUF Q4_K_M** (Ollama or LM Studio) | **MLX vs GGUF**: same model, same compression level, different engine |
| Qwen 3.5-9B MLX 4-bit (`mlx_lm.server`) | Does the server add overhead? (optional) |
| A 12–14B MLX 4-bit model | Is the extra quality worth the memory and speed cost? |
| A smaller model (~4B) | How small can you go before quality drops? (optional) |

Because the client only uses the OpenAI-compatible API, each run just changes `base_url` and `model`. Present the results as a chart in the README. This is how you justify your default, and "MLX was X% faster than GGUF at equal quality" makes a good extra finding.

### 9.5 Deliverable
A `bench/RESULTS.md` file with a table and 1–2 charts, regenerated by a single command: `uv run bench/run_all.py`.

## 10. Project structure

```
context-saver/
├── README.md
├── SPEC.md                      ← this file
├── pyproject.toml
├── config.example.toml
├── .gitignore
├── src/context_saver/
│   ├── __init__.py
│   ├── server.py                # FastMCP app + tool registrations
│   ├── config.py                # load/validate config.toml
│   ├── llm.py                   # OpenAI-compatible client wrapper (chat, embed, health, retries)
│   ├── pathguard.py             # allowed roots, denylist, size/binary checks
│   ├── chunker.py               # splitting + map-reduce
│   ├── metrics.py               # jsonl logging, token estimates
│   ├── tools/
│   │   ├── summarize.py
│   │   ├── logs.py
│   │   ├── diff.py
│   │   └── notes.py             # index + search
│   └── prompts/
│       ├── summarize_chunk.md
│       ├── summarize_reduce.md
│       ├── logs_digest.md
│       └── diff_explain.md
├── tests/
│   ├── test_pathguard.py
│   ├── test_chunker.py
│   ├── test_logs_preprocess.py
│   └── test_tools_mocked.py     # LLM mocked; fast, runs in CI
├── bench/
│   ├── tasks/
│   ├── run_all.py
│   ├── compare_models.py
│   └── RESULTS.md
└── .github/workflows/ci.yml     # ruff + pytest on push
```

## 11. Setup reference

```bash
# 1. Install tools (once)
brew install uv
brew install --cask lm-studio
#   In LM Studio: download "Qwen3.5 9B" (MLX, 4-bit) and an embedding model
#   (e.g. nomic-embed-text), load both, set context length to 8192,
#   then start the server (Developer tab, or: lms server start)

# 2. Check the server and get exact model ids
curl http://localhost:1234/v1/models

# 3. Create the project
uv init context-saver --package
cd context-saver
uv add "mcp[cli]" openai numpy
uv add --dev pytest ruff

# Optional: command-line MLX server instead of LM Studio (chat only)
#   uv tool install mlx-lm
#   mlx_lm.server --model <hf-repo-of-qwen3.5-9b-mlx-4bit> --port 8080

# Optional: Ollama for GGUF comparison runs / embeddings
#   brew install ollama && ollama pull nomic-embed-text

# 4. Register with Claude Code (run from the project folder)
claude mcp add context-saver -- uv run --directory "$(pwd)" context-saver

# 5. Inspect/debug the server interactively
uv run mcp dev src/context_saver/server.py
```

Minimal server skeleton (milestone 1):

```python
# src/context_saver/server.py
from mcp.server.mcpserver import MCPServer

mcp = MCPServer("context-saver")

@mcp.tool()
def ping(message: str) -> str:
    """Health check. Echoes the message back. Use only to test the connection."""
    return f"pong: {message}"

def main() -> None:
    mcp.run()  # stdio transport by default

if __name__ == "__main__":
    main()
```

Add an entry point to `pyproject.toml` so `uv run context-saver` works:

```toml
[project.scripts]
context-saver = "context_saver.server:main"
```

## 12. Milestones

Each milestone ends with something working and a git commit or tag.

| # | Milestone | Done when… | Est. effort |
|---|---|---|---|
| **M1** | Hello MCP | `ping` tool shows up in Claude Code and Claude can call it | 1 evening |
| **M2** | Local model connected | `summarize_file` works on a small file via LM Studio + Qwen 3.5-9B MLX; clear error when the server is down; no reasoning text leaks into output | 1–2 evenings |
| **M3** | Safety + chunking | Path guard and map-reduce chunker done with unit tests; summarizes 200 KB+ files | 2–3 evenings |
| **M4** | Full toolset | `digest_logs`, `explain_diff`, `search_notes`, `index_notes`, `server_status` all working | 1 week |
| **M5** | Metrics | Every call logged to `metrics.jsonl`; `server_status` shows totals | 1 evening |
| **M6** | Benchmarks | Task suite built; A/B results and model comparison in `bench/RESULTS.md` | 1 week |
| **M7** | Polish | README with diagram, GIF/video, results; CI green; version v1.0 tagged | 2–3 evenings |

**Total:** roughly 4–5 weeks part-time.

## 13. Stretch ideas (v2)
- **Smart routing:** the server decides whether the local model is good enough or tells Claude to read the raw file (for example, when chunk summaries disagree).
- **Quality toggle:** automatically use the 14B model for hard tasks.
- **Caching:** hash file contents and reuse summaries for files that haven't changed.
- **Fine-tune** a small model with MLX LoRA on your log-digest task, then benchmark it against the base model.
- **Streamable HTTP transport** so other machines or clients can use the server.
- **Publish to PyPI** so anyone can run `uvx context-saver`.

## 14. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Local model makes up details | Low temperature, "say if not mentioned" prompts, include source line numbers, measure in benchmarks |
| Summaries drop the one detail Claude needed | `focus` parameter; tool descriptions tell Claude to read the raw file for exact edits; track in quality eval |
| Slow on big inputs | Pre-filtering (logs), limited concurrency, keep the model loaded, thinking mode off, caching (v2) |
| Model outputs reasoning text before answers | Turn thinking off per the model card; `strip_thinking` removes leftovers; covered by a test |
| LM Studio changes, or MLX lacks a feature | Backend-agnostic client: switch `base_url` to `mlx_lm.server` or Ollama |
| Reading sensitive files | Allowed roots + denylist + read-only design; covered by tests |
| stdout corruption breaks MCP | All logs to stderr; test that `print` isn't used (ruff rule `T201`) |
| Memory pressure on 24 GB | Default to the 9B MLX 4-bit model; load the 12–14B only on request |

## 15. Resume and interview material

**Resume bullet template** (fill in your real numbers):
> Built **Context Saver**, an open-source MCP server (Python) that offloads file, log and diff analysis to an on-device LLM (Qwen 3.5-9B, MLX 4-bit on Apple Silicon), **cutting frontier-model context usage by X%** while keeping **Y%** task accuracy across a 15-task benchmark; designed a backend-agnostic inference layer and found MLX **Z% faster** than GGUF at equal quality.

**Talking points to prepare:**
- Why MCP instead of a custom plugin, and how it compares with no-code agent "actions" (your Elementum experience).
- How you designed tool descriptions so the agent picks the right tool.
- The tradeoffs between token savings and losing information, and how you measured them.
- Security thinking: sandboxing, denylist, read-only design, no shell injection.
- Why you chose your default model (point to the benchmark chart).
- Why MLX on Apple Silicon, and why you built the inference layer on the OpenAI-compatible API instead of tying it to one server.
