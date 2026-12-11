## 4. Findings

**Where Context Saver helps: large inputs where the answer needs most of the input.**
On the two log tasks (a 1.3 MB, 20k-line log), arm C sent 51% fewer input tokens to Claude
than the baseline (182k → 79k and 156k → 88k), finished 2× faster on `logs-errors`, and
was the only arm to score full marks on `logs-window`. The baseline grepped single lines
and missed the `KeyError: 'customer_id'` inside a multi-line traceback, and it miscounted
the DB timeouts ("about 36"; the real count is 31). `digest_logs` groups entries with their
continuation lines in plain Python, so it got both right.

**Where it doesn't: small files and pointed questions.** Using the tool has a fixed cost of
about 27k input tokens for ToolSearch plus the tool definitions. Claude's own tools are
already cheap here:
- **SPEC.md (~5.6k tokens):** Claude just read the file.
- **numpy (292 KB), "which class is the main one?":** one Grep answers it.
- **Diffs:** about 100 tokens, so `git diff` was cheaper.
- **Seven tiny notes:** Grep beat `search_notes`.

Across the whole suite, C cut total input by only 10.4% and cost 12% more, so the spec's
≥ 60% end-to-end target was not met. The per-call tool-level average (4.8%) falls short
for the same reason: tiny diffs and notes produce replies longer than their inputs.

**Installing the server is not enough.** Claude Code defers MCP tools: only their names
are visible until Claude calls ToolSearch. With Context Saver installed and nothing else
changed (arm B), Claude used it in **0 of 13** sessions. One CLAUDE.md-style line saying
when to use it (arm C) raised that to 5 of 13, on exactly the logs and notes tasks.
Loading tools up front (`ENABLE_TOOL_SEARCH=false`) is not a fix: it loads every deferred
tool and more than doubles the empty-session context (25k → 57k tokens).

**Quality held.** Arm C scored 26/26 against the baseline's 25/26. At tool level, Qwen
scored 39/39 over three repeats. A single earlier run missed the "does not mention
Kubernetes" line on `spec-absent`, so answers are not fully deterministic at temperature 0.2.

**Latency:** p50 is 3.1 s, but p95 is 117.6 s. That p95 is the 292 KB numpy file: 25 map
chunks on a 9B model. Anything under about 25 KB finishes in under 20 s.

**Model choice: keep Qwen 3.5 9B on MLX.**
- **MLX vs GGUF:** on the same weights, MLX generated 23% faster (55.9 vs 45.5 tokens/s)
  and finished the chat tasks 32% sooner (170 s vs 248 s). Quality was the same: both
  scored 20/20.
- **LFM2.5 24B-A2B:** it generated more than twice as fast (124 tokens/s, since only about
  2B of its parameters are active per token). But it needs 2.3× the memory (13.6 GB) and
  scored 14/20:
  - It ignored the focus topic on SPEC.md.
  - It answered "Risks: None spotted" on a diff that concatenates user input into SQL.
  - In an earlier run its reasoning leaked into a reply ("We need to understand the
    task…"). The empty-think prefill that disables Qwen's thinking does not work for LFM.

**Limitations of this benchmark.**
- Each arm ran once per task.
- The regex rubric checks that facts are present, not that numbers are correct.
- Token counts on the tool side are estimates (characters / 4).
- The suite is weighted toward small inputs. A whole-file "summarize this 290 KB module"
  task, the case Context Saver is built for, is the obvious next one to add.
