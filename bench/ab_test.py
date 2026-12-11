"""End-to-end A/B test: the same question to Claude Code with and without Context Saver.

  A (baseline):  built-in read-only tools (Read, Grep, Glob, read-only shell commands).
  B (installed): the same tools plus the Context Saver MCP server; nothing else changed.
  C (+ hint):    like B, plus one CLAUDE.md-style line saying when to use Context Saver.

Claude Code defers MCP tools (only their names are visible until it calls ToolSearch),
so B measures "just installed" and C measures "installed and mentioned in CLAUDE.md".

Each run is a fresh `claude -p` session in samples/bench with no user settings or memory.
We record the answer's rubric score, how big the context got, cost, turns and tools used.

Usage:  uv run python bench/ab_test.py [--tasks logs-errors,diff-sql] [--model sonnet]
Writes: bench/results/ab.json (and ab_metrics.jsonl from the Context Saver side)
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tasks import DATA, RESULTS, ROOT, TASKS, prepare_inputs, score

READ_ONLY_SHELL = ["git diff", "git log", "git show", "git -C", "grep", "rg", "wc", "awk", "sort",
                   "uniq", "head", "tail", "cut", "sed -n", "cat", "ls", "find", "python3"]
BASE_TOOLS = ["Read", "Grep", "Glob"] + [f"Bash({c}:*)" for c in READ_ONLY_SHELL]
HINT = ("For large files, log files, git diffs and searching notes, use the context-saver MCP "
        "tools (summarize_file, digest_logs, explain_diff, search_notes) instead of reading "
        "the raw content yourself.")
ARMS = ("A", "B", "C")
BLOCKED = ["Write", "Edit", "NotebookEdit", "WebFetch", "WebSearch", "Agent", "Task"]
TIMEOUT_S = 900


def bench_toml() -> Path:
    """The Context Saver config used in arm B: it may only read samples/bench."""
    path = RESULTS / "bench_config.toml"
    path.write_text(f'''[chat]
backend = "lmstudio"
base_url = "http://localhost:1235/v1"
model = "qwen3.5-9b-mlx"

[safety]
allowed_roots = ["{DATA}"]

[notes]
root = "{DATA / 'notes'}"
index_path = "{DATA / 'index.sqlite'}"

[metrics]
path = "{RESULTS / 'ab_metrics.jsonl'}"
''')
    return path


def mcp_config(with_cs: bool) -> str:
    if not with_cs:
        return json.dumps({"mcpServers": {}})
    return json.dumps({"mcpServers": {"context-saver": {
        "command": "uv", "args": ["run", "--directory", str(ROOT), "context-saver"],
        "env": {"CONTEXT_SAVER_CONFIG": str(bench_toml())},
    }}})


def parse_stream(lines: list[str]) -> dict:
    """Pull the answer, token usage and tool calls out of claude's stream-json output."""
    usage_by_msg, tools, result = {}, [], {}
    for line in lines:
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") == "assistant":
            msg = event["message"]
            usage_by_msg[msg["id"]] = msg.get("usage", {})  # one message can arrive in parts
            tools += [c["name"] for c in msg.get("content", []) if c.get("type") == "tool_use"]
        elif event.get("type") == "result":
            result = event

    def prompt_size(u: dict) -> int:
        return (u.get("input_tokens", 0) + u.get("cache_read_input_tokens", 0)
                + u.get("cache_creation_input_tokens", 0))

    turns = list(usage_by_msg.values())
    last = turns[-1] if turns else {}
    return {
        "answer": result.get("result", ""),
        "error": result.get("subtype") != "success" or result.get("is_error", False),
        # How full the context window was on the final turn (what the session "costs" in context).
        "final_context_tokens": prompt_size(last) + last.get("output_tokens", 0),
        # Everything sent to the model across all turns (what drives cost and rate limits).
        "total_input_tokens": sum(prompt_size(u) for u in turns),
        "output_tokens": sum(u.get("output_tokens", 0) for u in turns),
        "model_calls": len(turns),
        "cost_usd": result.get("total_cost_usd"),
        "num_turns": result.get("num_turns"),
        "duration_s": round(result.get("duration_ms", 0) / 1000, 1),
        "tools": tools,
    }


def run_claude(prompt: str, arm: str, model: str) -> dict:
    with_cs = arm != "A"
    allowed = BASE_TOOLS + (["mcp__context-saver__*"] if with_cs else [])
    cmd = ["claude", "-p", prompt, "--output-format", "stream-json", "--verbose",
           "--no-session-persistence", "--model", model, "--setting-sources", "project",
           "--strict-mcp-config", "--mcp-config", mcp_config(with_cs),
           "--allowedTools", ",".join(allowed), "--disallowedTools", ",".join(BLOCKED)]
    if arm == "C":
        cmd += ["--append-system-prompt", HINT]
    start = time.perf_counter()
    try:
        proc = subprocess.run(cmd, check=False, cwd=DATA, capture_output=True, text=True, timeout=TIMEOUT_S)
        row = parse_stream(proc.stdout.splitlines())
        if not row["answer"] and proc.returncode:
            row["stderr"] = proc.stderr[-500:]
    except subprocess.TimeoutExpired:
        row = parse_stream([]) | {"error": True, "stderr": f"timeout after {TIMEOUT_S}s"}
    row["wall_s"] = round(time.perf_counter() - start, 1)
    return row


def baseline(model: str) -> dict:
    """Context used by an empty session (system prompt + tool definitions), per arm."""
    return {arm: run_claude("Reply with the word ok.", arm, model)["final_context_tokens"]
            for arm in ARMS}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", default=",".join(t.id for t in TASKS))
    parser.add_argument("--model", default="sonnet")
    args = parser.parse_args()

    prepare_inputs()
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "ab_metrics.jsonl").unlink(missing_ok=True)
    wanted = args.tasks.split(",")
    out = RESULTS / "ab.json"
    data = {"model": args.model, "baseline": baseline(args.model), "runs": []}
    print(f"empty-session context: {data['baseline']}", flush=True)

    for task in (t for t in TASKS if t.id in wanted):
        for arm in ARMS:
            row = run_claude(task.resolved_question(), arm, args.model)
            row |= {"task": task.id, "kind": task.kind, "arm": arm,
                    "score": score(row["answer"], task),
                    "used_cs": any(t.startswith("mcp__context-saver__") for t in row["tools"])}
            data["runs"].append(row)
            out.write_text(json.dumps(data, indent=2))  # save as we go
            print(f"{task.id:<18} {arm}  score {row['score']}  context {row['final_context_tokens']:>7,}"
                  f"  total in {row['total_input_tokens']:>8,}  ${row['cost_usd'] or 0:.3f}"
                  f"  {row['duration_s']}s  tools {row['tools']}", flush=True)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
