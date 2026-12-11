"""Run the benchmarks and write bench/RESULTS.md.

  uv run bench/run_all.py                  tool-level suite + model comparison, reuse ab.json
  uv run bench/run_all.py --skip-compare   reuse compare.json instead of reloading models
  uv run bench/run_all.py --ab             also rerun the Claude A/B test (costs API usage)
  uv run bench/run_all.py --report-only    only rebuild RESULTS.md from saved JSON

The tool-level suite uses the models already loaded (Qwen 3.5 9B MLX + nomic embeddings).
"""

import argparse
import json
import platform
import subprocess
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tasks import BENCH, RESULTS, TASKS, bench_config, prepare_inputs, run_tool_task

from context_saver.metrics import percentile, read_records, summarize

TARGETS = {"reduction": 60.0, "quality": 90.0, "p50_s": 5.0, "p95_s": 15.0}


# ---------------------------------------------------------------- running

def run_tools(repeat: int) -> dict:
    metrics_path = RESULTS / "tool_metrics.jsonl"
    metrics_path.unlink(missing_ok=True)
    config = bench_config(metrics_path=str(metrics_path))
    rows = []
    for i in range(repeat):
        for task in TASKS:
            row = run_tool_task(task, config) | {"run": i + 1}
            print(f"run {i + 1}  {row['task']:<18} score {row['score']}  {row['seconds']}s", flush=True)
            rows.append(row)
    data = {"repeat": repeat, "model": config.chat.model, "rows": rows,
            "summary": summarize(read_records(str(metrics_path)))}
    (RESULTS / "tools.json").write_text(json.dumps(data, indent=2))
    return data


def load(name: str):
    path = RESULTS / name
    return json.loads(path.read_text()) if path.exists() else None


# ---------------------------------------------------------------- report helpers

def pct(n: float, d: float) -> str:
    return f"{100 * n / d:.0f}%" if d else "–"


def table(header: list[str], rows: list[list]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out + [""]


def bar_chart(title: str, labels: list[str], values: list[float], y_label: str) -> list[str]:
    top = max(values + [1]) * 1.1
    return ["```mermaid", "xychart-beta", f'  title "{title}"',
            "  x-axis [" + ", ".join(f'"{x}"' for x in labels) + "]",
            f'  y-axis "{y_label}" 0 --> {top:.0f}',
            "  bar [" + ", ".join(f"{v:.1f}" for v in values) + "]", "```", ""]


def check(ok: bool) -> str:
    return "✅" if ok else "❌"


# ---------------------------------------------------------------- report sections

def tools_section(data: dict) -> tuple[list[str], dict]:
    rows, s = data["rows"], data["summary"]
    lines = ["## 1. Tool-level results",
             "",
             (f"Each task called its tool directly, {data['repeat']}× (model `{data['model']}`). "
             "Input = estimated tokens Claude would have read without the tool "
             "(whole file, diff, or the note files the hits came from); output = tokens of the reply. "
             "Tokens ≈ characters / 4."), ""]
    body = []
    for task in TASKS:
        mine = [r for r in rows if r["task"] == task.id]
        scores = [r["score"] for r in mine]
        tin, tout = mine[0]["input_tokens_est"], mine[0]["output_tokens_est"]
        secs = sorted(r["seconds"] for r in mine)
        body.append([task.id, task.tool, " ".join(map(str, scores)), f"{tin:,}", f"{tout:,}",
                     f"{100 * (1 - tout / tin):.0f}%" if tin else "–", f"{secs[len(secs) // 2]:.1f}"])
    lines += table(["task", "tool", "scores (0–2)", "input tok", "output tok", "reduction", "median s"], body)

    quality = 100 * sum(r["score"] for r in rows) / (2 * len(rows))
    seconds = [r["seconds"] for r in rows]
    p50, p95 = percentile(seconds, 50), percentile(seconds, 95)
    stats = {"reduction": 100 * s["reduction"], "avg_reduction": 100 * s["avg_reduction"], "quality": quality,
             "p50_s": p50, "p95_s": p95, "crashes": s["failed"]}
    lines += [f"- **Overall token reduction** (all input vs all output): {stats['reduction']:.1f}%",
              f"- **Average per-call reduction** (spec §9.2): {stats['avg_reduction']:.1f}%",
              f"- **Rubric score**: {quality:.0f}% of maximum",
              f"- **Latency**: p50 {p50:.1f}s · p95 {p95:.1f}s · failed calls {s['failed']}", ""]

    by_task = {}
    for r in rows:
        if r["input_tokens_est"]:
            by_task[r["task"]] = 100 * (1 - r["output_tokens_est"] / r["input_tokens_est"])
    shown = {k: max(v, 0) for k, v in by_task.items()}
    lines += bar_chart("Token reduction per task (%, negatives shown as 0)",
                       list(shown), list(shown.values()), "%")
    return lines, stats


def compare_section(models: list[dict]) -> list[str]:
    lines = ["## 2. Model comparison", "",
             ("Same chat-model tasks (logs, summarize, diff), one model loaded at a time, "
             f"context {models[0]['context_length']} tokens, after a warm-up call. "
             "tokens/s = one plain ~300-word generation. Size = model weights in memory as "
             "reported by `lms ps` (not peak process memory)."), ""]
    body = [[m["label"], m["engine"], f"{m['size_gb']} GB", m["tokens_per_s"],
             f"{m['quality']}/{m['quality_max']} ({pct(m['quality'], m['quality_max'])})",
             m["median_s"], m["mean_s"], m["total_s"], m["crashes"], m.get("leaks", 0)] for m in models]
    lines += table(["model", "engine", "size", "tokens/s", "rubric", "median s", "mean s",
                    "total s", "crashes", "leaked reasoning"], body)
    ids = [t["task"] for t in models[0]["tasks"]]
    per = [[tid] + [next((f"{t['score']} · {t['seconds']}s" for t in m["tasks"] if t["task"] == tid), "–")
                    for m in models] for tid in ids]
    lines += table(["task"] + [m["label"] for m in models], per)
    short = [m["label"].split(" · ")[0].replace("Qwen 3.5 9B", "Qwen") + " " + m["engine"].split("-")[0]
             for m in models]
    lines += bar_chart("Generation speed (tokens/s)", short, [m["tokens_per_s"] for m in models], "tokens/s")
    lines += bar_chart("Time for all chat tasks (s)", short, [m["total_s"] for m in models], "seconds")
    return lines


ARM_NAMES = {"A": "A · baseline", "B": "B · installed", "C": "C · installed + hint"}


def ab_section(ab: dict) -> tuple[list[str], dict]:
    runs, base = ab["runs"], ab["baseline"]
    arms = [a for a in ARM_NAMES if a in base]
    lines = ["## 3. End-to-end test with Claude Code", "",
             (f"Each task's question was asked in a fresh `claude -p` session (model `{ab['model']}`, "
              "no user settings or memory, read-only tools: Read, Grep, Glob, grep/awk/wc/sort/python3, "
              "git diff/log/show). "
              "**A** = no Context Saver. **B** = Context Saver installed, nothing else. "
              "**C** = installed plus one CLAUDE.md-style line saying when to use it. "
              "Claude Code defers MCP tools (only names are visible until it calls ToolSearch), "
              "which is why B and C differ."), "",
             ("*Task context* = tokens in the context window at the end of the session minus an empty "
              "session (" + " / ".join(f"{a}: {base[a]:,}" for a in arms) + " tokens of system prompt "
              "and tools). *Total input* = tokens sent to Claude across every turn, which drives cost."), ""]

    def pair(task_id: str) -> dict:
        return {r["arm"]: r for r in runs if r["task"] == task_id}

    def task_ctx(r: dict) -> int:
        return max(r["final_context_tokens"] - base[r["arm"]], 0)

    done = [t for t in TASKS if all(a in pair(t.id) for a in arms)]
    if not done:
        return [], None
    body = []
    for task in done:
        p = pair(task.id)
        used = [", ".join(sorted({t.removeprefix("mcp__context-saver__") for t in p[a]["tools"]
                                  if t.startswith("mcp__context-saver__")})) or "–" for a in arms if a != "A"]
        body.append([task.id, " / ".join(str(p[a]["score"]) for a in arms),
                     " / ".join(f"{task_ctx(p[a]) / 1000:.1f}k" for a in arms),
                     " / ".join(f"{p[a]['total_input_tokens'] / 1000:.0f}k" for a in arms),
                     " / ".join(f"${p[a]['cost_usd'] or 0:.2f}" for a in arms), *used])
    arm_hdr = "/".join(arms)
    lines += table(["task", f"score {arm_hdr}", f"task context {arm_hdr}", f"total input {arm_hdr}",
                    f"cost {arm_hdr}"] + [f"CS tools used in {a}" for a in arms if a != "A"], body)

    totals = {}
    for a in arms:
        rs = [pair(t.id)[a] for t in done]
        totals[a] = {"score": sum(r["score"] for r in rs), "ctx": sum(task_ctx(r) for r in rs),
                     "input": sum(r["total_input_tokens"] for r in rs),
                     "cost": sum(r["cost_usd"] or 0 for r in rs),
                     "time": sum(r["duration_s"] for r in rs), "used": sum(r["used_cs"] for r in rs)}
    a0 = totals["A"]
    summary = [[ARM_NAMES[a], f"{t['score']}/{2 * len(done)}", f"{t['ctx']:,}",
                "–" if a == "A" else f"{100 * (1 - t['ctx'] / a0['ctx']):.0f}%",
                f"{t['input']:,}", f"${t['cost']:.2f}",
                "–" if a == "A" else f"{100 * (t['cost'] / a0['cost'] - 1):+.0f}%",
                f"{t['time']:.0f}", "–" if a == "A" else f"{t['used']}/{len(done)}"]
               for a, t in totals.items()]
    lines += ["**Totals over all tasks**", ""]
    lines += table(["arm", "score", "task context", "context saved", "total input", "cost",
                    "cost change", "time (s)", "sessions using CS"], summary)
    labels = [ARM_NAMES[a] for a in arms]
    lines += bar_chart("Total input tokens sent to Claude (thousands)", labels,
                       [totals[a]["input"] / 1000 for a in arms], "k tokens")
    lines += bar_chart("Total cost (US cents)", labels, [100 * totals[a]["cost"] for a in arms], "cents")

    best = "C" if "C" in totals else arms[-1]
    logs = [t for t in done if t.kind == "logs"]
    logs_in = {a: sum(pair(t.id)[a]["total_input_tokens"] for t in logs) for a in arms}
    stats = {"arm": ARM_NAMES[best],
             "input_reduction": 100 * (1 - totals[best]["input"] / a0["input"]),
             "logs_reduction": 100 * (1 - logs_in[best] / logs_in["A"]) if logs else 0,
             "quality_retained": 100 * totals[best]["score"] / a0["score"] if a0["score"] else 0}
    return lines, stats


def targets_section(tool: dict, ab: dict | None) -> list[str]:
    reduction = ab["input_reduction"] if ab else tool["reduction"]
    quality = ab["quality_retained"] if ab else tool["quality"]
    src = f"end-to-end, {ab['arm']} vs A" if ab else "tool-level"
    rows = [
        ["Token reduction (total input to Claude)", "≥ 60%", f"{reduction:.1f}% ({src}, all tasks)",
         check(reduction >= TARGETS["reduction"])],
        *([["… large inputs only (log tasks)", "≥ 60%", f"{ab['logs_reduction']:.1f}% ({src})",
            check(ab["logs_reduction"] >= TARGETS["reduction"])]] if ab else []),
        ["Token reduction, tool level", "≥ 60%", (f"{tool['reduction']:.1f}% overall · "
         f"{tool['avg_reduction']:.1f}% avg per call"), check(tool["avg_reduction"] >= TARGETS["reduction"])],
        ["Task quality vs baseline", "≥ 90%", f"{quality:.0f}% ({src})", check(quality >= TARGETS["quality"])],
        ["Latency p50", "< 5 s", f"{tool['p50_s']:.1f} s", check(tool["p50_s"] < TARGETS["p50_s"])],
        ["Latency p95", "< 15 s", f"{tool['p95_s']:.1f} s", check(tool["p95_s"] < TARGETS["p95_s"])],
        ["Crashes", "0", tool["crashes"], check(tool["crashes"] == 0)],
    ]
    return ["## Spec §2 targets", ""] + table(["metric", "target", "measured", ""], rows)


def machine() -> str:
    def sysctl(key: str) -> str:
        return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, check=False).stdout.strip()
    mem = sysctl("hw.memsize")
    return f"{sysctl('machdep.cpu.brand_string')}, {int(mem) // 2**30 if mem else '?'} GB, macOS {platform.mac_ver()[0]}"


def write_report() -> Path:
    tools, models, ab = load("tools.json"), load("compare.json"), load("ab.json")
    lines = ["# Context Saver benchmark results", "",
             f"Generated by `uv run bench/run_all.py` on {date.today()} · {machine()}.",
             (f"{len(TASKS)} tasks with known answers are defined in `bench/tasks.py` "
             "(inputs are rebuilt deterministically in `samples/bench/`). "
             "Each answer is scored by regex rubric: 2 = every required fact present, "
             "1 = at least half, 0 = fewer or a made-up detail."), ""]
    tool_lines, tool_stats = tools_section(tools) if tools else ([], None)
    ab_lines, ab_stats = ab_section(ab) if ab else ([], None)
    if tool_stats:
        lines += targets_section(tool_stats, ab_stats)
    lines += tool_lines
    if models:
        lines += compare_section(models)
    lines += ab_lines
    notes = BENCH / "FINDINGS.md"
    if notes.exists():
        lines += [notes.read_text().strip(), ""]
    out = BENCH / "RESULTS.md"
    out.write_text("\n".join(lines))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--skip-compare", action="store_true")
    parser.add_argument("--ab", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    if not args.report_only:
        prepare_inputs()
        run_tools(args.repeat)
        if not args.skip_compare:
            subprocess.run([sys.executable, str(BENCH / "compare_models.py")], check=True)
        if args.ab:
            subprocess.run([sys.executable, str(BENCH / "ab_test.py")], check=True)
    print(f"wrote {write_report()}")


if __name__ == "__main__":
    main()
