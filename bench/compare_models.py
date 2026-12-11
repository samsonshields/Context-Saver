"""Compare local chat models on the same tasks: quality, latency, speed and size.

Each model is loaded alone (everything else unloaded) with the same context length,
warmed up, then run on every chat-model task (logs, summarize, diff). Notes tasks are
skipped because they use the embedding model, not the chat model.

Usage:  uv run python bench/compare_models.py [--models qwen-mlx,qwen-gguf,lfm-mlx]
Writes: bench/results/compare.json
"""

import argparse
import json
import re
import statistics
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tasks import (
    CHAT_KINDS,
    RESULTS,
    TASKS,
    bench_config,
    prepare_inputs,
    run_tool_task,
)

from context_saver.config import ChatConfig
from context_saver.llm import LLM

LMS = str(Path.home() / ".lmstudio/bin/lms")
CONTEXT_LENGTH = 8192
DEFAULT_MODELS = ["qwen3.5-9b-mlx", "text-embedding-nomic-embed-text-v1.5"]  # restored at the end

# name -> (lms model key, label shown in RESULTS.md). The GGUF was downloaded with
# `lms get "qwen/qwen3.5-9b@q4_k_m" --gguf`, but Bionic indexed that key as the MLX copy, so it
# is registered under its own key with:
#   lms import ~/.lmstudio/models/lmstudio-community/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf \
#       --hard-link --user-repo bench/Qwen3.5-9B-GGUF -y
MODELS = {
    "qwen-mlx": ("qwen3.5-9b-mlx", "Qwen 3.5 9B · MLX 4-bit"),
    "qwen-gguf": ("bench/qwen3.5-9b", "Qwen 3.5 9B · GGUF Q4_K_M"),
    "lfm-mlx": ("lfm2.5-24b-a2b-mlx", "LFM2.5 24B-A2B · MLX 4-bit"),
}

# Reasoning text that escaped into the answer (a model ignoring the "skip thinking" prefill).
LEAK = re.compile(r"\b(we need to|the user (says|wants|asks)|let me think|okay, so)\b", re.IGNORECASE)

SPEED_PROMPT = "Explain in about 300 words how a hash map handles collisions."


def lms(*args: str) -> str:
    return subprocess.run([LMS, *args], check=True, capture_output=True, text=True).stdout


def load_only(key: str) -> dict:
    """Unload everything, load one model, and return its `lms ps` entry."""
    lms("unload", "--all")
    lms("load", key, "--context-length", str(CONTEXT_LENGTH), "-y")
    loaded = json.loads(lms("ps", "--json"))
    return next(m for m in loaded if m["type"] == "llm")  # the only model loaded


def restore_defaults() -> None:
    lms("unload", "--all")
    lms("load", DEFAULT_MODELS[0], "--context-length", str(CONTEXT_LENGTH), "-y")
    lms("load", DEFAULT_MODELS[1], "-y")


def decode_speed(llm: LLM) -> float:
    """Generated tokens per second on one plain prompt (no map-reduce, no parallel calls)."""
    before = llm.completion_tokens
    start = time.perf_counter()
    llm.chat("You are a helpful assistant.", SPEED_PROMPT)
    return (llm.completion_tokens - before) / (time.perf_counter() - start)


def run_model(name: str) -> dict:
    key, label = MODELS[name]
    print(f"\n== {label}: loading {key}", flush=True)
    info = load_only(key)
    chat = replace(ChatConfig(), model=info["identifier"], max_tokens=800)
    llm = LLM(chat)
    llm.chat("You are a helpful assistant.", "Say OK.")  # warm-up: first call pays one-time costs
    speed = decode_speed(llm)
    print(f"   {speed:.1f} tokens/s", flush=True)

    config = bench_config(chat=chat)
    rows = []
    for task in TASKS:
        if task.kind not in CHAT_KINDS:
            continue
        try:
            row = run_tool_task(task, config, llm=llm)
        except Exception as e:  # noqa: BLE001 — a crash is a result too (spec: 0 crashes)
            row = {"task": task.id, "kind": task.kind, "score": 0, "seconds": None,
                   "crash": f"{type(e).__name__}: {e}", "reply": ""}
        print(f"   {row['task']:<18} score {row['score']}  {row['seconds']}s", flush=True)
        rows.append(row)

    times = [r["seconds"] for r in rows if r["seconds"] is not None]
    return {
        "name": name, "label": label, "model": info["identifier"],
        "format": info.get("format"), "engine": info.get("engine"),
        "size_gb": round(info["sizeBytes"] / 1e9, 2),
        "context_length": CONTEXT_LENGTH,
        "tokens_per_s": round(speed, 1),
        "quality": sum(r["score"] for r in rows), "quality_max": 2 * len(rows),
        "mean_s": round(statistics.mean(times), 2) if times else None,
        "median_s": round(statistics.median(times), 2) if times else None,
        "total_s": round(sum(times), 1),
        "crashes": sum("crash" in r for r in rows),
        "leaks": sum(bool(LEAK.search(r["reply"])) for r in rows),
        "prompt_tokens": llm.prompt_tokens, "completion_tokens": llm.completion_tokens,
        "tasks": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default=",".join(MODELS))
    args = parser.parse_args()

    prepare_inputs()
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / "compare.json"
    # Keep earlier results for models not rerun this time, in MODELS order.
    saved = {m["name"]: m for m in json.loads(out.read_text())} if out.exists() else {}
    try:
        for name in args.models.split(","):
            saved[name] = run_model(name)
            results = [saved[n] for n in MODELS if n in saved]
            out.write_text(json.dumps(results, indent=2))  # save after each model
    finally:
        print("\nRestoring default models", flush=True)
        restore_defaults()
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
