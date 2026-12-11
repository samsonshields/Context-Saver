import json

import pytest

from context_saver.metrics import Metrics, note, percentile, read_records, summarize


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_run_writes_one_line_per_call(tmp_path):
    path = tmp_path / "m.jsonl"
    metrics = Metrics(str(path), "lmstudio")

    def tool():
        note(input_chars=8000, chunks=3)
        return "short answer"

    assert metrics.run("summarize_file", "qwen", tool) == "short answer"  # reply unchanged
    [line] = lines(path)
    assert line["tool"] == "summarize_file" and line["model"] == "qwen" and line["ok"] is True
    assert line["input_chars"] == 8000 and line["input_tokens_est"] == 2000
    assert line["output_chars"] == 12 and line["output_tokens_est"] == 3
    assert line["chunks"] == 3 and line["latency_ms"] >= 0 and line["ts"].endswith("Z")


def test_error_replies_are_marked_not_ok(tmp_path):
    path = tmp_path / "m.jsonl"
    Metrics(str(path), "x").run("digest_logs", "m", lambda: "Error: outside the allowed folders")
    assert lines(path)[0]["ok"] is False


def test_exceptions_are_recorded_and_still_raised(tmp_path):
    path = tmp_path / "m.jsonl"

    def broken():
        raise ValueError("bug")

    with pytest.raises(ValueError):
        Metrics(str(path), "x").run("explain_diff", "m", broken)
    assert lines(path)[0]["error"] == "ValueError"


def test_note_outside_a_call_does_nothing():
    note(input_chars=1)  # must not raise


def test_unwritable_metrics_file_does_not_break_the_tool(tmp_path):
    folder = tmp_path / "is_a_folder"
    folder.mkdir()
    assert Metrics(str(folder), "x").run("t", "m", lambda: "fine") == "fine"


def test_summarize_totals_and_skips_broken_lines(tmp_path):
    path = tmp_path / "m.jsonl"
    metrics = Metrics(str(path), "x")
    for size in (4000, 8000):
        metrics.run("summarize_file", "m", lambda size=size: (note(input_chars=size), "y" * 400)[1])
    metrics.run("index_notes", "m", lambda: "indexed")  # reads nothing for Claude: no savings
    with path.open("a") as f:
        f.write("not json\n")
    s = summarize(read_records(str(path)))
    assert s["calls"] == 3 and s["failed"] == 0
    assert s["tokens_in"] == 3000 and s["tokens_out"] == 200
    assert s["reduction"] == pytest.approx(1 - 200 / 3000)          # 93.3%: big input dominates
    assert s["avg_reduction"] == pytest.approx((0.9 + 0.95) / 2)    # 92.5%: each call counts once
    assert s["by_tool"]["index_notes"]["in"] == 0


def test_percentile_nearest_rank():
    values = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
    assert percentile(values, 50) == 500
    assert percentile(values, 95) == 1000
    assert percentile([42], 95) == 42
