import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))

from ab_test import parse_stream
from tasks import TASKS, Task, score

TASK = Task("t", "logs", "digest_logs", {}, "q", [r"alpha", r"beta", r"gamma", r"delta"],
            forbid=[r"\bomega\b"])


def test_score_all_checks_is_2():
    assert score("Alpha beta GAMMA delta", TASK) == 2


def test_score_half_checks_is_1():
    assert score("alpha beta", TASK) == 1


def test_score_under_half_is_0():
    assert score("alpha", TASK) == 0


def test_forbidden_detail_zeroes_score():
    assert score("alpha beta gamma delta omega", TASK) == 0


def test_task_ids_are_unique():
    ids = [t.id for t in TASKS]
    assert len(ids) == len(set(ids))


def test_absent_topic_check_matches_expected_phrasing():
    absent = next(t for t in TASKS if t.id == "spec-absent")
    assert score("The file does not mention Kubernetes deployment.", absent) == 2
    assert score("Deploy it with helm charts.", absent) == 0


def _event(**kw) -> str:
    return json.dumps(kw)


def test_parse_stream_counts_each_message_once_and_lists_tools():
    usage1 = {"input_tokens": 10, "cache_read_input_tokens": 100, "cache_creation_input_tokens": 0,
              "output_tokens": 5}
    usage2 = {"input_tokens": 20, "cache_read_input_tokens": 200, "cache_creation_input_tokens": 50,
              "output_tokens": 7}
    lines = [
        _event(type="system", subtype="init"),
        # The same message streamed in two parts must only be counted once.
        _event(type="assistant", message={"id": "m1", "usage": usage1, "content": [
            {"type": "tool_use", "name": "Read"}]}),
        _event(type="assistant", message={"id": "m1", "usage": usage1, "content": [
            {"type": "tool_use", "name": "mcp__context-saver__digest_logs"}]}),
        "not json",
        _event(type="assistant", message={"id": "m2", "usage": usage2, "content": [
            {"type": "text", "text": "done"}]}),
        _event(type="result", subtype="success", result="done", total_cost_usd=0.01,
               num_turns=2, duration_ms=1500),
    ]
    row = parse_stream(lines)
    assert row["answer"] == "done"
    assert row["error"] is False
    assert row["model_calls"] == 2
    assert row["total_input_tokens"] == 110 + 270
    assert row["final_context_tokens"] == 270 + 7
    assert row["output_tokens"] == 12
    assert row["tools"] == ["Read", "mcp__context-saver__digest_logs"]
    assert row["duration_s"] == 1.5


def test_parse_stream_with_no_result_is_an_error():
    assert parse_stream([])["error"] is True
