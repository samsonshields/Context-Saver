from context_saver.config import SafetyConfig
from context_saver.llm import LLMError
from context_saver.pathguard import PathGuard
from context_saver.tools.logs import digest_logs, group_entries, parse_entries

LOG = """\
2026-12-01 08:00:00,001 INFO http - GET /health 200 3ms
2026-12-01 08:00:01,002 \x1b[31mERROR\x1b[0m db - connection failed (attempt=1)
2026-12-01 08:00:02,003 ERROR db - connection failed (attempt=2)
2026-12-01 08:00:03,004 WARN db - slow query took 1200ms
2026-12-01 09:00:00,005 ERROR api - Unhandled exception (request_id=3c31c67b)
Traceback (most recent call last):
  File "orders.py", line 88, in create_order
KeyError: 'customer_id'
2026-12-01 09:30:00,006 ERROR db - connection failed (attempt=3)
"""

def test_strips_colors_and_reads_levels():
    entries = parse_entries(LOG)
    assert [e.level for e in entries] == ["INFO", "ERROR", "ERROR", "WARN", "ERROR", "ERROR"]
    assert "\x1b" not in entries[1].line


def test_traceback_lines_attach_to_the_entry_above():
    entries = parse_entries(LOG)
    assert entries[4].last_detail == "KeyError: 'customer_id'"
    assert len(entries) == 6  # traceback lines are not separate entries


def test_repeats_with_different_numbers_are_grouped():
    groups = group_entries(parse_entries(LOG), "error")
    assert [g.count for g in groups] == [3, 1]  # most frequent first
    db = groups[0]
    assert db.first_seen == "2026-12-01 08:00:01"
    assert db.last_seen == "2026-12-01 09:30:00"


def test_level_filter():
    entries = parse_entries(LOG)
    assert len(group_entries(entries, "error")) == 2
    assert len(group_entries(entries, "warn")) == 3
    assert len(group_entries(entries, "all")) == 4


def test_since_filter():
    groups = group_entries(parse_entries(LOG), "error", since="2026-12-01 09:00:00")
    assert sorted(g.count for g in groups) == [1, 1]


class FakeLLM:
    class cfg:
        model = "fake"

    def __init__(self, fail=False):
        self.fail = fail
        self.calls = []

    def chat(self, system, user):
        self.calls.append(user)
        if self.fail:
            raise LLMError("server down")
        return "1. db timeout\n2. missing field\nLook first at: 1"


def _setup(tmp_path):
    (tmp_path / "app.log").write_text(LOG)
    return PathGuard(SafetyConfig(allowed_roots=[str(tmp_path)])), str(tmp_path / "app.log")


def test_digest_sends_only_the_grouped_table_to_the_model(tmp_path):
    guard, path = _setup(tmp_path)
    llm = FakeLLM()
    out = digest_logs(llm, guard, path)
    assert "2 distinct error issue(s)" in out
    assert "×3" in out and "Look first at: 1" in out
    assert "GET /health" not in llm.calls[0]


def test_digest_still_returns_facts_when_model_is_down(tmp_path):
    guard, path = _setup(tmp_path)
    out = digest_logs(FakeLLM(fail=True), guard, path)
    assert "×3" in out
    assert "local model unavailable" in out


def test_bad_arguments_return_errors(tmp_path):
    guard, path = _setup(tmp_path)
    assert digest_logs(FakeLLM(), guard, path, level="loud").startswith("Error:")
    assert digest_logs(FakeLLM(), guard, path, since="yesterday").startswith("Error:")