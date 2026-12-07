import subprocess

import pytest

from context_saver.config import ChunkingConfig, SafetyConfig
from context_saver.llm import LLMError
from context_saver.pathguard import PathGuard
from context_saver.tools.diff import explain_diff, split_diff


def git(repo, *args):
    subprocess.run(["git", "-C", str(repo), "-c", "user.email=t@t", "-c", "user.name=t", *args],
                   check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    """A git repo with one commit, plus a staged code file and a staged secret file."""
    git(tmp_path, "init", "-q")
    git(tmp_path, "commit", "-q", "--allow-empty", "-m", "init")
    (tmp_path / "app.py").write_text("print('hi')\n")
    (tmp_path / ".env").write_text("SECRET=hunter2\n")
    git(tmp_path, "add", "-A")
    return tmp_path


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
        return "Summary: ok"


def run(folder, llm=None, **kwargs):
    guard = PathGuard(SafetyConfig(allowed_roots=[str(folder)]))
    return explain_diff(llm or FakeLLM(), guard, ChunkingConfig(), str(folder), **kwargs)


def test_staged_changes_are_explained(repo):
    llm = FakeLLM()
    out = run(repo, llm)
    assert "app.py" in out and "Summary: ok" in out
    assert "print('hi')" in llm.calls[0]


def test_secret_files_never_reach_the_model(repo):
    llm = FakeLLM()
    out = run(repo, llm)
    assert "hunter2" not in llm.calls[0]
    assert ".env" not in out


def test_option_injection_is_rejected(repo):
    out = run(repo, ref="--output=stolen.txt")
    assert out.startswith("Error:")
    assert not (repo / "stolen.txt").exists()


def test_unstaged_changes_and_empty_staged_hint(repo):
    git(repo, "commit", "-q", "-m", "add app")
    (repo / "app.py").write_text("print('bye')\n")
    assert "app.py" in run(repo, staged=False)
    assert "No staged changes" in run(repo)  # nothing staged now


def test_diff_against_a_ref(repo):
    git(repo, "commit", "-q", "-m", "add app")
    assert "app.py" in run(repo, ref="HEAD~1")


def test_not_a_git_repo(tmp_path):
    assert run(tmp_path).startswith("Error: git failed")


def test_model_down_still_shows_file_stats(repo):
    out = run(repo, FakeLLM(fail=True))
    assert "app.py | 1 +" in out
    assert "local model unavailable" in out


def test_split_diff_keeps_files_whole():
    diff = "".join(f"diff --git a/f{i} b/f{i}\n" + "+line\n" * 15 for i in range(3))
    chunks = split_diff(diff, max_chars=250, overlap=0)
    assert len(chunks) > 1
    assert all(c.startswith("diff --git") for c in chunks)
    assert "".join(chunks) == diff