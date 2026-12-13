import os
import re
import zlib

import numpy as np
import pytest

from context_saver.config import NotesConfig, SafetyConfig
from context_saver.llm import LLMError
from context_saver.pathguard import PathGuard
from context_saver.tools.notes import index_notes, search_notes, split_note


class FakeEmbedder:
    """Stands in for the embedding model: a word-count vector, so texts that share
    words point in similar directions. Deterministic and instant."""

    class cfg:
        model = "fake"

    def __init__(self, fail=False):
        self.fail = fail
        self.texts_embedded = 0

    def embed(self, texts):
        if self.fail:
            raise LLMError("server down")
        self.texts_embedded += len(texts)
        out = np.zeros((len(texts), 256), dtype=np.float32)
        for i, text in enumerate(texts):
            for word in re.findall(r"[a-z]+", text.lower()):
                out[i, zlib.crc32(word.encode()) % 256] += 1  # crc32: same result every run
        return out / np.linalg.norm(out, axis=1, keepdims=True)


@pytest.fixture
def notes(tmp_path):
    folder = tmp_path / "notes"
    folder.mkdir()
    (folder / "db.md").write_text("# Database\nWe chose PostgreSQL for transactions.\n")
    (folder / "food.md").write_text("# Lunch\nTacos and ramen near the office.\n")
    (folder / ".env").write_text("DATABASE_PASSWORD=hunter2\n")
    guard = PathGuard(SafetyConfig(allowed_roots=[str(tmp_path)]))
    cfg = NotesConfig(root=str(folder), index_path=str(tmp_path / "index.sqlite"))
    return folder, guard, cfg


def test_split_note_uses_headings():
    passages = split_note("intro\n# Alpha\none\n## Beta\ntwo\n", "title")
    assert [h for h, _ in passages] == ["title", "Alpha", "Beta"]
    assert passages[1][1] == "# Alpha\none\n"


def test_search_finds_the_right_note(notes):
    _folder, guard, cfg = notes
    out = search_notes(FakeEmbedder(), guard, cfg, "which database did we choose")
    first = out.splitlines()[2]
    assert "db.md" in first and "Database" in first


def test_secret_files_are_never_indexed(notes):
    _folder, guard, cfg = notes
    out = search_notes(FakeEmbedder(), guard, cfg, "database password", top_k=20)
    assert "hunter2" not in out and ".env" not in out


def test_unchanged_notes_are_not_embedded_again(notes):
    _folder, guard, cfg = notes
    embedder = FakeEmbedder()
    search_notes(embedder, guard, cfg, "database")
    after_first = embedder.texts_embedded
    search_notes(embedder, guard, cfg, "database")
    assert embedder.texts_embedded == after_first + 1  # only the query was embedded


def test_edited_and_deleted_notes_are_updated(notes):
    folder, guard, cfg = notes
    embedder = FakeEmbedder()
    search_notes(embedder, guard, cfg, "x")
    (folder / "food.md").write_text("# Lunch\nWe switched to MySQL.\n")
    os.utime(folder / "food.md", (1, 1))  # make sure the modification time differs
    (folder / "db.md").unlink()
    out = search_notes(embedder, guard, cfg, "MySQL", top_k=20)
    assert "1 changed file(s) re-indexed" in out
    assert "db.md" not in out and "food.md" in out


def test_index_notes_reports_counts(notes):
    _folder, guard, cfg = notes
    out = index_notes(FakeEmbedder(), guard, cfg)
    assert "2 file(s) embedded" in out
    out = index_notes(FakeEmbedder(), guard, cfg, force=True)
    assert "2 file(s) embedded" in out


def test_no_folder_configured(tmp_path):
    guard = PathGuard(SafetyConfig(allowed_roots=[str(tmp_path)]))
    out = search_notes(FakeEmbedder(), guard, NotesConfig(index_path=str(tmp_path / "i.db")), "x")
    assert out.startswith("Error: No notes folder")


def test_model_down_returns_error(notes):
    _folder, guard, cfg = notes
    assert search_notes(FakeEmbedder(fail=True), guard, cfg, "x").startswith("Error:")
