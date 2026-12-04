import threading

from context_saver.chunker import map_reduce, split_text


def test_short_text_is_one_chunk():
    assert split_text("just a little text\n", max_chars=100) == ["just a little text\n"]


def test_chunks_respect_size_and_rejoin_to_original():
    text = "".join(f"# Section {i}\n\nSome words about section {i}.\n\n" for i in range(200))
    chunks = split_text(text, max_chars=500)
    assert len(chunks) > 1
    assert all(len(c) <= 500 for c in chunks)
    assert "".join(chunks) == text  # natural splits lose nothing and repeat nothing


def test_splits_happen_at_headings():
    text = "".join(f"# Section {i}\n" + "word " * 30 + "\n\n" for i in range(20))
    for chunk in split_text(text, max_chars=500):
        assert chunk.startswith("# Section")


def test_text_without_boundaries_uses_overlap():
    text = "x" * 2500  # one giant line, like a minified file
    chunks = split_text(text, max_chars=1000, overlap=100)
    assert all(len(c) <= 1000 for c in chunks)
    assert sum(len(c) for c in chunks) > len(text)  # overlap repeats some characters
    assert "".join(chunks).count("x") == sum(len(c) for c in chunks)


class FakeLLM:
    """Stands in for the real model: records calls and returns short canned answers."""

    def __init__(self):
        self.calls = []
        self.lock = threading.Lock()

    def chat(self, system, user):
        with self.lock:
            self.calls.append((system, user))
        return "MERGED" if system == "REDUCE" else f"note {len(self.calls)}"


def test_map_reduce_summarizes_each_chunk_then_merges():
    llm = FakeLLM()
    result = map_reduce(llm, ["a", "b", "c"], "MAP", "REDUCE")
    assert result == "MERGED"
    assert [s for s, _ in llm.calls].count("MAP") == 3
    assert llm.calls[-1][0] == "REDUCE"
    assert "Part 3:" in llm.calls[-1][1]