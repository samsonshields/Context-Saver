import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from context_saver.config import (ChatConfig, ChunkingConfig, Config, EmbeddingsConfig,
                                  MetricsConfig, NotesConfig, SafetyConfig)
from context_saver.metrics import Metrics
from context_saver.tools.notes import open_index
from context_saver.tools.status import model_states, server_status


def fake_server(routes):
    """Start a local HTTP server that answers GET requests from `routes` ({path: json}).
    Any other path gets a 404. Returns (base_url, server)."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path in routes:
                body = json.dumps(routes[self.path]).encode()
                self.send_response(200)
            else:
                body = b"not found"
                self.send_response(404)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):  # keep test output quiet
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)  # port 0: the OS picks a free port
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()  # fast shutdown
    return f"http://127.0.0.1:{server.server_port}/v1", server


@pytest.fixture
def lmstudio():
    url, server = fake_server({"/api/v0/models": {"data": [
        {"id": "chat-model", "state": "loaded"},
        {"id": "embed-model", "state": "not-loaded"},
    ]}})
    yield url
    server.shutdown()


def make_config(tmp_path, url, chat_model="chat-model", notes_root=""):
    return Config(
        chat=ChatConfig(base_url=url, model=chat_model),
        safety=SafetyConfig(allowed_roots=[str(tmp_path)]),
        chunking=ChunkingConfig(),
        embeddings=EmbeddingsConfig(base_url=url, model="embed-model"),
        notes=NotesConfig(root=notes_root, index_path=str(tmp_path / "index.sqlite")),
        metrics=MetricsConfig(path=str(tmp_path / "metrics.jsonl")),
    )


def test_reports_loaded_and_not_loaded_models(tmp_path, lmstudio):
    out = server_status(make_config(tmp_path, lmstudio))
    assert "chat-model at" in out and ": loaded" in out
    assert "embed-model" in out and "NOT LOADED" in out and "lms load embed-model" in out


def test_falls_back_to_standard_models_list():
    url, server = fake_server({"/v1/models": {"data": [{"id": "m"}]}})
    try:
        assert model_states(url) == {"m": "available"}
    finally:
        server.shutdown()


def test_server_down(tmp_path):
    out = server_status(make_config(tmp_path, "http://127.0.0.1:9/v1"))  # port 9: nothing there
    assert out.count("SERVER NOT REACHABLE") == 2


def test_misspelled_model(tmp_path, lmstudio):
    out = server_status(make_config(tmp_path, lmstudio, chat_model="chat-modle"))
    assert "MODEL NOT FOUND" in out and "chat-model" in out


def test_notes_index_counts(tmp_path, lmstudio):
    cfg = make_config(tmp_path, lmstudio, notes_root=str(tmp_path))
    assert "not built yet" in server_status(cfg)
    con = open_index(cfg.notes.index_path)
    con.execute("INSERT INTO files VALUES ('a.md', 1.0)")
    con.execute("INSERT INTO chunks VALUES ('a.md', 'h', 't', x'00')")
    con.commit()
    con.close()
    out = server_status(cfg)
    assert "1 files, 1 passages" in out
    assert f"{tmp_path} (ok)" in out


def test_missing_folders_are_flagged(tmp_path, lmstudio):
    cfg = make_config(tmp_path, lmstudio, notes_root=str(tmp_path / "nope"))
    assert "nope (MISSING)" in server_status(cfg)


def test_savings_section(tmp_path, lmstudio):
    cfg = make_config(tmp_path, lmstudio)
    assert "no tool calls recorded yet" in server_status(cfg)

    def fake_tool():
        from context_saver.metrics import note
        note(input_chars=4000)  # 1,000 estimated tokens read
        return "x" * 400        # 100 estimated tokens returned

    metrics = Metrics(cfg.metrics.path, "test")
    metrics.run("summarize_file", "m", fake_tool)
    metrics.run("summarize_file", "m", lambda: "Error: nope")
    out = server_status(cfg)
    assert "2 calls (1 failed)" in out
    assert "1,000 estimated tokens read locally → 100 sent to Claude: 90.0% fewer overall" in out
    assert "- summarize_file: 2 calls, 1 failed, 90.0% fewer tokens" in out


def test_bigger_reply_than_input_is_shown_as_more(tmp_path, lmstudio):
    cfg = make_config(tmp_path, lmstudio)

    def chatty_tool():
        from context_saver.metrics import note
        note(input_chars=400)
        return "x" * 800

    Metrics(cfg.metrics.path, "test").run("search_notes", "m", chatty_tool)
    out = server_status(cfg)
    assert "- search_notes: 1 call, 100.0% more tokens" in out
