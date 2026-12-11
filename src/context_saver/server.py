from mcp.server.mcpserver import MCPServer

from .config import load_config
from .llm import LLM, Embedder
from .metrics import Metrics
from .pathguard import PathGuard
from .tools.diff import explain_diff as _explain_diff
from .tools.logs import digest_logs as _digest_logs
from .tools.notes import index_notes as _index_notes
from .tools.notes import search_notes as _search_notes
from .tools.status import server_status as _server_status
from .tools.summarize import summarize_file as _summarize_file

mcp = MCPServer("context-saver")
config = load_config()
llm = LLM(config.chat)
guard = PathGuard(config.safety)
embedder = Embedder(config.embeddings)
metrics = Metrics(config.metrics.path, config.chat.backend)


@mcp.tool()
def ping(message: str) -> str:
    """Health check. Echoes the message back. Use only to test connection."""
    return f"pong: {message}"


@mcp.tool()
def summarize_file(path: str, focus: str | None = None, max_words: int = 200) -> str:
    """Summarize a large text or code file with a local model, so you get the gist
    without loading the whole file into your context.

    Use for long files (roughly 300+ lines) or when you only need an overview or one
    aspect of a file; pass `focus` (e.g. "error handling") to narrow it.
    Do NOT use when you need to edit the file or need exact line contents: read it directly.

    Args:
        path: Absolute path to the file.
        focus: Optional topic to concentrate on.
        max_words: Rough length limit for the summary.
    """
    return metrics.run("summarize_file", llm.cfg.model,
                       lambda: _summarize_file(llm, guard, config.chunking, path, focus, max_words))


@mcp.tool()
def digest_logs(path: str, level: str = "error", since: str | None = None) -> str:
    """Condense a log file into a numbered list of distinct issues, each with its count,
    first/last time seen, one example line, and a likely cause.

    Use this instead of reading a log file directly: repeated lines are collapsed and
    noise is filtered out before anything reaches you.

    Args:
        path: Absolute path to the log file.
        level: "error" (default), "warn" (warnings and errors) or "all".
        since: Optional timestamp like "2026-12-01 14:00:00"; ignore earlier entries.
    """
    return metrics.run("digest_logs", llm.cfg.model,
                       lambda: _digest_logs(llm, guard, path, level, since))


@mcp.tool()
def explain_diff(repo_path: str, ref: str | None = None, staged: bool = True) -> str:
    """Summarize a git diff file by file, flag risky edits, and suggest a commit message.

    Use before committing or when reviewing changes, instead of reading a long diff yourself.
    By default it explains the staged changes. Set staged=false for unstaged edits, or pass
    `ref` (e.g. "HEAD~1", "main", "main..HEAD") to compare against a commit or branch.

    Args:
        repo_path: Absolute path to the repository folder.
        ref: Optional commit, branch, tag or range to diff against.
        staged: Used when no ref is given: true = staged changes, false = unstaged changes.
    """
    return metrics.run("explain_diff", llm.cfg.model,
                       lambda: _explain_diff(llm, guard, config.chunking, repo_path, ref, staged))


@mcp.tool()
def search_notes(query: str, top_k: int = 5, folder: str | None = None) -> str:
    """Search a folder of notes (.md, .txt) by meaning, not just exact words, and return the
    best-matching passages with their file path, heading and a short snippet.

    Use to find where something was written down, e.g. "what did we decide about the database?".
    The index refreshes automatically for new or edited notes. Read the returned file if you
    need the full context.

    Args:
        query: What to look for, in plain words.
        top_k: How many passages to return (1-20).
        folder: Absolute path to a notes folder. Defaults to the configured notes folder.
    """
    return metrics.run("search_notes", embedder.cfg.model,
                       lambda: _search_notes(embedder, guard, config.notes, query, top_k, folder))


@mcp.tool()
def index_notes(folder: str | None = None, force: bool = False) -> str:
    """Build or refresh the search index for a notes folder.

    search_notes refreshes the index by itself, so you rarely need this. Use it to build the
    index for a large folder ahead of time, or with force=true to rebuild from scratch.

    Args:
        folder: Absolute path to a notes folder. Defaults to the configured notes folder.
        force: Re-embed every file, even unchanged ones.
    """
    return metrics.run("index_notes", embedder.cfg.model,
                       lambda: _index_notes(embedder, guard, config.notes, folder, force))


@mcp.tool()
def server_status() -> str:
    """Check whether Context Saver is ready: is the local model server reachable, are the chat
    and embedding models loaded, which folders can be read, and how big the notes index is.

    Also shows how many tokens Context Saver has saved so far, from its metrics log.

    Use when another Context Saver tool returns an error, or before a long task to confirm the
    local models are up. It changes nothing.
    """
    return _server_status(config)


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()