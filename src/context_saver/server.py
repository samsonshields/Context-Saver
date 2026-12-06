from mcp.server.mcpserver import MCPServer
from .config import load_config
from .llm import LLM
from .pathguard import PathGuard
from .tools.logs import digest_logs as _digest_logs
from .tools.summarize import summarize_file as _summarize_file

mcp = MCPServer("context-saver")
config = load_config()
llm = LLM(config.chat)
guard = PathGuard(config.safety)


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
    return _summarize_file(llm, guard, config.chunking, path, focus, max_words)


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
    return _digest_logs(llm, guard, path, level, since)


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()