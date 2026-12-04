"""summarize_file: condense one text or code file with the local model."""

import time
from pathlib import Path

from ..llm import LLM, LLMError

PROMPT = (Path(__file__).parent.parent / "prompts" / "summarize.md").read_text()

# Until chunking arrives in M3, the whole file must fit in the model's 8192-token window.
# ~4 characters per token -> 20,000 chars is about 5,000 tokens, leaving room for the prompt and answer.
MAX_CHARS = 20_000


def summarize_file(llm: LLM, path: str, focus: str | None = None, max_words: int = 200) -> str:
    start = time.perf_counter()

    file = Path(path).expanduser()
    if not file.is_file():
        return f"Error: {file} is not a file."
    try:
        text = file.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return f"Error: {file} is not a UTF-8 text file."
    if len(text) > MAX_CHARS:
        return (f"Error: {file.name} is {len(text):,} characters; summarize_file currently handles "
                f"up to {MAX_CHARS:,}. Read the parts you need directly instead.")

    system = PROMPT.format(max_words=max_words)
    user = f"File: {file.name}\n"
    if focus:
        user += f"Focus topic: {focus}\n"
    user += f"\n{text}"

    try:
        summary = llm.chat(system, user)
    except LLMError as e:
        return f"Error: {e}"

    seconds = time.perf_counter() - start
    return (f"{summary}\n\n"
            f"[source: {len(text):,} chars → summary: {len(summary):,} chars · "
            f"{seconds:.1f}s · model {llm.cfg.model}]")