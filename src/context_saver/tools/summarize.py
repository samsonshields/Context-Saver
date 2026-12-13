"""summarize_file: condense one text or code file with the local model."""

import time
from pathlib import Path

from ..chunker import map_reduce, split_text
from ..config import ChunkingConfig
from ..llm import LLM, LLMError
from ..metrics import note
from ..pathguard import PathError, PathGuard

PROMPTS = Path(__file__).parent.parent / "prompts"
SINGLE = (PROMPTS / "summarize.md").read_text()
CHUNK = (PROMPTS / "summarize_chunk.md").read_text()
REDUCE = (PROMPTS / "summarize_reduce.md").read_text()


def summarize_file(llm: LLM, guard: PathGuard, chunking: ChunkingConfig,
                   path: str, focus: str | None = None, max_words: int = 200) -> str:
    start = time.perf_counter()
    try:
        text = guard.read(path)
    except PathError as e:
        return f"Error: {e}"

    prefix = f"File: {Path(path).name}\n"
    if focus:
        prefix += f"Focus topic: {focus}\n"

    chunks = split_text(text, chunking.chunk_chars, chunking.overlap_chars)
    note(input_chars=len(text), chunks=len(chunks))
    try:
        if len(chunks) <= 1:
            summary = llm.chat(SINGLE.format(max_words=max_words), f"{prefix}\n{text}")
        else:
            summary = map_reduce(llm, chunks, CHUNK, REDUCE.format(max_words=max_words),
                                 user_prefix=prefix, workers=chunking.map_workers)
    except LLMError as e:
        return f"Error: {e}"

    seconds = time.perf_counter() - start
    return (f"{summary}\n\n"
            f"[source: {len(text):,} chars in {len(chunks)} chunk(s) → summary: {len(summary):,} chars · "
            f"{seconds:.1f}s · model {llm.cfg.model}]")