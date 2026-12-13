"""Split long text into pieces the model can handle, and summarize them with map-reduce."""

import re
from concurrent.futures import ThreadPoolExecutor

from .llm import LLM

# Lines that start a new section: Markdown headings, top-level def/class, decorators.
_HEADER = re.compile(r"(#{1,6} |def |async def |class |@)")

# The merge step's input must fit in the model's 8192-token window (~4 chars per token).
REDUCE_MAX_CHARS = 16_000


def _blocks(text: str) -> list[str]:
    """Cut text into small blocks at natural boundaries. Joining the blocks gives back the text."""
    blocks, current = [], []
    for line in text.splitlines(keepends=True):
        prev = current[-1] if current else None
        # Start a new block at the first text line after a blank line, or at a header
        # (unless the previous line is a decorator that belongs to this def/class).
        starts_block = prev is not None and line.strip() and (not prev.strip() or (_HEADER.match(line) and not prev.startswith("@")))
        if starts_block:
            blocks.append("".join(current))
            current = []
        current.append(line)
    if current:
        blocks.append("".join(current))
    return blocks


def _hard_split(text: str, max_chars: int, overlap: int) -> list[str]:
    """Fallback for a block with no natural boundary: fixed-size pieces, cut at a line end
    when possible, each starting `overlap` characters before the previous one ended."""
    pieces, start = [], 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            newline = text.rfind("\n", start + max_chars // 2, end)
            if newline != -1:
                end = newline + 1
        pieces.append(text[start:end])
        if end == len(text):
            break
        start = max(end - overlap, start + 1)
    return pieces


def split_text(text: str, max_chars: int = 6000, overlap: int = 300) -> list[str]:
    """Pack natural blocks into chunks of at most max_chars characters."""
    chunks, current = [], ""
    for block in _blocks(text):
        if len(block) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_hard_split(block, max_chars, overlap))
        elif len(current) + len(block) > max_chars:
            chunks.append(current)
            current = block
        else:
            current += block
    if current.strip():
        chunks.append(current)
    return chunks


def _group(notes: list[str], max_chars: int) -> list[list[str]]:
    groups, current, size = [], [], 0
    for note in notes:
        if current and size + len(note) > max_chars:
            groups.append(current)
            current, size = [], 0
        current.append(note)
        size += len(note)
    if current:
        groups.append(current)
    return groups


def _numbered(notes: list[str]) -> str:
    return "\n\n".join(f"Part {i}:\n{note}" for i, note in enumerate(notes, 1))


def map_reduce(llm: LLM, chunks: list[str], map_system: str, reduce_system: str,
               user_prefix: str = "", workers: int = 2) -> str:
    """Map: summarize every chunk (a few at a time). Reduce: merge the notes into one answer,
    first in groups if all of them together would not fit in one request."""
    total = len(chunks)

    def summarize_chunk(item: tuple[int, str]) -> str:
        i, chunk = item
        return llm.chat(map_system, f"{user_prefix}Part {i} of {total}:\n\n{chunk}")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        notes = list(pool.map(summarize_chunk, enumerate(chunks, 1)))

    while len(_numbered(notes)) > REDUCE_MAX_CHARS:
        groups = _group(notes, REDUCE_MAX_CHARS)
        if len(groups) == len(notes):  # every note is huge; grouping can't shrink further
            break
        notes = [llm.chat(map_system, user_prefix + _numbered(g)) for g in groups]

    return llm.chat(reduce_system, user_prefix + _numbered(notes))