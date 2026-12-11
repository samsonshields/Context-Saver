"""index_notes and search_notes: local semantic search over a folder of notes.

Each note is split into small passages, every passage is turned into a vector by the
embedding model, and the vectors are stored in SQLite. A search embeds the query the
same way and returns the passages whose vectors point in the most similar direction.
"""

import os
import re
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import numpy as np

from ..chunker import split_text
from ..config import NotesConfig
from ..llm import Embedder, LLMError
from ..metrics import note
from ..pathguard import PathError, PathGuard

EXTENSIONS = {".md", ".markdown", ".txt"}
CHUNK_CHARS = 1500  # ~400 tokens, well inside the embedding model's 2,048-token window
DOC_PREFIX = "search_document: "  # nomic-embed-text is trained with these task prefixes
QUERY_PREFIX = "search_query: "
HEADING = re.compile(r"^#{1,6}\s+(.*)")

SCHEMA = """
CREATE TABLE IF NOT EXISTS files (path TEXT PRIMARY KEY, mtime REAL NOT NULL);
CREATE TABLE IF NOT EXISTS chunks (
    path TEXT NOT NULL, heading TEXT NOT NULL, text TEXT NOT NULL, embedding BLOB NOT NULL);
CREATE INDEX IF NOT EXISTS chunks_path ON chunks (path);
"""


def open_index(index_path: str) -> sqlite3.Connection:
    path = Path(index_path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    return con


def note_files(guard: PathGuard, folder: Path) -> list[Path]:
    """Every readable .md/.txt file under folder, skipping ignored folders and secret files."""
    found = []
    for dirpath, dirnames, filenames in os.walk(folder):
        dirnames[:] = [d for d in dirnames if d not in guard.cfg.ignore]  # don't descend into these
        for name in filenames:
            path = Path(dirpath) / name
            if path.suffix.lower() not in EXTENSIONS:
                continue
            try:
                found.append(guard.check(str(path)))
            except PathError:
                continue  # secret, too big, binary...
    return sorted(found)


def split_note(text: str, title: str) -> list[tuple[str, str]]:
    """(heading, passage) pairs: cut at Markdown headings, then into ~1,500-character pieces."""
    sections, heading, lines = [], title, []
    for line in text.splitlines(keepends=True):
        match = HEADING.match(line)
        if match:
            if "".join(lines).strip():
                sections.append((heading, "".join(lines)))
            heading, lines = match.group(1).strip(), []
        lines.append(line)
    if "".join(lines).strip():
        sections.append((heading, "".join(lines)))
    return [(h, piece) for h, body in sections
            for piece in split_text(body, CHUNK_CHARS, 150) if piece.strip()]


def refresh(con: sqlite3.Connection, embedder: Embedder, guard: PathGuard,
            folder: Path, force: bool = False) -> tuple[int, int, int]:
    """Bring the index for folder up to date: embed new or edited files, drop deleted ones.
    Returns (files embedded, files removed, passages added)."""
    prefix = str(folder) + os.sep
    on_disk = {str(p): p.stat().st_mtime for p in note_files(guard, folder)}
    indexed = {p: m for p, m in con.execute("SELECT path, mtime FROM files") if p.startswith(prefix)}
    removed = [p for p in indexed if p not in on_disk]
    changed = [p for p, mtime in on_disk.items() if force or indexed.get(p) != mtime]

    for p in removed + changed:
        con.execute("DELETE FROM chunks WHERE path = ?", (p,))
        con.execute("DELETE FROM files WHERE path = ?", (p,))
    con.commit()

    added = 0
    for p in changed:
        try:
            passages = split_note(guard.read(p), Path(p).stem)
        except PathError:
            continue
        if passages:
            vectors = embedder.embed([f"{DOC_PREFIX}{Path(p).stem} > {h}\n{text}"
                                      for h, text in passages])
            con.executemany("INSERT INTO chunks VALUES (?, ?, ?, ?)",
                            [(p, h, text, v.tobytes()) for (h, text), v in zip(passages, vectors, strict=True)])
        con.execute("INSERT INTO files VALUES (?, ?)", (p, on_disk[p]))
        con.commit()  # per file, so an interrupted run keeps the files it finished
        added += len(passages)
    return len(changed), len(removed), added


def search(con: sqlite3.Connection, embedder: Embedder, folder: Path,
           query: str, top_k: int) -> tuple[list[tuple[str, str, str, float]], int]:
    """Best passages under folder for query, as (path, heading, text, score), plus how many were searched."""
    prefix = str(folder) + os.sep
    rows = [r for r in con.execute("SELECT path, heading, text, embedding FROM chunks")
            if r[0].startswith(prefix)]
    if not rows:
        return [], 0
    matrix = np.vstack([np.frombuffer(r[3], dtype=np.float32) for r in rows])
    query_vector = embedder.embed([QUERY_PREFIX + query])[0]
    scores = matrix @ query_vector  # cosine similarity, because every vector has length 1
    best = np.argsort(-scores)[:top_k]
    return [(rows[i][0], rows[i][1], rows[i][2], float(scores[i])) for i in best], len(rows)


def _folder(guard: PathGuard, cfg: NotesConfig, folder: str | None) -> Path:
    target = folder or cfg.root
    if not target:
        raise PathError("No notes folder given. Pass `folder`, or set root under [notes] in config.toml.")
    return guard.check_dir(str(Path(target).expanduser()))


def index_notes(embedder: Embedder, guard: PathGuard, cfg: NotesConfig,
                folder: str | None = None, force: bool = False) -> str:
    start = time.perf_counter()
    try:
        root = _folder(guard, cfg, folder)
        with closing(open_index(cfg.index_path)) as con:
            embedded, removed, added = refresh(con, embedder, guard, root, force)
            note(chunks=added)
            total = con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    except (PathError, LLMError) as e:
        return f"Error: {e}"
    return (f"Indexed {root}: {embedded} file(s) embedded ({added} passages), {removed} removed. "
            f"The index now holds {total} passages. [{time.perf_counter() - start:.1f}s · "
            f"model {embedder.cfg.model}]")


def search_notes(embedder: Embedder, guard: PathGuard, cfg: NotesConfig,
                 query: str, top_k: int = 5, folder: str | None = None) -> str:
    start = time.perf_counter()
    top_k = max(1, min(top_k, 20))
    try:
        root = _folder(guard, cfg, folder)
        with closing(open_index(cfg.index_path)) as con:
            embedded, _, _ = refresh(con, embedder, guard, root)  # cheap when nothing changed
            results, searched = search(con, embedder, root, query, top_k)
    except (PathError, LLMError) as e:
        return f"Error: {e}"
    if not results:
        return f"No notes found in {root} (looked for {', '.join(sorted(EXTENSIONS))} files)."
    # Without this tool, Claude would have to read the files the answers came from.
    note(input_chars=sum(os.path.getsize(p) for p in {r[0] for r in results}))

    lines = [f'Top {len(results)} passages for "{query}" in {root} ({searched} searched):', ""]
    for i, (path, heading, text, score) in enumerate(results, 1):
        snippet = " ".join(text.split())
        lines.append(f"{i}. {path} — {heading} (score {score:.2f})")
        lines.append(f"   {snippet[:240]}{'…' if len(snippet) > 240 else ''}")
    updated = f"{embedded} changed file(s) re-indexed · " if embedded else ""
    lines.append(f"\n[{updated}{time.perf_counter() - start:.1f}s · model {embedder.cfg.model}]")
    return "\n".join(lines)
