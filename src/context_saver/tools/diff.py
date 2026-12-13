"""explain_diff: summarize a git diff and suggest a commit message."""

import re
import subprocess
import time
from pathlib import Path

from ..chunker import map_reduce, split_text
from ..config import ChunkingConfig
from ..llm import LLM, LLMError
from ..metrics import note
from ..pathguard import PathError, PathGuard

PROMPTS = Path(__file__).parent.parent / "prompts"
EXPLAIN = (PROMPTS / "diff_explain.md").read_text()
CHUNK = (PROMPTS / "diff_chunk.md").read_text()
SAFE_REF = re.compile(r"[A-Za-z0-9_@][A-Za-z0-9._/~^@{}:-]*")
SAFE_GIT = ["git", "-c", "core.fsmonitor=false", "-c", "diff.external=", "--no-pager"]


class GitError(Exception):
    pass


def _excludes(guard: PathGuard) -> list[str]:
    """Git pathspecs that drop secret files and ignored folders from the diff."""
    names = list(guard.cfg.deny_patterns) + list(guard.cfg.ignore)
    specs = []
    for name in names:
        specs.append(f":(exclude,glob,icase)**/{name}")      # a file with this name
        specs.append(f":(exclude,glob,icase)**/{name}/**")   # anything inside a folder with this name
    return specs


def git_diff(repo: Path, ref: str | None, staged: bool, excludes: list[str],
             stat: bool = False) -> str:
    cmd = SAFE_GIT + ["-C", str(repo), "diff", "--no-color", "--no-ext-diff", "--no-textconv"]
    if stat:
        cmd.append("--stat")
    if ref:
        cmd += ["--end-of-options", ref]
    elif staged:
        cmd.append("--staged")
    cmd += ["--", "."] + excludes
    # A list of arguments (no shell=True): nothing in `ref` or the path is ever run as shell code.
    result = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=30)
    if result.returncode != 0:
        raise GitError(result.stderr.strip() or f"git exited with code {result.returncode}")
    return result.stdout


def split_diff(diff: str, max_chars: int, overlap: int) -> list[str]:
    """Pack whole files into chunks; only split a single file's diff if it is too big alone."""
    files = [f for f in re.split(r"(?m)^(?=diff --git )", diff) if f.strip()]
    chunks, current = [], ""
    for f in files:
        if len(f) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(split_text(f, max_chars, overlap))
        elif len(current) + len(f) > max_chars:
            chunks.append(current)
            current = f
        else:
            current += f
    if current:
        chunks.append(current)
    return chunks


def explain_diff(llm: LLM, guard: PathGuard, chunking: ChunkingConfig,
                 repo_path: str, ref: str | None = None, staged: bool = True) -> str:
    start = time.perf_counter()
    if ref is not None and not SAFE_REF.fullmatch(ref):
        return f"Error: {ref!r} doesn't look like a git ref (branch, tag, commit or range like main..HEAD)."
    try:
        repo = guard.check_dir(repo_path)
        excludes = _excludes(guard)
        stat = git_diff(repo, ref, staged, excludes, stat=True)
        diff = git_diff(repo, ref, staged, excludes)
    except PathError as e:
        return f"Error: {e}"
    except GitError as e:
        return f"Error: git failed: {e}"
    except subprocess.TimeoutExpired:
        return "Error: git diff took longer than 30 seconds."

    what = f"changes since {ref}" if ref else ("staged changes" if staged else "unstaged changes")
    if not diff.strip():
        hint = " Nothing is staged; try staged=false for unstaged edits." if staged and not ref else ""
        return f"No {what} in {repo.name}.{hint}"

    chunks = split_diff(diff, chunking.chunk_chars, chunking.overlap_chars)
    note(input_chars=len(diff), chunks=len(chunks))
    prefix = f"Repository: {repo.name}\nShowing: {what}\n"
    try:
        if len(chunks) == 1:
            explanation = llm.chat(EXPLAIN, f"{prefix}\n{diff}")
        else:
            explanation = map_reduce(llm, chunks, CHUNK, EXPLAIN,
                                     user_prefix=prefix, workers=chunking.map_workers)
    except LLMError as e:
        explanation = f"(local model unavailable: {e})"

    seconds = time.perf_counter() - start
    return (f"{what[0].upper()}{what[1:]} in {repo.name}:\n{stat.rstrip()}\n\n{explanation}\n\n"
            f"[source: {len(diff):,} chars of diff in {len(chunks)} chunk(s) → "
            f"{len(stat) + len(explanation):,} chars · {seconds:.1f}s · model {llm.cfg.model}]")