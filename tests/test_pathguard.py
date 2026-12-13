import pytest

from context_saver.config import SafetyConfig
from context_saver.pathguard import PathError, PathGuard


@pytest.fixture
def setup(tmp_path):
    """An allowed folder with a normal file in it, and a folder outside it."""
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    (allowed / "notes.md").write_text("hello")
    guard = PathGuard(SafetyConfig(allowed_roots=[str(allowed)], max_file_bytes=1000))
    return guard, allowed, outside


def test_reads_normal_file(setup):
    guard, allowed, _ = setup
    assert guard.read(str(allowed / "notes.md")) == "hello"


def test_rejects_relative_path(setup):
    guard, _, _ = setup
    with pytest.raises(PathError, match="absolute"):
        guard.read("notes.md")


def test_rejects_file_outside_roots(setup):
    guard, _, outside = setup
    (outside / "x.txt").write_text("nope")
    with pytest.raises(PathError, match="outside"):
        guard.read(str(outside / "x.txt"))


def test_rejects_dotdot_escape(setup):
    guard, allowed, outside = setup
    (outside / "x.txt").write_text("nope")
    with pytest.raises(PathError, match="outside"):
        guard.read(str(allowed / ".." / "outside" / "x.txt"))


def test_rejects_symlink_escape(setup):
    guard, allowed, outside = setup
    (outside / "secret.txt").write_text("nope")
    (allowed / "link.txt").symlink_to(outside / "secret.txt")
    with pytest.raises(PathError, match="outside"):
        guard.read(str(allowed / "link.txt"))


@pytest.mark.parametrize("name", [".env", ".env.local", "server.pem", "id_rsa", "aws_credentials.json"])
def test_rejects_secret_files(setup, name):
    guard, allowed, _ = setup
    (allowed / name).write_text("SECRET=1")
    with pytest.raises(PathError, match="secret"):
        guard.read(str(allowed / name))


def test_rejects_files_in_ignored_folder(setup):
    guard, allowed, _ = setup
    (allowed / "node_modules").mkdir()
    (allowed / "node_modules" / "a.js").write_text("x")
    with pytest.raises(PathError, match="ignored"):
        guard.read(str(allowed / "node_modules" / "a.js"))


def test_rejects_large_file(setup):
    guard, allowed, _ = setup
    (allowed / "big.txt").write_text("x" * 2000)
    with pytest.raises(PathError, match="limit"):
        guard.read(str(allowed / "big.txt"))


def test_rejects_binary_file(setup):
    guard, allowed, _ = setup
    (allowed / "img.bin").write_bytes(b"PNG\0\0data")
    with pytest.raises(PathError, match="binary"):
        guard.read(str(allowed / "img.bin"))


def test_no_roots_means_nothing_is_readable(tmp_path):
    (tmp_path / "a.txt").write_text("x")
    with pytest.raises(PathError, match="none configured"):
        PathGuard(SafetyConfig()).read(str(tmp_path / "a.txt"))
        

def test_check_dir_accepts_folders_only(setup):
    guard, allowed, _ = setup
    assert guard.check_dir(str(allowed)) == allowed.resolve()
    with pytest.raises(PathError, match="not a folder"):
        guard.check_dir(str(allowed / "notes.md"))