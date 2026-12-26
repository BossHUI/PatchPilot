"""Pin a task to one revision and give each test run its own checkout."""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from ..utils.git_utils import GitUtils

SAMPLE = Path(__file__).resolve().parents[3] / "tests/fixtures/sample_repo"


def git(root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(root), *args], capture_output=True, encoding="utf-8",
        errors="replace", check=True,
    )
    return result.stdout.strip()


def editable(root: Path, name: str) -> bool:
    # Validate model paths before reading any original contents or building headers.
    parts = name.replace("\\", "/").split("/")
    if any(ord(c) < 32 or c == ":" for c in name):
        return False
    for part in parts:
        lower = part.casefold()
        if (not part or part in (".", "..") or part.endswith((" ", "."))
                or lower in {".git", "test", "tests", "testing", "conftest.py",
                             "pytest.ini", "pyproject.toml", "setup.cfg", "tox.ini"}
                or lower.startswith("test_") or lower.endswith("_test.py")):
            return False
    path = root.joinpath(*parts)
    try:
        return path.is_file() and path.resolve(strict=True) == path and not path.is_symlink()
    except (OSError, RuntimeError, ValueError):
        return False


class Workspace:
    def __init__(self, source: Path, base: Path):
        self.source = source
        self.base = base
        self.sample = source == SAMPLE and not (source / ".git").exists()
        base.mkdir()
        if self.sample:
            shutil.copytree(source, base, dirs_exist_ok=True, symlinks=True,
                            ignore=shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache"))
        else:
            try:
                top = Path(git(source, "rev-parse", "--show-toplevel")).resolve()
                self.head = git(source, "rev-parse", "--verify", "HEAD")
            except subprocess.CalledProcessError as exc:
                raise ValueError("Expected a Git repository with a committed HEAD") from exc
            if top != source:
                raise ValueError(f"Use the Git repository root: {top}")
            self.clean = not git(source, "status", "--porcelain")
            if not self.clean:
                logging.warning("Evaluating committed HEAD only. Local changes excluded.")
            tree = git(source, "ls-tree", "-r", self.head)
            if any(entry.startswith(("120000 ", "160000 ")) for entry in tree.splitlines()):
                raise ValueError("Linked paths and submodules unsupported")
            # A private index reads only the pinned tree, including on Windows.
            env = dict(os.environ, GIT_INDEX_FILE=str(base.parent / "index"))
            for args in (["read-tree", self.head],
                         ["checkout-index", "--all", "--prefix=" + base.as_posix() + "/"]):
                subprocess.run(["git", "-C", str(source), *args], env=env,
                               check=True, capture_output=True)
        self._check_links()
        git(base, "init", "-q")
        git(base, "add", "-f", ".")
        git(base, "-c", "user.name=PatchPilot", "-c", "user.email=task@localhost",
            "commit", "-qm", "Sample baseline" if self.sample else self.head)

    def _check_links(self):
        for directory, dirs, files in os.walk(self.base):
            for name in dirs + files:
                path = Path(directory) / name
                if path.is_symlink() or path.resolve() != path:
                    raise ValueError(f"Linked paths unsupported: {path.relative_to(self.base)}")

    @contextmanager
    def checkout(self):
        with TemporaryDirectory(dir=self.base.parent) as tmp:
            root = Path(tmp)
            shutil.copytree(self.base, root, dirs_exist_ok=True)
            yield root

    def deliver(self, diff: str) -> str:
        if self.sample:
            return "Sample evaluated in isolation. Export the patch with --save-patch."
        if not self.clean or git(self.source, "rev-parse", "HEAD") != self.head:
            return "Original workspace dirty or HEAD changed. Export the patch."
        repo = GitUtils(self.source)
        if not repo.ensure_clean() or not repo.apply_patch(diff, check_only=True):
            return "Workspace changed or git apply --check failed. Export the patch."
        if not repo.apply_patch(diff):
            return "git apply failed. Export the patch."
        return ""
