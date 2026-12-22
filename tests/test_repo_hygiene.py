"""
Guards against committing build output and caches.

Run with:  python -m pytest tests/test_repo_hygiene.py -v
"""
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent

BUILD_SUFFIXES = (
    ".aux", ".log", ".fls", ".fdb_latexmk", ".synctex.gz",
    ".out", ".toc", ".nav", ".snm", ".vrb", ".pyc",
)


def _git(*args):
    try:
        return subprocess.run(
            ["git", *args], cwd=REPO, capture_output=True, text=True, check=True
        ).stdout.splitlines()
    except (FileNotFoundError, subprocess.CalledProcessError):
        pytest.skip("not inside a git checkout")


def test_no_build_output_or_caches_tracked():
    bad = [
        f for f in _git("ls-files")
        if f.endswith(BUILD_SUFFIXES) or "__pycache__/" in f
    ]
    assert bad == []


@pytest.mark.parametrize("path", [
    "report/report.aux", "slides/slides.vrb", "report/report.synctex.gz",
    "src/__pycache__/x.cpython-312.pyc", "tests/__pycache__/y.pyc",
])
def test_build_output_is_ignored(path):
    assert _git("check-ignore", "--no-index", path) == [path]


@pytest.mark.parametrize("path", [
    "report/report.pdf", "slides/slides.pdf",
    "report/report.tex", "slides/slides.tex",
])
def test_sources_and_pdfs_still_tracked(path):
    assert _git("ls-files", path) == [path]
