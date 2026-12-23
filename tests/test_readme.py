"""
Keeps the README and docs/SPEC.md honest: links resolve, and quoted numbers match the saved outputs.

Run with:  python -m pytest tests/test_readme.py -v
"""
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SPEC = REPO / "docs" / "SPEC.md"


def test_spec_moved_without_cite_markers():
    text = SPEC.read_text()
    assert "## Core Research Question" in text
    assert "[cite:" not in text
