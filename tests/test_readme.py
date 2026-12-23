"""
Keeps the README and docs/SPEC.md honest: links resolve, and quoted numbers match the saved outputs.

Run with:  python -m pytest tests/test_readme.py -v
"""
import json
import re
from pathlib import Path

import numpy as np
import pytest

from src.score_prediction import compute_residual_metrics

REPO = Path(__file__).resolve().parent.parent
SPEC = REPO / "docs" / "SPEC.md"
README = (REPO / "README.md").read_text()
SUMMARY = json.loads((REPO / "outputs/metrics/experiment_summary.json").read_text())
RUNS = ("baseline", "finetuned")
NUMBER = r"[-+]?\d+\.\d+"


def readme_row(label):
    """Return the [baseline, finetuned] cells of the README table row called `label`."""
    rows = [
        [cell.strip() for cell in line.strip().strip("|").split("|")]
        for line in README.splitlines() if line.strip().startswith("|")
    ]
    matches = [row[1:] for row in rows if row[0] == label]
    assert len(matches) == 1, f"expected one README row {label!r}, found {len(matches)}"
    return matches[0]


def load_predictions(run):
    with open(REPO / "outputs" / run / "predictions.jsonl") as f:
        return [json.loads(line) for line in f]


def leading_matrix(raw_text, n):
    """The n×n matrix in the first n lines of the raw output, or None."""
    rows = []
    for line in raw_text.split("\n")[:n]:
        line = line.split("<|")[0].strip()
        if not re.fullmatch(rf"{NUMBER}(\s*,\s*{NUMBER}){{{n - 1}}}", line):
            return None
        rows.append([float(x) for x in line.split(",")])
    return rows if len(rows) == n else None


def relative_error(pred, a):
    gold = np.linalg.inv(np.array(a))
    return np.linalg.norm(np.array(pred) - gold) / np.linalg.norm(gold)


def test_spec_moved_without_cite_markers():
    text = SPEC.read_text()
    assert "## Core Research Question" in text
    assert "[cite:" not in text
    assert "[cite:" not in README


def test_readme_links_resolve():
    links = [t for t in re.findall(r"\]\(([^)]+)\)", README) if "://" not in t]
    assert {"report/report.pdf", "slides/slides.pdf", "docs/SPEC.md"} <= set(links)
    assert [t for t in links if not (REPO / t).exists()] == []


@pytest.mark.parametrize("label, get, fmt", [
    ("Correct, tolerance 0.01", lambda s: s["pass_rate_strict"], "{:.0%}"),
    ("Correct, tolerance 0.05", lambda s: s["pass_rate_medium"], "{:.0%}"),
    ("Correct, tolerance 0.1", lambda s: s["pass_rate_loose"], "{:.0%}"),
    ("Output parsed as an n×n matrix", lambda s: s["is_correct_shape_rate"], "{:.0%}"),
    ("Parsed, 2x2 only (48 matrices)", lambda s: s["by_size"]["2"]["parse_success_rate"], "{:.0%}"),
    ("Parsed, 3x3 only (52 matrices)", lambda s: s["by_size"]["3"]["parse_success_rate"], "{:.0%}"),
    ("Mean `‖AX − I‖`, parsed outputs only", lambda s: s["avg_frobenius_identity_left"], "{:.2f}"),
    ("Mean `‖XA − I‖`, parsed outputs only", lambda s: s["avg_frobenius_identity_right"], "{:.2f}"),
    ("Right shape, wrong numbers", lambda s: s["failure_mode_breakdown"]["counts"]["NUMERICALLY_WRONG"], "{}"),
    ("Repeated-block loop", lambda s: s["failure_mode_breakdown"]["counts"]["REPEATED_BLOCK_LOOP"], "{}"),
    ("Wrong shape or format", lambda s: s["failure_mode_breakdown"]["counts"]["SHAPE_FORMAT"], "{}"),
    ("Correct", lambda s: s["failure_mode_breakdown"]["counts"]["SUCCESS"], "{}"),
])
def test_tables_match_summary(label, get, fmt):
    assert readme_row(label) == [fmt.format(get(SUMMARY[run])) for run in RUNS]


@pytest.mark.parametrize("size", [2, 3])
def test_relative_error_table(size):
    expected = []
    for run in RUNS:
        diags = [r["matrix_diagnostics"] for r in load_predictions(run) if r["matrix_size"] == size]
        errors = [
            relative_error(d["predicted_matrix"], d["prompt_matrix"])
            for d in diags if d["predicted_matrix"] is not None
        ]
        expected.append(f"{np.mean(errors):.2f}")
    assert readme_row(f"{size}x{size}") == expected


def test_finetuned_outputs_never_stop():
    assert {r["inference_diagnostics"]["token_count"] for r in load_predictions("finetuned")} == {4096}
    assert "All 100 fine-tuned outputs ran to 4,096 tokens" in README


def test_answers_lost_in_cleanup():
    """The '35 of the 40' claim, recomputed from the saved raw model outputs."""
    records = load_predictions("finetuned")
    unparsed = [r for r in records if not r["scores"]["parse_success"]]
    recovered = [
        (r, m) for r in unparsed
        if (m := leading_matrix(r["inference_diagnostics"]["raw_text"], r["matrix_size"]))
    ]
    assert (len(recovered), len(unparsed)) == (35, 40)
    assert sum(r["failure_mode"] == "REPEATED_BLOCK_LOOP" for r, _ in recovered) == 22

    residuals = [
        compute_residual_metrics(np.array(m), np.array(r["matrix_diagnostics"]["prompt_matrix"]))["residual_max"]
        for r, m in recovered
    ]
    assert min(residuals) > 0.1  # none would pass even the loose tolerance

    errors_2x2 = [
        relative_error(m, r["matrix_diagnostics"]["prompt_matrix"])
        for r, m in recovered + [(r, r["matrix_diagnostics"]["predicted_matrix"]) for r in records]
        if r["matrix_size"] == 2 and m is not None
    ]
    assert f"{np.mean(errors_2x2):.2f}" == "0.58"
    assert "In 35 of the 40 unparsed outputs" in README
    assert "becomes 0.58 instead of 0.49" in README
