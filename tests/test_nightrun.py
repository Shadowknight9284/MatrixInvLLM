"""
Keeps nightrun/README.md honest: its tables must match nightrun/results.json.

Run with:  python -m pytest tests/test_nightrun.py -v
"""
import json
import re
from pathlib import Path

NIGHT = Path(__file__).resolve().parent.parent / "nightrun"
README = (NIGHT / "README.md").read_text()
R = json.loads((NIGHT / "results.json").read_text())
ROWS = [[c.strip() for c in line.strip("|").split("|")] for line in README.splitlines() if line.startswith("|")]


def test_final_table_and_score():
    top = {"2": 20, "3": 40, "4": 40}
    for n in "234":
        row = next(r for r in ROWS if r[0] == f"{n}x{n}")
        assert row[1:] == [f"{R['untrained_right'][n] / 1000:.1%}", f"{R['hidden_right'][n] / 1000:.1%}",
                           f"{R['points'][n]} / {top[n]}"]
    assert R["score"] == sum(R["points"].values())
    assert f"**Score: {R['score']} / 100.**" in README


def test_job_table():
    names = [j["job"] for j in R["jobs"]]
    assert [r[1] for r in ROWS if len(r) > 1 and r[1] in names] == names
    for j in R["jobs"]:
        row = next(r for r in ROWS if len(r) > 1 and r[1] == j["job"])
        pct = [f"{j['right_of_200'][n] / 200:.1%}" if n in j["right_of_200"] else "-" for n in "23"]
        # "yes" when the working is exactly a*d, b*c and the determinant
        work = j["sample_2x2_answer"].split("=")[0].split(" ")
        products = len(work) == 3 and abs(float(work[0]) - float(work[1]) - float(work[2])) < 2e-4
        assert row == [f"{j['hour']:.2f}", j["job"], f"{j['train_minutes']:g}", *pct, "yes" if products else "no"]


def test_links_resolve():
    assert all((NIGHT / t).exists() for t in re.findall(r"\]\(([^)]+)\)", README))
