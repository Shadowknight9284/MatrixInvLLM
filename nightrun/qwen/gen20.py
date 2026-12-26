#!/usr/bin/env python3
"""g33d's cofactor working plus a 2-term-sum determinant, in 3-decimal working.

Measured facts this format is built from (PROGRESS.md, jobs g33a-g33f):

  2-number product            3599/3600   WORKS   (g33d, per-slot)
  2-term difference           1787/1800   WORKS   (g33d cofactors)
  copying                     200/200     WORKS
  division by a number on the page         WORKS   (g33b)
  3-term sum (the det)          0/200     FAILS   (g33d)
  matrix-vector product         5/400     FAILS   (g33f)

And the decisive one: on g33d the model's FINAL ANSWER was a consistent
scaling of its OWN cofactors on 175/199 rows, and the scale it used was its
own written det (median ratio 0.9994). So the division step works and the
cofactors work; the determinant value is the single broken link. Fix that and
the answer follows.

g33d wrote det = a00*C00 + a01*C01 + a02*C02, a THREE-term sum, last on the
page, and got 0/200. Here the same det is built from two 2-term sums:

    t1   = a01*C01      product of two numbers on the page
    t2   = a02*C02      product of two numbers on the page
    rest = t1 + t2      a 2-term sum
    det  = a00*C00 + rest   a 2-term sum

Every step is two numbers side by side. Nothing is held back.

The working uses 3 decimals instead of g33d's 4. That is 31 numbers x 1 char
= ~31 fewer characters per row, which is ~9% more steps, and the cofactors are
still exact enough: the answer is the cofactor divided by the det, and a 1e-3
error on a cofactor of size ~0.1 is 1% relative.
"""
import random
import os
import sys
from fractions import Fraction

sys.path.insert(0, os.path.expanduser("~/practice"))
import fmt

WD = 3   # decimals in the working; the answer is always 4


def f2(x):
    s = f"{x:.2f}"
    return "0.00" if s == "-0.00" else s


def fw(x):
    s = f"{float(x):.{WD}f}"
    neg = "-" + "0." + "0" * WD
    return ("0." + "0" * WD) if s == neg else s


def f4(x):
    s = f"{x:.4f}"
    return "0.0000" if s == "-0.0000" else s


def gen_matrix(rng, n):
    while True:
        a = [[round(rng.uniform(-1, 1), 2) for _ in range(n)] for _ in range(n)]
        fr = [[Fraction(f2(v)) for v in r] for r in a]
        inv, det = fmt.inverse(fr)
        if inv is None or abs(det) < Fraction(1, 20):
            continue
        nA = sum(float(v) ** 2 for r in a for v in r) ** 0.5
        nX = sum(float(v) ** 2 for r in inv for v in r) ** 0.5
        if nA * nX > 50:
            continue
        return a, inv, det, fr


def make_example(rng, n=3):
    a, inv, det, fr = gen_matrix(rng, n)
    prompt = f"{n}|" + ";".join(" ".join(f2(v) for v in r) for r in a) + ">"
    parts = []
    if n == 3:
        cof = []
        # the nine cofactors in the order the inverse is written; each is its
        # two products and their signed difference. Every step is two numbers.
        for i in range(3):
            for j in range(3):
                rr = [t for t in range(3) if t != j]
                cc = [t for t in range(3) if t != i]
                p1 = fr[rr[0]][cc[0]] * fr[rr[1]][cc[1]]
                p2 = fr[rr[0]][cc[1]] * fr[rr[1]][cc[0]]
                sign = 1 if (i + j) % 2 == 0 else -1
                C = sign * (p1 - p2)
                parts.append(fw(float(p1)))
                parts.append(fw(float(p2)))
                parts.append(fw(float(C)))
                cof.append(C)
        # The determinant, as two 2-term sums. The det expands along ROW 0, so
        # it needs C[0][0], C[0][1], C[0][2]. The working stores cofactors in
        # INVERSE order (slot k = 3*i + j holds C[j][i]), so those are slots
        # 0, 3 and 6. Every step is computed from the ROUNDED values already
        # printed, so the numbers on the page really do add up to the next one.
        rc = [Fraction(fw(float(c))) for c in cof]
        c00, c01, c02 = rc[0], rc[3], rc[6]
        t1 = Fraction(fw(float(fr[0][1] * c01)))
        t2 = Fraction(fw(float(fr[0][2] * c02)))
        rest = t1 + t2
        # g33i measured that the det error IS the a00*C00 product error: the
        # model multiplies two prompt numbers at 99.8% and two working numbers
        # fine, but not a prompt number by a working number. So a00 is written
        # again immediately before C00 and the product next to them, making
        # every operand of the failing product adjacent.
        p00 = Fraction(fw(float(fr[0][0] * c00)))
        d = rest + p00
        parts.append(fw(float(fr[0][0])))
        parts.append(fw(float(c00)))
        parts.append(fw(float(p00)))
        parts.append(fw(float(t1)))
        parts.append(fw(float(t2)))
        parts.append(fw(float(rest)))
        parts.append(fw(float(d)))
    else:
        adj = [[fr[1][1], -fr[0][1]], [-fr[1][0], fr[0][0]]]
        for i in range(2):
            for j in range(2):
                parts.append(fw(float(adj[j][i])))
        parts.append(fw(float(det)))
    working = " ".join(parts)
    answer = working + "=" + ";".join(" ".join(f4(v) for v in r) for r in inv)
    return {"prompt": prompt, "answer": answer}


if __name__ == "__main__":
    import argparse, json
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--count", type=int, default=20000)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    out = os.path.expanduser(args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    rng = random.Random(args.seed)
    with open(out, "w") as f:
        for _ in range(args.count):
            f.write(json.dumps(make_example(rng, args.n)) + "\n")
    print(f"Wrote {args.count} rows of {args.n}x{args.n} to {out}")
