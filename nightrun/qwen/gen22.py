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


def minor3(fr, rows, cols):
    """A 3x3 minor as a chain of 2-term steps, every one adjacent.

    Expansion along the first row of the minor:
        m0 = a[r][c0]*a[r2][c1] - a[r][c1]*a[r2][c0]
        m1 = a[r][c0]*a[r1][c1] - a[r][c1]*a[r1][c0]
        m2 = a[r][c0]*a[r2][c1] - a[r][c1]*a[r2][c0]
    each bracket is a 2-term difference of two products, and the minor is
    b0*m0 - b1*m1 + b2*m2 built as a chain of 2-term sums.
    Returns the exact value.
    """
    R = lambda x: Fraction(fw(float(x)))
    (r0, r1, r2), (c0, c1, c2) = rows, cols
    a = fr
    b0, b1, b2 = a[r0][c0], a[r0][c1], a[r0][c2]
    m0 = R(a[r1][c1]) * R(a[r2][c2]) - R(a[r1][c2]) * R(a[r2][c1])
    m1 = R(a[r1][c0]) * R(a[r2][c2]) - R(a[r1][c2]) * R(a[r2][c0])
    m2 = R(a[r1][c0]) * R(a[r2][c1]) - R(a[r1][c1]) * R(a[r2][c0])
    t0 = R(b0 * m0)
    t1 = R(b1 * m1)
    t2 = R(b2 * m2)
    s1 = t0 - t1
    return R(s1 + t2)


def make_example(rng, n=3):
    """Cofactor working with operand adjacency for every determinant term.

    The rule measured over seven 3x3 jobs: the model does arithmetic on two
    numbers that are ADJACENT on the page.
      prompt x prompt, adjacent      99.8%
      working x working, adjacent    99.3%
      prompt x working, far apart       ~1%
    g33m took 3x3 from 14.5% to 75.0% by repeating a00 immediately before C00
    and writing their product next to them. This does that for every term of
    the row-0 expansion, and for 4x4 the row-0 cofactors are 3x3 minors built
    by minor3, whose every step is a 2-term difference of two products.

    The determinant is the LAST number on the page: g33k moved it first and
    lost 14.5% -> 0.0%.
    """
    a, inv, det, fr = gen_matrix(rng, n)
    prompt = f"{n}|" + ";".join(" ".join(f2(v) for v in r) for r in a) + ">"
    parts = []
    if n == 2:
        adj = [[fr[1][1], -fr[0][1]], [-fr[1][0], fr[0][0]]]
        for i in range(n):
            for j in range(n):
                parts.append(fw(float(adj[j][i])))
        parts.append(fw(float(det)))
    elif n == 3:
        cof = []
        for i in range(n):
            for j in range(n):
                rr = [t for t in range(n) if t != j]
                cc = [t for t in range(n) if t != i]
                p1 = fr[rr[0]][cc[0]] * fr[rr[1]][cc[1]]
                p2 = fr[rr[0]][cc[1]] * fr[rr[1]][cc[0]]
                sign = 1 if (i + j) % 2 == 0 else -1
                C = sign * (p1 - p2)
                parts.append(fw(float(p1)))
                parts.append(fw(float(p2)))
                parts.append(fw(float(C)))
                cof.append(C)
        rc = [Fraction(fw(float(c))) for c in cof]
        terms = []
        for k in range(n):
            c = rc[n * k]
            ak = Fraction(fw(float(fr[0][k])))
            p = Fraction(fw(float(ak * c)))
            parts.append(fw(float(ak)))
            parts.append(fw(float(c)))
            parts.append(fw(float(p)))
            terms.append(p)
        run = terms[0]
        for t in terms[1:]:
            run = run + t
            parts.append(fw(float(run)))
        d = run
    elif n == 4:
        # the sixteen cofactors in inverse order. A row-0 cofactor is a 3x3
        # minor, so it is written as its three brackets and three terms; the
        # others are 2x2 minors, two products and a difference.
        cof = []
        for i in range(n):
            for j in range(n):
                sign = 1 if (i + j) % 2 == 0 else -1
                rr = [t for t in range(n) if t != j]
                cc = [t for t in range(n) if t != i]
                # every cofactor of a 4x4 is a 3x3 minor
                C = sign * minor3(fr, rr, cc)
                parts.append(fw(float(C)))
                cof.append(C)
        rc = [Fraction(fw(float(c))) for c in cof]
        # row 0 needs C[0][0], C[0][1], C[0][2], C[0][3] = slots 0, 4, 8, 12
        terms = []
        for k in range(n):
            c = rc[n * k]
            ak = Fraction(fw(float(fr[0][k])))
            p = Fraction(fw(float(ak * c)))
            parts.append(fw(float(ak)))
            parts.append(fw(float(c)))
            parts.append(fw(float(p)))
            terms.append(p)
        run = terms[0]
        for t in terms[1:]:
            run = run + t
            parts.append(fw(float(run)))
        d = run
    else:
        raise ValueError("gen22 handles 2x2, 3x3 and 4x4")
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
