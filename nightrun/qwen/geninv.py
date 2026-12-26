#!/usr/bin/env python3
"""Matrix inversion training data for sizes 2, 3, 4.

The model writes left to right and cannot go back, so every number it needs
later must already be on the page. Each size has a fixed working layout:

  2x2:  a*d  b*c  det            = inverse
  3x3:  9 cofactors (row-major)  det = inverse
  4x4:  16 cofactors (row-major) det = inverse

Cofactor C[i][j] is the signed determinant of A with row i and column j
removed. The inverse is adj(A)/det with adj = transpose of the cofactor
matrix, so inv[i][j] = C[j][i]/det. Verified exact against fmt.inverse.
"""
import json
import random
import os
import sys
import argparse
from fractions import Fraction

sys.path.insert(0, os.path.expanduser("~/practice"))
import fmt

WORKING_SIZES = {2: 3, 3: 10, 4: 17}   # numbers written before the '='


def fmt2(x):
    s = f"{x:.2f}"
    return "0.00" if s == "-0.00" else s


def fmt4(x):
    s = f"{x:.4f}"
    return "0.0000" if s == "-0.0000" else s


def det_exact(m):
    """Exact determinant of a square Fraction matrix."""
    n = len(m)
    if n == 1:
        return m[0][0]
    if n == 2:
        return m[0][0] * m[1][1] - m[0][1] * m[1][0]
    tot = Fraction(0)
    for j in range(n):
        sub = [[m[r][c] for c in range(n) if c != j] for r in range(1, n)]
        tot += ((-1) ** j) * m[0][j] * det_exact(sub)
    return tot


def cof_matrix(a):
    """n x n matrix of cofactors, row-major."""
    n = len(a)
    return [[det_exact([[a[r][c] for c in range(n) if c != j]
                        for r in range(n) if r != i])
             * (1 if (i + j) % 2 == 0 else -1)
             for j in range(n)] for i in range(n)]


def gen_matrix(rng, n):
    """Random n x n obeying the spec: entries multiples of 0.01 in [-1,1],
    |det| >= 0.05, and |A|*|A^-1| <= 50."""
    while True:
        a = [[round(rng.uniform(-1, 1), 2) for _ in range(n)] for _ in range(n)]
        fr = [[Fraction(v) for v in r] for r in a]
        inv, det = fmt.inverse(fr)
        if inv is None or abs(det) < Fraction(1, 20):
            continue
        nA = sum(float(v) ** 2 for r in a for v in r) ** 0.5
        nX = sum(float(v) ** 2 for r in inv for v in r) ** 0.5
        if nA * nX > 50:
            continue
        return a, inv, det


def make_example(rng, n):
    a, inv, det = gen_matrix(rng, n)
    prompt = f"{n}|" + ";".join(" ".join(fmt2(v) for v in r) for r in a) + ">"
    nums = []
    if n == 2:
        nums = [a[0][0] * a[1][1], a[0][1] * a[1][0], det]
    else:
        C = cof_matrix([[Fraction(v) for v in r] for r in a])
        nums = [C[i][j] for i in range(n) for j in range(n)]
        nums.append(det)
    working = " ".join(fmt4(float(v)) for v in nums)
    answer = (f"{working}="
              + ";".join(" ".join(fmt4(float(v)) for v in r) for r in inv))
    return {"prompt": prompt, "answer": answer}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=50000)
    p.add_argument("--size", type=int, default=2, choices=(2, 3, 4))
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", type=str, required=True)
    args = p.parse_args()
    out_path = os.path.expanduser(args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    rng = random.Random(args.seed)
    with open(out_path, "w") as f:
        for _ in range(args.n):
            f.write(json.dumps(make_example(rng, args.size)) + "\n")
    print(f"Wrote {args.n} rows of size {args.size} to {out_path}")


if __name__ == "__main__":
    main()
