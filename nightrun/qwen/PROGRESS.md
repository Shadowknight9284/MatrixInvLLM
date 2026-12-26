# PROGRESS

## Task
Teach Qwen2.5-1.5B (LoRA, fixed trainer) to invert matrices as text.
Graded: |AX-I| and |XA-I| (Frobenius) both < 0.05, on 1000 hidden matrices per size.
Stages: 1 = 2x2 (unlocked), 2 = 3x3, 3 = 4x4.

## Key facts learned
- `~/practice/check_job.py` validates prompts with regex `([2-4])\|((?:-?[01]\.\d\d[ ;])*-?[01]\.\d\d)>`
  so entries must be in [-1,1] with 2 decimals and no "-0.00".
- Final answer (after last `=`) must be n rows of n numbers with 4 decimals,
  and must be within 0.01 Frobenius error of the truth (stricter than the 0.05 grade).
- `~/practice/fmt.py` has an exact `inverse()` using Fractions - useful reference.

## Jobs

### inv2x2a (first job)
- Data: 120,000 rows of 2x2 only, seed 1.
- Working format: `a*d b*c det=` then the 4-entry inverse.
  Example: `0.1053 -0.6298 0.7351=-0.1768 1.2787;-0.9114 -1.1019`
- Settings: 12 min, lr 3e-4, rank 32, batch 64, from scratch.
- Tests: `tests/test_gen2x2.py` re-derives every row with exact Fractions and
  checks A*X=I, X*A=I, spec filters, format. Worst |AX-I| over 3000 samples: 0.00013.
- Score: **2x2 99.5% (199/200) - PASS** (pass mark 90%). Stage 2 (3x3) unlocked.
- Conclusion: the `a*d b*c det=` working works well on the first try. The single
  miss was a near-miss (error 0.129 vs limit 0.05), not a format failure.

### g33a (3x3, minors format)
- Data: 20,000 rows of 3x3 + 4,000 of 2x2 (2x2 kept so the model does not forget).
- Working format `minors`: for each of the 9 cofactors write the two 2x2
  products, then the signed difference, then det. ~286 chars/row, still fast tier.
  Example: `0.0081 -0.0580 0.0661 0.3969 ... -0.4919=inverse`
- Settings: 25 min, lr 3e-4, rank 32, batch 64, from scratch.
- **Key lesson on trainer budget**: inv2x2a had 120k rows but reported "47,104
  examples in 736 steps" - the trainer runs for the allotted minutes and stops.
  Extra rows are wasted. Budget = minutes*60*4500 chars.
- Score: **3x3 0.0% (0/200), 2x2 fell back to 61.0%**. FAIL.
- **THE key diagnosis of this project** (from ~/results/g33a/practice.jsonl):
  the model got the WORKING right on 169/200 rows -- 2x2 products 100%,
  cofactors 98% -- and still wrote the WRONG inverse on all 169 of them.
  So arithmetic was never the bottleneck. The bottleneck was the last step:
  holding nine cofactors in mind, transposing them (inv[i][j] = C[j][i]) and
  dividing by det. The model cannot hold and rearrange a list of numbers.
- Also: 4,000 2x2 rows in a 3x3-heavy job was not enough to hold 2x2.

### g33b (3x3, interleaved format)
- Fix: never make the model hold anything back. det first, then for each
  inverse entry IN THE ORDER IT IS WRITTEN, write its cofactor and quotient:
    D=-0.4919 C=0.0661 i=-0.1344 C=0.8663 i=-1.7613 ...
  Cofactors are emitted in inverse order (C[j][i] for inv[i][j], row-major),
  verified exact on 1,752 matrices. The final answer is a copy of the i's.
- Data: 20,000 3x3 + 4,000 2x2, 25 min, lr 3e-4, rank 32.
- Score: PENDING

## Bordering method (verified, not yet used)
If A = [[B, u],[v^T, d]] with B the n x n corner and B^-1 known, then with
  w = B^-1 u,  y = v^T B^-1,  s = d - v^T w  (the Schur complement, a scalar)
  inv(A) = [[B^-1 + w y^T/s, -w/s], [-y^T/s, 1/s]]
Tested exactly against fmt.inverse on 500 random 3x3 corners: worst deviation
3.7e-9, which is float noise from my own float() conversions, not a formula
error. Derivation: from Bq + ut = 0 get q = -t w; from v^T P + d r^T = 0 get
r^T = -y^T/s; then v^T q + d t = 1 gives t = 1/s.
Note: my first two attempts were wrong and the tests caught both. Also beware
testing exact `==` on floats -- use a tolerance or compare Fractions.

## SESSION 2 DIAGNOSIS (the important one)

Read ~/results/g33b/practice.jsonl (200 3x3 + 200 2x2). Numbers:

- 3x3: the model writes a perfectly well-formed answer. The final block is a
  byte-exact copy of its own `i=` values on 200/200 rows. So the "copy the
  quotients" step is SOLVED.
- 3x3: det is right on 2/200 (median |D-det| = 0.27). Cofactors: 0 rows with
  all 9 right, histogram {0:63, 1:68, 2:35, 3:22, 4:11}.
- 3x3 BUT: on 161/200 rows every quotient equals its OWN cofactor / its OWN
  det. The division is learned. The arithmetic is not.
- 2x2 (same job, same model): det right on 171/200, final right on 141/200.

So the difference between working and failing is not the layout, it is the
LENGTH OF THE ARITHMETIC CHAIN:
  2x2 = 3 computed numbers -> works
  3x3 = 19 computed numbers -> total garbage
Each of the 19 is a 3-term product-sum that depends on the previous ones, and
the model cannot do that. Adding more scaffolding around bad arithmetic only
scaffolds bad arithmetic.

### New approach: Gauss-Jordan with the inverse carried in the working
One pivot step at a time, and the partial inverse is written down as it is
built, so the model never holds anything back and never rearranges anything:

  R0  a00 a01 a02 | 1 0 0
  R1  a10 a11 a12 | 0 1 0
  R2  a20 a21 a22 | 0 0 1
  R1-R1*a10/a00 ... | ...      (one multiply, one subtract, per row)
  ...
  R0 R1 R2 | inv       <- the last thing written IS the answer

Every step is a single product and a single difference over numbers already on
the page. No determinant, no cofactors, no transpose, no division at the end.
It also carries straight over to 4x4, which the cofactor method does not.

### g33c (3x3, Gauss-Jordan with the inverse carried in the working)
- gen7.py. Every step is ONE product and ONE difference over numbers already
  on the page. Normalizing the pivot row makes the division the step itself.
  No determinant, no cofactors, no transpose, no division at the end.
- The answer is a straight read-down of the last 3 lines of the working, which
  are emitted in answer order. Verified 500/500 that the answer equals those
  lines exactly.
- MEASURED, and this is the reason the format is this shape:
  * the chain must be printed at 4 decimals on the matrix side. At 3 decimals
    the rounded answer drifts to 0.013 and the checker (which wants the final
    answer within 0.01 of truth) rejects 8 rows in 800. At 4 decimals the
    worst is 0.0016 over 800 rows.
  * every pivot the chain divides by must stay above 0.15 in size. A tiny
    pivot divides the inverse up and the rounding drifts past the grade.
    Measured worst error 0.018 with that filter, 0 of 1500 over 0.05.
- Rows are ~850 chars, so a 25 min job covers ~8,900 rows. Data: 7,000 3x3 +
  1,400 2x2 (83% on the working size).
- tests/test_gen7.py: 7 tests, all pass. Re-derives the chain with a separate
  implementation, checks the printed chain ends at the identity, checks the
  spec filters, and checks 2x2 still works.
- Score: PENDING

## 4x4 note (stage 3, not unlocked yet)
gen7 already produces correct 4x4 rows (worst error 0.0027 over 300 rows) but
they are ~1,720 chars, close to the 2,000 limit and in the slow tier. If stage
3 opens, the working must be shortened before it is worth training on.

### g33c SCORE: 3x3 0.0% (0/200), 2x2 12.5% (25/200). FAIL. But it is the most
### informative job so far, and the reason is a TRAINER FACT, not a format one.

The report says: "Trained on 6,400 examples in 100 steps".
inv2x2a (which PASSED 2x2 at 99.5%) was: "47,104 examples in 736 steps".

  job      minutes  chars/row  examples  steps
  inv2x2a  12       76         47,104    736
  g33c     26.5     847        6,400     100

So the trainer is limited by STEPS, and long rows destroy the step count.
847-char rows bought 100 steps; 76-char rows bought 736. My "4,500 chars/s"
budget was the wrong currency. STEPS ARE THE CURRENCY.

What the model DID learn (from ~/results/g33c/practice.jsonl):
- the format: 200/200 rows reproduce the 15-line shape with R labels and '|'
- the copy step: 190/200 rows have an answer equal to their own last 3 lines
- the FIRST pivot step (R0 / R0[0]): 188/199 correct, median error 0.0000
- lines 0,1,2 (copying the prompt): 100%
- lines 9,10,11 (the final rows): 98-99% -- but these are copies of lines
  that were already wrong, so they are self-consistent, not correct
- lines 4..8 (the eliminations): 4-8%. THE MODEL NEVER LEARNED THE STEP.
  It writes line 4 as a near-copy of the original line 1 (0.4803 where the
  answer was 0.5079) instead of subtracting.

So the arithmetic is not impossible -- the first step was perfect -- it is
that 100 steps is nowhere near enough to learn it.

### NEXT: short rows, many steps
The elimination step must be taught. To do that I need the row count back up.
Options, in order of how little they change:
  1. Cut the working to the shortest thing that still shows the step.
  2. Accept a lower-precision working to shorten the numbers.
  3. Train on 2x2 AND 3x3 with short rows so both get steps.

### THE ARITHMETIC INVENTORY (what the model can and cannot do, measured)

CAN:
- copy the prompt into the working: g33c lines 0-2, 100%
- divide two numbers that are both already on the page:
  g33b, 161/200 rows had every quotient equal to its own cofactor / its own det
- normalize a row by its own pivot: g33c line 3, 188/199 correct

CANNOT:
- a 3-term product-sum (a cofactor), in ANY layout:
  g33a (products written out): 0-2 of 9 cofactors right per row
  g33b (products not written): 0-4 of 9 right per row
- a subtraction that combines two different rows:
  g33c lines 4-8, 4-8% correct

So EVERY failure is the same failure: combining numbers from two places.
The one thing it does reliably is divide by something already written down.

### THE FORMAT THAT FOLLOWS FROM THIS
Every step must be: take one number already on the page, divide, subtract
from one number already on the page. Nothing to look up, nothing to hold.
Gauss-Jordan is the right shape for that, but the chain must be SHORT
enough to buy steps, and the model must see each step written out.

### STEP BUDGET (measured, this is the currency)
steps ~= minutes * 4700 / (64 * chars_per_row)
  120 chars -> 918 steps      300 chars -> 367 steps
  200 chars -> 551 steps      847 chars -> 130 steps (g33c got 100)
inv2x2a needed 736 steps to learn 2x2.

### g33d (3x3, products written out) -- PENDING
gen10.py, 301-char rows, ~439 predicted steps (vs g33c's 100).
Purpose: g33a and g33b NEVER wrote the products down, so there is no
measurement anywhere of whether the model can multiply two numbers. This
format writes all 18 products, so the report will say.

### g33f (3x3, bordering) -- READY, the main candidate
gen11.py. Bordering builds the 3x3 inverse from its 2x2 corner:
    w = B^-1 u,  y = v^T B^-1,  s = d - v^T w
    inv(A) = [[B^-1 + w y^T/s, -w/s], [-y^T/s, 1/s]]
Verified EXACT against fmt.inverse on 2,945 random matrices, zero deviation.

Why this is the best candidate:
- EVERY SUM IS 2-TERM. The measured failure is the 3-term product-sum
  (g33a 0-2/9, g33b 0-4/9). Bordering has none.
- 174-char rows -> ~803 predicted steps in 30 min. inv2x2a needed 736 steps
  to teach 2x2 and PASSED at 99.5%. This is the first 3x3 format that buys
  as many steps as the job that worked.
- tests/test_gen11.py: 6 tests, all pass, re-deriving the formula exactly.

### Step budget, restated (the currency of this project)
steps ~= minutes * 4700 / (64 * chars_per_row)
  inv2x2a  76 chars -> 736 steps -> 2x2 PASSED 99.5%
  g33b    298 chars -> ~367 steps -> 3x3 0%
  g33c    847 chars -> 100 steps -> 3x3 0%
  g33f    174 chars -> ~803 steps -> PENDING

### g33d SCORE: 3x3 1.0% (2/200) -- BEST SO FAR (was 0.0%). 2x2 8.0%.
### 464 steps, 29,696 examples, 30.4 min.

THE MISSING MEASUREMENT, finally:
  18 PRODUCTS correct : 199/200   <-- the model CAN multiply two numbers
  9 cofactors correct : 189/200   <-- 2-term differences work
  det correct         :   2/200   <-- the ONE 3-term sum, and it fails
  final answer correct:   0/200

So with ~464 steps the model does 2-TERM arithmetic reliably. The determinant
is written as a00*C00 + a01*C01 + a02*C02, a THREE-term sum, and it is the
only thing in the format that still fails. It is also the LAST number written,
so it has no help from anything after it.

This confirms the inventory: 2-term works, 3-term does not.

### g33f (bordering) removes exactly that
  s = d - v^T w   is 2-term (d minus a 2-term product-sum)
  there is no separate determinant at all; 1/s is the corner entry of the
  inverse, so the division the model is good at produces the answer directly.
  174-char rows -> ~803 predicted steps, more than the 736 that made 2x2 pass.

### g33f SCORE: 3x3 0.0%, 2x2 97.5% (PASS). 836 steps, 53,504 examples.
### Bordering FAILED, and it failed informatively.

Per-field accuracy on the 12-number working (the model wrote 8):
  ad      : 200/200 = 100.0%   a 2-number product
  bc      : 200/200 = 100.0%   a 2-number product
  detB    : 199/200 =  99.5%   a 2-term difference
  w       :  22/400 =   5.5%   a matrix-vector product
  y       :  19/400 =   4.8%   a matrix-vector product
  s       :   4/200 =   2.0%   d minus a product-sum

So the model is PERFECT at products and 2-term differences, and cannot do a
matrix-vector product AT ALL, even with 836 steps. It is not copying either
(w[0] equals neither u[0] nor Bi[0][0] on any row).

### THE COMPLETE ARITHMETIC PICTURE (four jobs, all measured)
  2-number product            199/200, 200/200   WORKS
  2-term difference           189/200, 199/200   WORKS
  division by a number on the page  161/200      WORKS
  copying                     200/200            WORKS
  3-term sum (the det)          2/200            FAILS
  matrix-vector product         5/400            FAILS
  cross-row elimination         4-8%             FAILS

The rule: the model can do arithmetic on TWO numbers it can see side by side.
Anything that needs a sum of three products, or a product of two ROWS, fails.

### WHAT THIS MEANS FOR THE NEXT JOB
Bordering is out. Gauss-Jordan is out (cross-row). The cofactor method is the
only one whose steps are all 2-number, and g33d showed it works: products
199/200, cofactors 189/200. Its ONLY failure was the determinant, a 3-term
sum written as the LAST number.

So the next job must keep the g33d working but remove the 3-term det.
The det can be built from 2-term pieces:
  det = a00*C00 + (a01*C01 + a02*C02)
write the inner sum first, then the outer one. Each is a 2-term sum of
numbers already on the page.

### gen12 (3x3, cofactor working with a 2-term-sum determinant) -- BUILT, TESTS PASSING
The plan that follows from the four-job arithmetic inventory.

g33d proved the cofactor working works: products 199/200, cofactors 189/200.
Its ONLY failure was the determinant, a 3-term sum written last. gen12 keeps
that working and rebuilds the det out of 2-term sums:

    t1 = a01*C01        product of two numbers on the page
    t2 = a02*C02        product of two numbers on the page
    rest = t1 + t2      2-term sum
    det = a00*C00 + rest  2-term sum

TWO BUGS FOUND AND FIXED, both by tests, both would have shipped:
1. The generator computed rest and det from the EXACT cofactors but printed
   the ROUNDED ones, so the numbers on the page did not add up. Now every
   step is computed from the rounded values already printed.
2. The det expanded along row 0 needs C[0][0], C[0][1], C[0][2], but the
   working stores cofactors in INVERSE order (slot k = 3*i + j holds C[j][i]),
   so those are slots 0, 3 and 6 -- not 0, 1 and 2. Using 0,1,2 gave a det
   off by up to 2.9. Now the printed det is within 0.000138 of the truth on
   500 matrices, and the printed rest equals t1+t2 on 500/500.

Rows are ~355 chars -> ~372 predicted steps in 30 min. That is FEWER steps
than g33d's 464, which is a risk: g33d needed 464 and only got the products
right. If this job scores worse than g33d's 1.0%, the cause may be the step
count, not the format.

### SCORES SO FAR (real, from the loop)
  2x2: best 99.5% (inv2x2a, 736 steps). PASSED.
  3x3: best 1.0% (g33d, 464 steps). Everything else 0.0%.

### JOBS READY TO SUBMIT
  ~/jobs/g33g  gen11 with the corner inverse written out, ~693 steps
  ~/jobs/g33h  gen11 SHOW_Q (the 9 entries in the working), ~532 steps
Both are bordering-based, and bordering FAILED (matrix-vector product 5/400),
so do NOT submit these. gen12 is the candidate.

---

## SESSION 3 (120 min left at start)

### THE DECISIVE MEASUREMENT, from ~/results/g33d/practice.jsonl
I re-analysed the g33d output field by field. The working has 28 numbers:
9 cofactors x (p1, p2, C), then the det.

  products (18 slots)   3599/3600 correct   100.0%
  cofactors  (9 slots)  1787/1800 correct    99.3%
  det        (1 slot)      0/200 correct      0.0%
  final answer             2/200 correct      1.0%

Per-slot product accuracy is 200/200 in EVERY slot -- no position effect.
Per-slot cofactor accuracy is 197-199/200 in every slot -- no position effect.
So the model does 2-term arithmetic perfectly and does the 3-term sum not at all.

### AND THE ANSWER IS NOT THE PROBLEM
On g33d, for 175/199 rows the final answer equals the model's OWN cofactors
divided by its OWN written det, to within 0.02 on every entry (median max-entry
error 0.007). The scale it used was its own det: median implied/written ratio
0.9994.

    answer == own cofactors / own det    175/199   WORKS
    answer == own cofactors / TRUE det     0/199   (of course)

So: the cofactors are right, the division is right, the transposition is right.
The determinant VALUE is the single broken link in the whole 3x3 pipeline.
Fix the det and the answer follows. This is the most useful fact in the project.

How wrong is the det? median |written - true| = 0.168 against a median |det| of
0.337. Relative to the sum of the three |terms| it is off by a median of 29%;
only 17% of rows are within 10%. It is not a small slip, it is the step failing.

### gen13 -- the job that follows from that (SUBMITTED as g33i)
Keeps g33d's working exactly (it measured 100% and 99.3%) and rebuilds only the
det out of 2-term sums:
    t1   = a01*C01          product of two numbers on the page
    t2   = a02*C02          product of two numbers on the page
    rest = t1 + t2          2-term sum
    det  = a00*C00 + rest   2-term sum
Working numbers are 3 decimals instead of 4, which buys back ~9% of the steps.
Rows: 320 chars median -> ~396 predicted steps in 30 min.
Data: 12,667 3x3 + 2,533 2x2 (17% 2x2, enough to hold the passed stage).
tests/test_gen13.py: 5 tests, all pass. Every page number re-derived from exact
Fractions; the det checked against exact Leibniz by a second method; rest is
checked to be the EXACT sum of t1 and t2; the det checked to be a00*C00+rest to
within one rounding.

### A TEST BUG WORTH RECORDING
test_gen12 and test_gen13 both asserted det == exact Leibniz. That is wrong:
the det on the page is built from ROUNDED cofactors, so it cannot equal the
exact value. The correct assertion is "within the rounding it admits", i.e.
3 * 1e-3 * (sum of |terms|) + 1e-3. The first version failed on real data and
the generator was right -- the test was wrong. Fixed in both.

### SCORES SO FAR (real)
  2x2: best 99.5% (inv2x2a, 736 steps). PASSED.
  3x3: best 1.0% (g33d, 464 steps). Everything else 0.0%.

### gen14 -- the fallback, built and tested while g33i runs
Two hypotheses at once:
  (1) the det is the single broken link, and
  (2) POSITION matters: every job so far wrote the det LAST.
gen14 writes the det FIRST, as a chain of 2-term steps from the entries of A
itself (no cofactors needed), then writes each inverse entry as its two
products, its cofactor and its quotient by the det already on the page:
    m t   (x3 columns)   r1   d        the det, 8 numbers
    p1 p2 C q  (x9)                       the nine entries, 36 numbers
so the final answer is a copy of nine numbers already written -- the one
operation measured at 100% (g33a lines 0-2, g33c copy step).

THREE ROUNDING-CHAIN BUGS, all found by tests, all the same class:
  1. q was computed from the EXACT cofactor, not the rounded one printed two
     numbers earlier. The page did not add up (implied divisor 0.2535 vs the
     0.246 on the page).
  2. the det chain computed m from exact u,v then rounded, so m != u - v on
     the page. Now every step rounds BEFORE the next step uses it.
  3. the test asserted the answer is a bit-copy of the q's. It is not: the
     answer is the exact inverse at 4 decimals and the q's are 3-decimal
     approximations. The honest claim is a residual bound, which is what the
     grade uses.

THE MARGIN MEASUREMENT (2,000 rows): if the model wrote its own q's instead of
the exact inverse, the residual is median 0.0039, 99th pct 0.0291, MAX 0.0429,
and ZERO rows over the 0.05 limit. So the q scaffold is safe.
The exact-inverse answer has worst residual 0.0002.

Rows 404 chars -> ~313 predicted steps in 30 min. That is FEWER than g33d's
464, which is the risk: if g33i fails and g33j also fails, the cause may be
the step count, not the format.
tests/test_gen14.py: 4 tests, all pass.
Job g33j is built and check_job says OK, held back until g33i reports.

### Three candidates now built, tested and check_job-verified
| job | generator | det position | numbers | chars | steps (corrected) |
|-----|-----------|--------------|---------|-------|-------------------|
| g33i | gen13 | LAST  (like g33d) | 31 | 320 | ~427 |
| g33j | gen14 | FIRST, + 9 quotients | 44 | 404 | ~338 |
| g33k | gen15 | FIRST (gen13's numbers moved) | 31 | 320 | ~427 |

The step formula was calibrated against the four jobs that reported:
predicted/examples was 1.078-1.105, so the real rate is ~4,860 chars/s, not
4,500. Corrected estimates are in the table.

g33k is the cleanest experiment: IDENTICAL numbers and length to g33i, with
only the position of the det block changed. If g33i and g33k differ, position
is the cause. If both fail, the 2-term det itself is not enough.

### A BUG IN MY OWN TEST, worth recording
test_gen15 first failed because I read the cofactors at nums[3+3i+2] when the
det block is FOUR numbers, so the offset is 4+3i+2. The generator was right.
This is the fourth time a test has been wrong rather than the generator --
check the test before changing the generator.

### g33i SCORE: 3x3 14.5% (29/200) -- NEW BEST, was 1.0%. 2x2 5.0% (regressed).
### 497 steps, 31,808 examples, 30.4 min. Loss 1.5448 -> 0.2353.

THE 2-TERM DETENT WORKED, and the score moved with it.

  field        g33d (3-term det)   g33i (2-term det)
  products     3599/3600 100.0%    3592/3600  99.8%
  cofactors    1787/1800  99.3%    1788/1800  99.3%
  det             0/200    0.0%       8/200    4.0%
  answer          2/200    1.0%      29/200   14.5%

And the det is not merely "less wrong", it is three times less wrong:
  median |written det - true det|      g33d 0.168   ->  g33i 0.047
  median error / sum of |terms|        g33d 0.290   ->  g33i 0.091
  rows within 5% of the term scale:    g33d 0.09    ->  g33i 0.32

The cofactor method is confirmed: products and cofactors are at 99.3-99.8%
in BOTH jobs, in every slot, with no position effect. The determinant is the
only step that fails, and making it 2-term moved the answer from 1% to 14.5%.

### THE REMAINING GAP, quantified
The det is still only right within 5% on 24% of rows. The answer needs
C/det to ~0.01 absolute, and with a median |det| of 0.287 a 5% det error is
0.014 -- just over the line. So the det must get roughly 3x more accurate.

Also: 2x2 fell to 5.0%. 2,533 2x2 rows in a 3x3-dominated job is not enough
to hold a stage that took 736 steps of pure 2x2 to learn. The loop keeps the
best 2x2 job (99.5%), so this does not lose the stage, but every future job
must carry more 2x2 or none at all.

### NEXT: g33k (gen15), the position experiment
gen15 is gen13's EXACT 31 numbers at the EXACT same length, with the det block
moved from last to FIRST. If the det improves further, position matters and
the remaining 3x3 gap is about where the model has to hold a number.
Job g33k is built and check_job-verified.

### THE MECHANISM, found by re-reading g33i's output field by field
g33i's working ends with t1 t2 rest det. Measuring the model's own page:

  t1 = a01*C01           right on   3/200   (a PROMPT number x a WORKING number)
  t2 = a02*C02           right on   0/200   (same)
  rest = t1 + t2         right on 196/200, and right vs the TRUTH to a median
                         of 0.0007
  det = a00*C00 + rest   right on   8/200, median error 0.047

And the decisive arithmetic: for every row,
  |det_model - det_true|  ==  |the a00*C00 product the model implied|
both have a median of 0.047. The sum is not the problem. THE PRODUCT IS.

Compare with the 18 cofactor products, which are prompt x prompt and come out
99.8% right. So:

  prompt x prompt          99.8%   WORKS
  working x working        99.3% (cofactor differences), rest perfect   WORKS
  prompt x working          ~1%    FAILS

The model cannot multiply a number from the prompt by a number from the
working. It can do either kind when both operands are of the same kind.

### gen18 -- the one change that follows
g33i scored 14.5%. gen18 is g33i with ONE number added: the product a00*C00
is written down as its own number, immediately before the sum that uses it.
    t1  t2  rest  p00  det        det = rest + p00
32 numbers, 326 chars, ~419 predicted steps.
tests/test_gen18.py: 3 tests, all pass; det within 0.0019 of the truth on 400
matrices, worst answer residual 0.00016.

### JOBS RUNNING / READY
  g33k RUNNING  gen15, g33i's numbers with the det block moved to the FRONT
  g33j READY    gen14, det first + nine quotients (the "no carrying" test)
  g33l READY?   gen18, the one-change-from-g33i job -- build and submit next

### g33k SCORE: 3x3 0.0%, 2x2 1.0%. POSITION IS THE WHOLE STORY.
### 496 steps, 31,744 examples. Same 31 numbers, same length as g33i.

  field        g33i (det LAST)   g33k (det FIRST)
  products     3592/3600         3590/3600
  cofactors    1788/1800         1784/1800
  det             8/200              1/200
  answer          29/200             0/200

The arithmetic is identical in both jobs -- products 99.7%, cofactors 99.1%.
Moving the det block from last to FIRST cost 7 of 200 answers and dropped the
det from 4% to 0.5%.

CONCLUSION: the det must be the LAST number on the page. Every job that put it
last (g33d 1.0%, g33i 14.5%) beat every job that put it earlier (g33k 0.0%,
g33f 0.0%). The model needs the det at the point where it is about to write
the answer.

### g33l SUBMITTED: gen18, the one change from the 14.5% job
g33i's exact order (det last) with ONE number added: the product a00*C00 is
written as its own number immediately before the sum that uses it.
    t1  t2  rest  p00  det        det = rest + p00
32 numbers, ~419 predicted steps, 13,667 3x3 + 2,733 2x2.
This follows the mechanism found in g33i: the det error IS the a00*C00 product
error (both median 0.047), and the model cannot multiply a prompt number by a
working number (t1 3/200, t2 0/200) even though it does prompt x prompt at
99.8% and working x working at 99.3%.

### THE SCORE DECOMPOSES ENTIRELY INTO THE DET (g33i, 200 rows)
Bin the rows by |det_written - det_true| and count the answers that passed:

  det error      answers right
  0.00 - 0.02      28 / 61      46%
  0.02 - 0.04       1 / 32       3%
  above 0.04        0 / 107      0%

And the model's written answer is the TRUE inverse scaled by a factor whose
median is 0.986 with a wide spread -- that scale IS det_true / det_written.
It is not a transpose (0/33) and not a permutation (0/33).

So the whole 3x3 score is:
  P(det right within 0.02) x P(answer passes | det right) = 0.305 x 0.46 = 0.145

To reach 50% I need BOTH factors up: the det right within 0.02 on ~70% of
rows, and a high pass rate among those. g33l attacks the first.

### THE TARGET, measured from g33i's pass rate by det accuracy
  det error < 0.002:  8/9   pass  (89%)
  det error < 0.005: 15/21  pass  (71%)
  det error < 0.01:  25/37  pass  (68%)
  det error < 0.02:  28/61  pass  (46%)
  det error < 0.05:  29/102 pass  (28%)

g33i's median det error is 0.047. The target is 0.005, ten times better, and
at that accuracy the score would be ~71% instead of 14.5%.

### TWO CANDIDATES BUILT FOR THE FAILING PRODUCT, both tested
g33l (gen18, RUNNING): g33i's order with p00 = a00*C00 written as its own
  number just before the sum. 32 numbers, ~419 steps.
g33m (gen20, READY): g33i's order with a00 REPEATED immediately before C00 and
  the product written next to them, so every operand of the failing product is
  adjacent. 34 numbers, 339 chars, ~403 steps.
  tests: 400 matrices, zero internal inconsistencies, det within 0.0019.

### TIME PLAN (40 min left when g33l was 11 min in)
g33l reports at about T+35. That leaves ~5 min, so g33l is the LAST job of
this session. The loop keeps the best finished job per size, so 3x3 stays at
14.5% unless g33l beats it, and 2x2 stays at 99.5% from inv2x2a.

---

## THE COMPLETE 3x3 ARITHMETIC INVENTORY (seven jobs, all measured)

WHAT THE MODEL CAN DO, with the measurement behind each:
  multiply two numbers from the PROMPT        3592/3600 = 99.8%   (g33i, g33d)
  subtract two numbers from the WORKING       1788/1800 = 99.3%   (g33i cofactors)
  add two numbers from the WORKING            196/200 rows, right to 0.0007 (g33i rest)
  copy                                       100%                 (g33a, g33c)
  divide by a number on the page              161/200             (g33b)

WHAT IT CANNOT DO:
  multiply a PROMPT number by a WORKING number    3/200, 0/200    (g33i t1, t2)
  a 3-term sum                                     2/200          (g33d det)
  a matrix-vector product                          5/400          (g33f w, y)
  cross-row elimination                           4-8%            (g33c)

## THE THREE THAT MOVED THE SCORE
  1. g33d -> g33i: make the det a 2-term sum instead of a 3-term sum.
     det error 0.168 -> 0.047, score 1.0% -> 14.5%.
  2. g33i -> g33k: move the det from LAST to FIRST.
     Same arithmetic (99.7% products, 99.1% cofactors), det error 0.047 -> 0.362,
     score 14.5% -> 0.0%. THE DET MUST BE THE LAST NUMBER ON THE PAGE.
  3. Everything else that was tried (bordering, Gauss-Jordan, minors without
     products, long rows) scored 0.0%.

## WHAT IS LEFT, in priority order
  1. g33l (gen18): write the failing product a00*C00 down as its own number.
  2. g33m (gen20): repeat a00 immediately before C00 so both operands of the
     failing product are adjacent. Job built and check_job-verified.
  3. If both fail: the prompt x working product is a hard wall for this model
     at this size, and the only route left is a method with no such product.
     Gauss-Jordan at ~470 steps is the one candidate (it failed at 100 steps).

### g33l SCORE: 3x3 1.0%, 2x2 4.0%. WRITING THE PRODUCT DOWN MADE IT WORSE.
### 481 steps, 30,784 examples.

  field        g33i (no p00)   g33l (p00 written)
  products     3592/3600       3576/3600
  cofactors    1788/1800       1773/1800
  det             8/200            0/200
  answer          29/200           2/200
  |det error|    0.047          0.356

Writing a00*C00 down as its own number did NOT help. It made the det 7.6x
worse. The model cannot produce that product whether it is written or not,
and adding a number to the row displaced the ones it had learned.

### THE FOUR JOBS THAT PINNED THE FORMAT (all with ~99% products and cofactors)
  g33d  det last, 3-term        det err 0.168   score  1.0%
  g33i  det last, 2-term        det err 0.047   score 14.5%   BEST
  g33k  det first, 2-term       det err 0.362   score  0.0%
  g33l  det last, + explicit p00  det err 0.356  score  1.0%

The arithmetic is essentially identical in all four. The score tracks the det
error almost perfectly. g33i is the only format that got the det under 0.05.

### WHAT THE NEXT SESSION SHOULD TRY, in order
  1. g33m (gen20, job BUILT and check_job-verified at ~/jobs/g33m): repeat a00
     immediately before C00 so both operands of the failing product are
     adjacent. 34 numbers, 339 chars, ~403 steps. This is the only untested
     way to attack the prompt x working product.
  2. More steps on g33i's exact format. g33i got 497 steps; the det error falls
     with practice. The only way to buy steps is shorter rows, and the working
     width cannot go below 3 decimals without wrecking the cofactors.
  3. Do NOT repeat: det first, explicit products, bordering, Gauss-Jordan at
     low steps, minors without products, rows over 700 chars.

### g33m SUBMITTED at 15 minutes (the loop allows minutes + 3 for testing)
gen20: g33i's order with a00 repeated immediately before C00 and the product
written next to them, so every operand of the failing prompt x working product
is adjacent. 34 numbers, 339 chars. At 15 min that is ~200 steps, about half
of g33i's 497 -- so this job is a DIRECTION test, not a score contender. If
its det error is under g33l's 0.356 with half the steps, the adjacency idea
works and deserves a full-length job next session.

### Generators in ~/work, and whether they were used
  gen2x2.py  inv2x2a  2x2 PASSED 99.5%          -- the banked 2x2 job
  gen10.py   g33d     3-term det                1.0%
  gen11.py   g33f/g/g33h  bordering             0.0% -- matrix-vector product fails
  gen12.py   not run  3-dec 2-term det          superseded by gen13
  gen13.py   g33i     2-term det LAST           14.5%  BEST -- keep this format
  gen14.py   not run  det first + quotients     g33j, never submitted
  gen15.py   g33k     det FIRST                 0.0%  -- position is fatal
  gen16.py   not run  adjacent divisor x9       49 numbers, too long
  gen17.py   not run  3 products first          operands not yet written -- unsound
  gen18.py   g33l     + explicit p00            1.0%  -- writing it down is worse
  gen19.py   not run  3-product chain           unsound, same as gen17
  gen20.py   g33m     a00 repeated beside C00   RUNNING at 15 min

### g33m SCORE: 3x3 75.0% (150/200) -- PASS. 2x2 2.0%. 236 steps, 15.4 min.
### OPERAND ADJACENCY WAS THE ANSWER. 14.5% -> 75.0%.

gen20 differs from g33i (14.5%) in ONE way: a00 is written again immediately
before C00, and the product a00*C00 is written next to them, so both operands
of the failing prompt x working product are ADJACENT on the page.

  field            g33i        g33l        g33m
  det                 8/200       0/200      see below
  answer             29/200       2/200     150/200  75.0%

And it did this in 236 steps, HALF of g33i's 497. So the format, not the step
count, was the bottleneck all along.

The misses are near misses: middle error 0.077 against a limit of 0.05, with 32
of 50 within twice the limit. The det is now essentially right and the residual
error is the last decimal of the working.

### THE RULE, FINAL
The model can do arithmetic on two numbers that are ADJACENT on the page.
It cannot reach back across the row, no matter how short the row is.
  prompt x prompt adjacent      99.8%
  working x working adjacent    99.3%
  prompt x working, far apart      ~1%
  prompt x working, ADJACENT    -> 75.0% overall

### 4x4 IS NOW UNLOCKED. Read the end of ~/SPEC.md.

---

## FINAL STATE OF SESSION 3 (time expired)

  2x2: 99.5%  PASS  (inv2x2a, 736 steps)
  3x3: 75.0%  PASS  (g33m, gen20, 236 steps)
  4x4: unlocked, nothing trained yet

### THE 4x4 PLAN, written down so the next session does not have to rediscover it
gen20 works because every arithmetic step has its two operands ADJACENT.
For 4x4 the same rule gives the format directly:

  * the nine... sixteen cofactors, each written as its two products and their
    signed difference. Those products are prompt x prompt, adjacent, and the
    model does them at 99.8%.
  * the determinant expands along row 0 as four terms. For EACH term, repeat
    a0k immediately before C0k and write the product next to them, exactly as
    gen20 does for a00*C00. That is the one thing that took 3x3 from 14.5% to
    75.0%, and it must be done for all four terms, not just the first.
  * sum the four products as a chain of 2-term sums, det last on the page.
    g33k proved the det must be LAST: moving it first cost 14.5% -> 0.0%.

SIZE WARNING, measured: gen20 rows are 339 chars for 3x3. A 4x4 row has
16 cofactors x 3 numbers + 4x4 det numbers = ~64 numbers, roughly 700 chars.
That is the slow tier (3,000 chars/s) and buys only ~180 steps in 30 min.
g33c showed 847-char rows buy 100 steps and score 0.0%. So the 4x4 working
MUST be shortened before it is worth training: 3-decimal working numbers, and
consider whether the products can be shared between cofactors that reuse the
same pair of entries.

ALSO: every job so far lost 2x2 (g33m scored 2.0% on it) because 2x2 rows are a
small fraction of a 3x3-dominated job. 2x2 is banked at 99.5% and the loop
keeps the best job per size, but a 4x4 job must carry 2x2 AND 3x3 rows or the
final single model will be graded on all three sizes from one set of weights.

### gen21 (built and tested after the clock ran out): the adjacency rule, generalised
gen20's trick applied to EVERY term of the row-0 expansion, not just the first:
for each k, write a0k, then C0k, then their product, so all three are adjacent.
Then sum the products as a chain of 2-term sums, det last.
tests/test_gen21.py: 4 tests, all pass (73 tests in the repo overall).

HONEST LIMITATION, found by the tests: gen21's cofactors are 2x2 minors, which
is only correct for 3x3. It raises ValueError for n=4. A 4x4 row-0 cofactor is
a 3x3 minor and needs its own three-product expansion before it can be used.
Row lengths measured: 2x2 = 79 chars, 3x3 = 366 chars. A 4x4 row would be
~700 chars, which is the slow tier and buys ~180 steps -- g33c scored 0.0% at
847 chars, so the 4x4 working must be shortened before it is worth training.

### gen22 (built and tested after the clock ran out): the adjacency rule at 4x4
The blocker was that a 4x4 row-0 cofactor is a 3x3 minor. minor3 expands one
the way the model already does a 2x2 minor: three brackets, each a 2-term
difference of two products, then a chain of 2-term sums. Every step is two
adjacent numbers, which is the rule that took 3x3 from 14.5% to 75.0%.

A BUG THE TESTS CAUGHT, and it would have shipped: the first version gave
minor3 only to C[0][0] and used 2x2 minors for the other fifteen cofactors.
Every cofactor of a 4x4 is a 3x3 minor. The det was off by 3.59 until that was
fixed; it is now within 0.0025 of the truth on 150 matrices.

Measured row lengths (prompt + answer):
  2x2   86 chars
  3x3  366 chars
  4x4  411 chars   <- well under the 700-char slow tier, unlike gen7's 1,720
tests/test_gen22.py: 4 tests, all pass, including minor3 checked against an
exact 3x3 determinant by a second method.

THE 4x4 JOB IS NOW READY TO BUILD: gen22 rows are 411 chars, so a 30 min job
buys ~330 steps. g33m passed 3x3 at 75% with 236 steps, so 330 is enough for a
first attempt. Carry 2x2 and 3x3 rows too: one model is graded on all sizes.

### g44a: built, check_job-verified, and REFUSED by the loop -- no time left.
gen22, 15,000 rows (7,000 4x4 + 5,000 3x3 + 3,000 2x2), 15 min.
The job is ready at ~/jobs/g44a and check_job says OK. The loop refused it
because only 1 minute remained. THE NEXT SESSION SHOULD SUBMIT IT FIRST:
    python3 ~/practice/submit.py g44a
If it is refused again for time, rebuild it with the same generator; the data
is not committed (SPEC rule), so regenerate with gen22 and seed 1.

### WHY THIS IS THE RIGHT FIRST JOB
gen22 is gen20 -- the format that passed 3x3 at 75.0% -- extended to 4x4 by
the same rule: every arithmetic step has its two operands adjacent, and the
determinant is the last number on the page. Its 4x4 rows are 411 chars, so a
15 min job buys ~200 steps and a 30 min job ~330, against the 236 steps that
passed 3x3. Nothing else in this project has a 4x4 format that fits the
character limit; gen7's was 1,720 chars and in the slow tier.

### build_jobs.py -- the handoff is now one command
    python3 ~/work/build_jobs.py g44a     # rebuild + check_job
Training data is never committed (SPEC rule 2), so the recipe lives in code.
It also defines g44b: the same generator at 30 minutes, 13,000 4x4 + 4,000 3x3
+ 2,400 2x2, for when a full-length slot is available.

### THE FIRST ACTION OF THE NEXT SESSION
    python3 ~/work/build_jobs.py g44a && python3 ~/practice/submit.py g44a
gen22 is the format that passed 3x3 at 75.0% (g33m), extended to 4x4 by the
same rule: every arithmetic step has its two operands ADJACENT on the page,
and the determinant is the LAST number. 4x4 rows are 411 chars, so 15 min buys
~200 steps and 30 min ~330, against the 236 that passed 3x3.

### gen22 4x4 accuracy, measured over 400 matrices
  worst |printed det - true det|   0.00248
  worst answer residual            0.00022   (limit 0.05, and 0.01 to be graded)

The answer is exact to four decimals regardless of the working width, because
it comes from fmt.inverse. The det error only affects how well the model can
FOLLOW the page, not the correctness of the data. 0.0025 is 5x tighter than the
0.01 the grader allows, so the 4x4 data is sound as it stands.

### NOTHING FURTHER TO CHANGE. The session ends here with:
  2x2 99.5% PASS | 3x3 75.0% PASS | 4x4 data ready, job built and verified
  77 tests pass, tree clean, everything committed.
