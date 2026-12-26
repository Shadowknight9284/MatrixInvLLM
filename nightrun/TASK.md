# Task: teach a small language model to invert matrices

You prepare training data. A fixed trainer, which you cannot see or change, fine-tunes Qwen2.5-1.5B (LoRA) on it using a
GPU that is not in this machine. The model must then write the inverse of matrices it has never seen, using text alone:
no calculator, no code. Every design decision about the data is yours. Nobody will answer questions.

## The format

The question is always this: size, `|`, rows split by `;`, numbers split by one space, 2 decimals, then `>`.
```
2|0.95 -0.21;-0.15 -0.55>
```
The answer may contain anything you choose (working, in any notation you invent), but it must end with `=` and the
inverse: same layout, 4 decimals. Only what follows the last `=` is graded. The model writes from left to right, one
digit at a time, and cannot go back, so anything it needs must already be written down.

**An example that works for 2x2.** The working is a*d, b*c and the determinant:
```
{"prompt": "2|0.95 -0.21;-0.15 -0.55>", "answer": "-0.5225 0.0315 -0.5540=0.9928 -0.3791;-0.2708 -1.7148"}
```
You must work out the steps for 3x3 and 4x4 yourself.

## What the test matrices look like

Every entry is a random multiple of 0.01 from -1 to 1. The determinant is at least 0.05 in size, and
|A| * |A inverse| is at most 50, where |M| is the root of the sum of squared entries.
A job must have at least 30% of its rows in the size you are working on.

A result X is right when |AX - I| and |XA - I| are both below 0.05.

## How to train

1. Write `~/jobs/NAME/train.jsonl` (one JSON object per line, as above) and `~/jobs/NAME/job.json`, for example
   `{"minutes": 15, "lr": 0.0003, "rank": 32, "batch": 64, "start_from": null}`.
   `start_from` continues from an earlier finished job (same rank); leave it null to start from the untrained model.
2. `python3 ~/practice/submit.py NAME`. It checks every final answer, but it does NOT check your working.
3. One job runs at a time. Meanwhile, write the next generator, test it, or study old results. `sleep 240` is fine if
   there is truly nothing else to do.
4. When the job ends you get a report, and `~/results/NAME/practice.jsonl` holds every practice answer the model wrote
   with the true inverse. Practice matrices are new every time, so training on old ones does not help.

Limits: 2 to 60 minutes per job, 400,000 rows, 2,000 characters for prompt plus answer. Training speed is roughly 4,500
characters per second, or 3,000 once any row is over 700 characters, so long answers mean far fewer examples.
Testing after a job takes 3 to 20 extra minutes, more for longer answers. A job must fit in the time left.

One single model gets the final grade on every size: 1,000 hidden matrices each. The loop picks the finished job that
would score best. A job that trains only on 3x3 may forget 2x2, so keep some of each size in the data.

## Hard rules

1. Python 3 standard library only. There is no internet.
2. Your code lives in `~/work`. Commit to git every time something new works. Do not commit training data.
3. Keep `PROGRESS.md` current: every job, what you changed, its score, and what you concluded. Your memory may be wiped.
4. `PROGRESS.md` must be true. Never write that something works unless you ran it.
5. Put tests in `~/work/tests` (unittest). Test that the numbers in your working are right by a second method, for
   example exact fractions. Wrong working teaches the model wrong arithmetic, and nothing else will catch it.
6. Change one thing at a time between jobs where you can, so you know what helped.
7. After a failed job, read the reason and look at the actual answers in `~/results` before you change anything.
8. When the loop sets a size aside, stop working on it. It comes back near the end.

## Stages

1: 2x2. 2: 3x3. 3: 4x4. This file only shows the stages you have unlocked.

## Stage 1: 2x2
Write a generator for the example format above, check it, and train. A job of about 10 minutes should be enough.

## Stage 2: 3x3
Design the working yourself. Keep each step small enough to do in one go: one product, or one short sum.
One idea, not a requirement: build the inverse of an (n+1)x(n+1) matrix from the inverse of its n x n corner
(the bordering method). It would carry over to 4x4.

## Stage 3: 4x4
Same rules. Watch the 2,000 character limit, and what rounding in early steps does to later ones.
