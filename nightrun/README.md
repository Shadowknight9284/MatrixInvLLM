# Night run: a local model teaches a smaller one to invert matrices

`qwen4-35b` had 5 hours alone, in a sealed VM with no network and no GPU, to teach Qwen2.5-1.5B to invert matrices by
writing text. It chose the training data and settings. A fixed trainer, which it could not see or change, did the LoRA
fine-tuning. The result was graded on 1,000 hidden matrices per size.

**Score: 25 / 100.** 3x3 works about three times in four. 2x2 was learned early and then lost. 4x4 was never trained.

| Size | Untrained | Final model | Points |
|---|---:|---:|---:|
| 2x2 | 0.0% | 1.9% | 0 / 20 |
| 3x3 | 0.0% | 76.5% | 25 / 40 |
| 4x4 | 0.0% | 0.0% | 0 / 40 |

Right means that both `|AX - I|` and `|XA - I|` (Frobenius norm) are below 0.05. One model is graded on every size.
Entries are multiples of 0.01 from -1 to 1, so these numbers are not directly comparable with the Llama-3.2-3B
experiment in the main report, which used 5 decimals and answers without working.

## Every training job

Practice scores on 200 new matrices per size. "Products" means the 2x2 working wrote out a\*d and b\*c.

| Hour | Job | Minutes | 2x2 | 3x3 | 2x2 products |
|---:|---|---:|---:|---:|---|
| 0.23 | inv2x2a | 12 | 99.5% | - | yes |
| 0.69 | g33a | 25 | 61.0% | 0.0% | yes |
| 1.15 | g33b | 25 | 88.5% | 0.0% | yes |
| 1.80 | g33c | 25 | 12.5% | 0.0% | no |
| 2.42 | g33d | 30 | 8.0% | 1.0% | no |
| 2.97 | g33f | 30 | 97.5% | 0.0% | yes |
| 3.61 | g33i | 30 | 5.0% | 14.5% | no |
| 4.13 | g33k | 30 | 1.0% | 0.0% | no |
| 4.68 | g33l | 30 | 4.0% | 1.0% | no |
| 4.94 | g33m | 15 | 2.0% | 75.0% | no |

## What it found

- **The layout of the working decides whether 3x3 is learned.** The last job repeated the matrix's first entry next to
  its cofactor, with their product beside them. 3x3 went from 14.5% to 75.0% with half the training time.
- **2x2 was probably lost to a format change.** All four jobs that wrote out both products scored at least 61% on 2x2.
  All six that skipped them scored at most 12.5%. The model itself blamed too few 2x2 rows, but g33f had a similar share.
- **Its 4x4 plan skips steps.** `gen22.py` writes each 3x3 minor as one number with no working. It was never trained.

## Limits

- Each job is a single run with one seed, and formats changed between jobs in more than one way.
- The model was given a working 2x2 example, and was told that the bordering method exists. It tried
  bordering in g33f, which scored 0.0% on 3x3.
- The control loop counted a 3x3 gain from 0% to 1% as progress. That kept it on 3x3, so 4x4 opened with 4 minutes left.

## Files

- [`TASK.md`](TASK.md): the task exactly as the model saw it, with all three stages.
- [`results.json`](results.json): scores, settings and a sample 2x2 answer for every job.
- [`qwen/`](qwen): unedited files written by the model: its notes, the 2x2 generator (`geninv.py`), the 3x3 generator that
  worked (`gen20.py`) and the untrained 4x4 one (`gen22.py`). Some claims in its notes are wrong, for example that the
  best job is kept for each size.
