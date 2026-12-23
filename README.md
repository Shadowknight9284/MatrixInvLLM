# MatrixInvLLM

**Can a 3B language model learn to invert a matrix from examples alone?**
Not in this experiment. After LoRA fine-tuning, Llama-3.2-3B got 0 of 100 held-out inverses right, the same as before
training. Its 2x2 answers did move clearly closer to the true inverse; its 3x3 answers did not.

[Report (PDF)](report/report.pdf) · [Slides (PDF)](slides/slides.pdf) · [Original spec](docs/SPEC.md) · [Roadmap](ROADMAP.md)

## Method

1. Sample 500 random 2x2 and 500 random 3x3 matrices with entries in [-1, 1], keeping only well-conditioned ones
   (|det| at least 0.05, condition number at most 50). Compute each inverse with NumPy.
2. Write each matrix and its inverse as plain text with 5 decimals, then split 800 / 100 / 100 into train, validation and test.
3. Fine-tune with LoRA (rank 16, learning rate 5e-5, 800 steps of batch size 16) through the Tinker API.
4. Ask the base and fine-tuned models for the inverse `X` of each test matrix `A`, at temperature 0.
5. Count an answer as correct if both `‖AX − I‖` and `‖XA − I‖` (Frobenius norm) are below a tolerance.

## Results

One training run, 100 test matrices, from [`experiment_summary.json`](outputs/metrics/experiment_summary.json):

| Metric | Baseline | Fine-tuned |
|---|---:|---:|
| Correct, tolerance 0.01 | 0% | 0% |
| Correct, tolerance 0.05 | 0% | 0% |
| Correct, tolerance 0.1 | 0% | 0% |
| Output parsed as an n×n matrix | 100% | 60% |
| Parsed, 2x2 only (48 matrices) | 100% | 71% |
| Parsed, 3x3 only (52 matrices) | 100% | 50% |
| Mean `‖AX − I‖`, parsed outputs only | 1.84 | 1.72 |
| Mean `‖XA − I‖`, parsed outputs only | 1.85 | 1.48 |

The last two rows compare different sets of matrices: all 100 for the baseline, but only the 60 parsed ones for the
fine-tuned model.

## Failure modes

| Outcome | Baseline | Fine-tuned |
|---|---:|---:|
| Right shape, wrong numbers | 100 | 60 |
| Repeated-block loop | 0 | 22 |
| Wrong shape or format | 0 | 18 |
| Correct | 0 | 0 |

- **Wrong numbers.** This is the main failure. The table below gives the relative error `‖X − A⁻¹‖ / ‖A⁻¹‖`; answering
  with all zeros would score exactly 1.

  | Mean relative error, parsed outputs only | Baseline | Fine-tuned |
  |---|---:|---:|
  | 2x2 | 1.02 | 0.49 |
  | 3x3 | 1.04 | 1.04 |

- **Never stopping.** All 100 fine-tuned outputs ran to 4,096 tokens, although `config.yaml` sets a limit of 128. The
  likely cause is in `src/inference.py`: it passes `max_new_tokens` and `stop_sequences`, but the Tinker SDK names these
  `max_tokens` and `stop` and silently ignores unknown names (checked with tinker 0.43.0; the version used for the
  original run was not recorded).
- **Answers lost in clean-up.** The 60% parse rate understates the model. In 35 of the 40 unparsed outputs, including
  all 22 loops, the raw text starts with a complete n×n matrix. The clean-up step then keeps the text from a later
  `Inverse` line and drops the matrix. Scoring those 35 as well still gives 0 correct, and the 2x2 mean relative error
  becomes 0.58 instead of 0.49.

The report predates the last two findings and treats the 40 unparsed outputs as model failures.

## Reproduce

Check the saved results. This needs no API key or GPU:

```bash
pip install numpy pyyaml tqdm pytest
python -m pytest tests
python -m src.calc_diagnostics outputs/baseline outputs/finetuned
```

Rerun the experiment. This needs a [Tinker](https://thinkingmachines.ai/tinker/) API key, and it overwrites `data/` and `outputs/`:

```bash
pip install torch tinker tinker_cookbook python-dotenv
export TINKER_API_KEY=...
python -m src.run_pipe                  # data, training, then both evaluations
python -m src.run_pipe --skip-train     # reuse the model in outputs/finetuned_model_id.txt
```

Settings are in `config.yaml`. The data is seeded, but training batches are not, so a rerun will not match these
numbers exactly. The training code uses only the rank, learning rate, weight decay, batch size, step count and maximum
sequence length; the LoRA alpha, dropout, warmup and Adam beta settings are never passed to Tinker.
