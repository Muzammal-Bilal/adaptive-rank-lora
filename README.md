# Adaptive-Rank LoRA (AR-LoRA)

Dynamic rank allocation for parameter-efficient fine-tuning, driven by the
**spectral-entropy effective rank of the task gradient** rather than by first-order
weight sensitivity.

This repository contains the complete code, configurations and result files behind
the paper *"Adaptive-Rank LoRA: Dynamic Rank Allocation for Parameter-Efficient
Fine-Tuning of Language Models"*. Every number, table and figure in the paper is
produced by the scripts below from the JSON run records in `results/runs/`.

## Why another adaptive-rank method

AdaLoRA, ElaLoRA and GoRA all score a weight matrix by first-order sensitivity
`|W * dL/dW|`, which measures *how much a matrix matters*. Rank allocation asks a
different question: *how many independent directions does this matrix need?*
AR-LoRA answers that question directly with the effective rank of the accumulated
task gradient, a scale-invariant estimate of intrinsic dimensionality.

Two consequences follow:

1. The signal is computed **once, before training**, so there is no per-step
   allocator, no SVD reparameterisation and no orthogonality regulariser. Training
   cost is identical to plain LoRA.
2. Allocation respects a **per-module rank floor** `r_min >= 2`, so no module can be
   driven to zero rank. This is the structural difference from AdaLoRA, which has
   been shown to converge to a degenerate solution in low-data regimes.

## Method

| Stage | What happens | Cost |
|---|---|---|
| 1. Probe | Accumulate `G_i = mean(dL/dW_i)` over N batches; compute `erank(G_i) = exp(-sum p_k log p_k)` with `p_k = sigma_k / sum(sigma_j)` | one-shot, < 2% of training |
| 2. Allocate | Water-fill a **parameter** budget proportional to `erank`, clipped to `[r_min, r_max]` | negligible |
| 3. Train | Standard LoRA via PEFT `rank_pattern` | identical to LoRA |

Allocation is over a parameter budget, not a total-rank budget: a 768x3072
projection costs 3840 parameters per unit of rank against 1536 for a 768x768
projection, so equalising rank would not equalise trainable parameters. The
allocator asserts that the realised parameter count matches the fixed-rank LoRA
reference, and `_assert_ranks` verifies that PEFT actually materialised the
requested per-module ranks.

`alpha_mode="proportional"` holds the effective scaling `alpha/r` constant across
modules so that measured differences come from the allocation rather than from a
per-module change in update magnitude.

## Installation

```bash
git clone https://github.com/Muzammal-Bilal/adaptive-rank-lora.git
cd adaptive-rank-lora
pip install -r requirements.txt
```

Tested with Python 3.11 and the pinned versions in `requirements.txt`. Training was
performed on a single NVIDIA T4 (16 GB) on Kaggle.

## Data

All data is downloaded automatically by `datasets` from public sources. No
credentials are required.

- GLUE: <https://huggingface.co/datasets/nyu-mll/glue> (RTE, MRPC, STS-B, CoLA)
- SuperGLUE: <https://huggingface.co/datasets/aps/super_glue> (CB, WiC, BoolQ)

Test labels for both benchmarks are withheld by the leaderboards. Following standard
practice the official **validation** split is used as the held-out test set, and an
inner development split is carved out of the training data for checkpoint selection.
No run selects a checkpoint on the split it reports.

## Reproducing the paper

```bash
# 1. Main comparison: 3 methods x 7 tasks x 5 seeds
python scripts/run_grid.py core --seeds 1 2 3 4 5

# 2. Tuned fixed-rank LoRA baseline (r = 2, 4, 16)
python scripts/run_grid.py sweep

# 3. Low-data robustness curves
python scripts/run_grid.py budget

# 4. Ablations: probe signal, rank floor, alpha mode, probe length
python scripts/run_grid.py ablate

# 5. Aggregate every run into one table and run significance tests
python scripts/aggregate.py

# 6. Regenerate every figure and table in the paper
python scripts/make_figures.py

# 7. Rebuild the manuscript, then check it against the submission requirements
python scripts/build_paper.py
python scripts/audit_paper.py

# 8. Optional: export the manuscript as PDF (needs Word or LibreOffice)
python scripts/export_pdf.py
```

Each grid is resumable. Re-running the same command skips any configuration that
already has a result file in `results/runs/`, which is what makes the work fit
inside Kaggle's 12-hour session limit.

`--time-budget-min` stops a grid cleanly before a session expires.

## Repository layout

```
src/arlora/
  probe.py       Stage 1: gradient probe and spectral-entropy effective rank
  allocator.py   Stage 2: budget-constrained water-filling with a rank floor
  methods.py     Model construction for full / LoRA / AdaLoRA / AR-LoRA
  train.py       Shared training and evaluation harness
  data.py        GLUE and SuperGLUE loading, formatting, splitting
  metrics.py     Task metrics computed locally
  stats.py       Paired bootstrap and Wilcoxon signed-rank tests
scripts/
  run_grid.py      Resumable experiment grids
  aggregate.py     Collect run JSONs into results/all_runs.csv and run the tests
  make_figures.py  Regenerate every figure and the CSV tables
  build_paper.py   Assemble the manuscript .docx from the measured results
  audit_paper.py   34 checks mapping the manuscript to the submission requirements
  export_pdf.py    Convert the built .docx to PDF via Word or LibreOffice
  dump_paper.py    Dump the .docx to plain text for proofreading
  inspect_probe.py Dump probe effective ranks and the induced allocation
  kaggle_submit.py Push, poll and fetch the grids as Kaggle GPU kernels
  smoke_test.py    Fast end-to-end check before spending GPU quota
paper/
  literature.py      The 25 references and the related-work study table
  results_facade.py  Read-only accessors over results/; returns 'n/a', never a guess
  sections.py        The manuscript text, generated against the facade
tests/             Allocator and effective-rank invariants (pytest)
results/runs/      One JSON per run (config, metrics, allocation, timing, memory)
```

## Verifying the allocator

```bash
pytest tests -q
```

The tests pin the properties the method depends on: the allocation never exceeds the
LoRA parameter budget, never falls below the floor or above the cap, is monotone in
the score, and **reduces exactly to plain LoRA when the measured signal is uniform**.
That last property is what makes the `uniform` ablation a true control.

## Reporting

Every run record stores its full configuration, the selected development metric, the
reported test metric, the realised per-module rank allocation, the measured effective
ranks, probe time, training time, peak GPU memory and a divergence flag. Aggregation
never recomputes a metric; it only reads these records.

## Citation

See `CITATION.cff`.

## Licence

MIT. See `LICENSE`.
