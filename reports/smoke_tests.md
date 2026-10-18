# Step 7 smoke tests (2026-10-18, RTX 2080 Ti 11 GB, fp16 AMP)

## Overfit test (train ids 001–004, no augmentation, full 1024, bs 4, 200 steps, lr 1e-4, no stage 1)

| model | loss start → end | metric on the same 4 images | pass (≥ 0.9) |
|---|---|---|---|
| cell_r50bt (Focal) | 0.317 → 0.0105 | mF1 0.953 (F1 TC 0.986, BC 0.920) | ✅ |
| tissue_r50bt (CE+Dice) | 1.235 → 0.033 | mIoU 0.9885 (BG 0.988, CA 0.989) | ✅ |

Focal loss is a per-pixel mean dominated by easy background pixels, so its absolute value is small from the
start; the end value is 3 % of the start value. mF1 progression 0.56 (50 steps) → 0.90 (100) → 0.95 (200).

## 1-epoch measurement (stage 2 = full fine-tune, bs 8, 512 crop, 400 train imgs = 50 steps)

| config | epoch time | val time (137 × 1024²) | peak memory |
|---|---|---|---|
| tissue_r50bt | 13.2 s | 12.7 s | 10.24 GiB in epoch 0* |
| cell_r50bt | 13.0 s | 11.8 s | 10.24 GiB* |
| tissue_r50imagenet | 13.0 s | 13.2 s | 10.24 GiB* |
| cell_r50imagenet | 13.0 s | 12.6 s | 10.24 GiB* |

\* epoch-0 peak includes cuDNN benchmark autotuning workspace; steady-state peak is ≈ 3.3 GiB
(test_models: one bs 8 × 512² fp16 step = 2.95 GiB). The GPU is not the bottleneck at 11 GB.

## Time budget

Per experiment: 100 epochs × ~13 s + 20 validations × ~12.6 s ≈ **27 min**; 4 experiments sequential ≈ **1 h 50 min**.
→ Default schedule kept unchanged: **stage 1 = 5 epochs + stage 2 = 95 epochs**, validation every 5 epochs.
Deadline 10/23 is not at risk.

## Resume test

Run killed by `timeout` after epoch 4 of 6; re-run with `--resume` continued at epoch 5 with optimizer / scaler /
RNG state from `last.pt`; metrics.csv history kept. ✅

## Issues found and fixed

- metrics.csv lost the val columns (header taken from the first, val-less row) → rewritten every epoch with pandas.
- LR of the last stage-1 step dropped to 1e-7 (fractional epoch crossed into stage 2 warmup) → schedule uses
  (epoch, fraction) and stage is decided by the integer epoch.
- **Persistent disk (5 GB) filled up**: last.pt (model + AdamW) ≈ 470 MB, best.pt ≈ 160 MB per run.
  → run_baseline.sh deletes last.pt once an experiment finished; smoke-test checkpoints removed; OCELOT zip deleted
  after md5 check + extraction.
