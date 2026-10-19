# Baseline results (val, 137 pairs)

Test split was not used. Model selection (best epoch) and the cell post-process were chosen on val, so these val numbers are optimistic estimates of held-out performance.

## Task B — Tissue segmentation (mIoU over BG/CA, UNK ignored)

| exp | encoder | best epoch | IoU BG | IoU CA | **mIoU** | mIoU (per-image mean) |
|---|---|---|---|---|---|---|
| tissue_r50bt_s0 | Lunit R50 BT | 84 | 85.85 | 80.57 | **83.21** | 76.95 |
| tissue_r50in_s0 | ImageNet R50 | 64 | 80.67 | 74.71 | **77.69** | 68.20 |

## Task A — Cell detection (OCELOT official-equivalent F1, 15 px)

| exp | encoder | best epoch | post-process (thr, min_dist) | F1 TC | F1 BC | **mF1** | P TC | R TC | P BC | R BC |
|---|---|---|---|---|---|---|---|---|---|---|
| cell_r50bt_s0 | Lunit R50 BT | 69 | 0.4, 9 | 74.51 | 60.29 | **67.40** | 76.22 | 72.88 | 49.41 | 77.31 |
| cell_r50in_s0 | ImageNet R50 | 64 | 0.4, 9 | 71.81 | 58.04 | **64.92** | 68.52 | 75.43 | 52.10 | 65.50 |

Reference: OCELOT paper (arXiv 2303.13110) Cell-only baseline, DeepLabV3+ **ResNet-34**: val 68.9 / test 64.4 mF1.

## SSL (BT) vs ImageNet

| task | metric | Lunit BT | ImageNet | Δ (BT − IN) |
|---|---|---|---|---|
| tissue | mIoU | 83.21 | 77.69 | +5.52 |
| cell | mF1 | 67.40 | 64.92 | +2.47 |

Single seed (s0) each: differences of ~1 point are within typical seed variance and should not be over-interpreted.

## Per-organ val metrics

| organ | tissue_r50bt_s0 | tissue_r50in_s0 | cell_r50bt_s0 | cell_r50in_s0 |
|---|---|---|---|---|
| bladder | 74.69 | 72.95 | 61.76 | 55.67 |
| endometrium | 90.54 | 84.73 | 70.71 | 67.08 |
| head-and-neck | 87.17 | 75.19 | 61.06 | 51.22 |
| kidney | 79.62 | 73.16 | 63.47 | 70.03 |
| prostate | 81.65 | 68.58 | 64.85 | 53.55 |
| stomach | 59.71 | 59.30 | 67.86 | 46.33 |

(tissue columns: mIoU; cell columns: mF1)

### Post-process sweep (val mF1) — cell_r50bt_s0

| threshold_abs \ min_distance | 3 | 5 | 7 | 9 |
|---|---|---|---|---|
| 0.3 | 58.92 | 62.39 | 64.65 | 65.36 |
| 0.4 | 62.92 | 65.38 | 66.91 | 67.40 |
| 0.5 | 63.43 | 64.47 | 65.19 | 65.38 |
| 0.6 | 44.06 | 44.19 | 44.26 | 44.27 |
| 0.7 | 13.93 | 13.93 | 13.93 | 13.93 |

### Post-process sweep (val mF1) — cell_r50in_s0

| threshold_abs \ min_distance | 3 | 5 | 7 | 9 |
|---|---|---|---|---|
| 0.3 | 53.47 | 58.04 | 61.42 | 62.66 |
| 0.4 | 59.56 | 62.24 | 64.22 | 64.92 |
| 0.5 | 59.37 | 60.41 | 61.17 | 61.38 |
| 0.6 | 46.92 | 47.11 | 47.20 | 47.22 |
| 0.7 | 21.15 | 21.16 | 21.16 | 21.16 |

## Learning curves

![learning curves](figures/learning_curves.png)

## Qualitative results (3 best / 3 worst val images by per-image score)

**tissue_r50bt_s0**: [best_497](figures/tissue_r50bt_s0_best_497.jpg) · [best_518](figures/tissue_r50bt_s0_best_518.jpg) · [best_522](figures/tissue_r50bt_s0_best_522.jpg) · [worst_416](figures/tissue_r50bt_s0_worst_416.jpg) · [worst_480](figures/tissue_r50bt_s0_worst_480.jpg) · [worst_525](figures/tissue_r50bt_s0_worst_525.jpg)

**tissue_r50in_s0**: [best_472](figures/tissue_r50in_s0_best_472.jpg) · [best_477](figures/tissue_r50in_s0_best_477.jpg) · [best_519](figures/tissue_r50in_s0_best_519.jpg) · [worst_416](figures/tissue_r50in_s0_worst_416.jpg) · [worst_480](figures/tissue_r50in_s0_worst_480.jpg) · [worst_525](figures/tissue_r50in_s0_worst_525.jpg)

**cell_r50bt_s0**: [best_465](figures/cell_r50bt_s0_best_465.jpg) · [best_478](figures/cell_r50bt_s0_best_478.jpg) · [best_532](figures/cell_r50bt_s0_best_532.jpg) · [worst_432](figures/cell_r50bt_s0_worst_432.jpg) · [worst_435](figures/cell_r50bt_s0_worst_435.jpg) · [worst_450](figures/cell_r50bt_s0_worst_450.jpg)

**cell_r50in_s0**: [best_410](figures/cell_r50in_s0_best_410.jpg) · [best_411](figures/cell_r50in_s0_best_411.jpg) · [best_505](figures/cell_r50in_s0_best_505.jpg) · [worst_455](figures/cell_r50in_s0_worst_455.jpg) · [worst_486](figures/cell_r50in_s0_worst_486.jpg) · [worst_528](figures/cell_r50in_s0_worst_528.jpg)

## Observations

1. **Lunit SSL (BT) beats ImageNet on both tasks**: tissue mIoU +5.5 (83.2 vs 77.7), cell mF1 +2.5 (67.4 vs 64.9).
   The BT tissue model is already better at its first validation (epoch 4, encoder still frozen: 0.79 vs 0.66),
   so the pathology features are useful even without fine-tuning. Each number is a single seed.
2. **Cell baseline is in the paper's range**: 67.4 val mF1 vs the OCELOT paper's Cell-only DeepLabV3+ (ResNet-34)
   68.9 val. Setups differ (R50, Focal vs Dice, our own post-processing), so this is a sanity check, not a like-for-like comparison.
3. **The main cell error is TC↔BC classification, not localization.** The worst val images (432, 435, 450, kidney)
   contain only TC in the GT. The model finds every nucleus but labels them BC, so per-image mF1 = 0.
   Overall BC precision is 49 % (FP_BC 6650 vs TP_BC 6494). Many of these false BCs are tumor cells.
   Deciding TC vs BC needs tissue-level context (is the cell inside a cancer area?), which is exactly what
   Phase 2 (Pred-to-inter-2) adds.
4. **Post-processing**: the best setting (thr 0.4, min_distance 9) sits on the edge of the prescribed grid
   (min_distance max = 9). mF1 still rises from 7 to 9, so larger values (11, 13) should be tried.
   mF1 collapses for thr ≥ 0.6 because Focal loss produces low-confidence foreground maps (few peaks > 0.6).
5. **Validation is noisy**: tissue val mIoU swings by ±3 points between evaluations 5 epochs apart (see curves).
   The best epoch is selected on val and the post-processing is tuned on val. Both make these val numbers optimistic.
6. **Tissue failure modes**: the per-image mIoU (76.9) is far below the dataset mIoU (83.2) because a few
   images fail badly. Example: bladder 480, a large CA region predicted mostly as BG. Stomach is the weakest organ
   (59.7 mIoU for both encoders; only 12 val images).

## Proposed next steps

- Phase 2: Pred-to-inter-2 (tissue prob → crop 256² → 64² → 3×3 conv 32 ch → concat to the cell ASPP output). The hook is in place (`model.extra_channels`).
- Run seeds s1 and s2 for the four baselines, to measure seed variance before comparing encoders (≈ 30 min per run).
- Extend the post-processing sweep to min_distance {9, 11, 13} and thr {0.35, 0.4, 0.45}. Try Focal+Dice for cell (`loss.name=focal_dice`).
- Validate every 2 epochs in the second half of training, so the best epoch is chosen more reliably.
- Phase 3 encoders (MoCoV2 and SwAV are a config change: `model.ssl_key`).

