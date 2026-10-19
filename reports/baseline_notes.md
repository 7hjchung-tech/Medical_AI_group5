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
