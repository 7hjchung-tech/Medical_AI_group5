## Conclusions (single seed, val — treat ≤ 1–2 point gaps as noise)

**Reference check.** The re-run reference reproduces baseline v1: tissue 83.15 vs 83.21 (same best epoch 84),
cell 66.47 vs 67.40 (within seed/GPU noise).

### Q1. R50: BT vs MoCoV2 vs SwAV (full FT)
- Tissue: **BT is best** (83.15). MoCoV2 80.63, SwAV 80.86 (−2.3 to −2.5).
  MoCoV2 peaks at the end of stage 1 (epoch 4, frozen encoder, 80.6) and *drops* to 71–79 once the encoder is
  fine-tuned: full FT hurts it.
- Cell: **MoCoV2 is best** (68.74, +2.27) with higher BC precision (55.9 vs 49.1), SwAV worst (64.07).
- No SSL method wins both tasks under full FT. SwAV is worst on cell and not better on tissue → drop it.

### Q2. ViT-S/16 (DINO): which blocks for low/high
- Tissue: every combo with **high = block 12** lands at 82.3–82.6 (b4-12 82.59, b6-12 82.49, b8-12 82.33); the
  low block (4/6/8) barely matters. **high = block 8 is clearly worse** (b4-8: 80.18, −2.4): the deep block carries
  the tissue semantics.
- Cell (top-2 combos): b4-12 68.42, b6-12 68.40 — identical. Both have the **highest BC precision** of all runs
  (58.1 / 56.9 vs 49.1 for R50-BT FT), i.e. fewer BC false positives, at lower BC recall.
- Full-FT ViT vs full-FT R50-BT: tissue −0.6 (noise level), cell +2.0.

### Q3. Frozen encoder vs full FT — and why ViT trails R50
| | R50-BT FT → frozen | ViT-S/16 b4-12 FT → frozen |
|---|---|---|
| tissue mIoU | 83.15 → **84.29** (+1.1) | 82.59 → 80.64 (−2.0) |
| cell mF1 | 66.47 → **69.41** (+2.9) | 68.42 → 66.09 (−2.3) |

- **Freezing R50-BT helps on both tasks** and its val curve is much steadier (tissue 83.4–84.3 over the last
  50 epochs vs 79.5–83.1 with FT). With 400 training images, fine-tuning the R50 (lr 1e-5, BN statistics updated)
  overfits / drifts away from the pathology features. The same effect explains MoCoV2's stage-1 peak.
- **Freezing ViT hurts on both tasks.** So the ViT gap is a **representation** gap, not a fine-tuning gap:
  the off-the-shelf DINO ViT-S/16 tokens (stride 16, no stride-4 detail — the low map is upsampled from 1/16)
  are weaker than R50-BT's multi-scale features; full FT recovers most of it for tissue and beats R50-BT-FT on cell,
  but not R50-BT-frozen.
- Frozen runs are also cheaper: 23 min vs 36–39 min, peak memory ~1.1 GiB vs 2.5–3.2 GiB.

### Recommendation for A-2 (organ FiLM)
**Lunit R50-BT with the encoder frozen (`model.freeze_encoder: true`)** — best on both tasks
(tissue 84.29, cell 69.41, BC precision 55.1), most stable curve, cheapest, and unchanged interface
(`low` 256 ch / `high` 2048 ch, ASPP and later untouched).
Configs: `configs/A1/{tissue,cell}_r50bt_frz_scr.yaml`. Checkpoints: `runs/{tissue,cell}_r50bt_frz_scr/best.pt`.
Caveat: +1.1 / +2.9 from one seed; confirm with 3 seeds before treating it as the new baseline.

### Next-week candidates
1. Seeds ×3 for R50-BT frozen vs FT (both tasks) — confirm the freeze effect.
2. Partial freezing / gentler FT for R50: freeze through layer3, or encoder lr ×0.01, or `freeze_encoder_bn: true`.
3. MoCoV2 frozen (it peaked while frozen; best cell under FT).
4. ViT with `layer_decay` (0.65–0.75) or a longer stage 1 — the hook exists, default off.
5. ViT-S/8 (stride-8 tokens give finer low-level detail): memory measured, trunk fwd+bwd bs 8 @512 = 5.6 GiB,
   bs 1 @1024 = 2.9 GiB on V100 16 GB → feasible; ~4× tokens, so ~3–4× slower. Needs a stride-16 downsample for
   `high` (the neck currently supports patch 16 only for `high`).
6. Post-processing: every cell run picks thr 0.4 / min_distance 9 — the edge of the grid; extend to 11, 13.
7. A1-4 (per-block linear-probe curve) was not run (time).

### aug v2 (HED stain jitter + random scale 0.8–1.25), 2026-11-24
- Effect is within seed noise: |Δ| ≤ 0.4 for 6 of 8 paired configs (cell +0.10 / +0.13 / +0.18, tissue +0.06 / +0.38 / −0.18).
  Two drops: MoCoV2-FT cell −1.56 (BC precision 55.9 → 51.6), R50-BT-FT tissue −0.77.
- The data-scarcity hypothesis is **not** supported for this kind of aug: v2 does not close the frozen-vs-FT gap
  (R50-BT cell FT 66.57 vs frozen 69.54; tissue 82.38 vs 84.35). Over-fitting of the encoder under full FT
  is not cured by more photometric/scale diversity — freezing remains the bigger lever.
- BC precision does not improve with v2 (it drops slightly in 4/4 cell configs): BC false positives are not a
  stain-variation problem.
- New: MoCoV2 frozen (v2 only) — cell 69.14 (BC P 56.8) / tissue 82.47. Cell ≈ R50-BT frozen, tissue −1.9.
- Recommendation for A-2 unchanged: R50-BT frozen. aug v2 is neutral, so either version is fine; keep v1 for
  comparability unless seeds ×3 show a consistent v2 gain.
- Caveat: single seed; the stronger augs (elastic, mixup/cutmix, multi-organ stain normalisation) are untested.

### Shared-record lines (Notion 「공유 기록」)
```
2026-11-22 · A-1 · R50-BT frozen encoder (seed0, aug v1) · val mF1 69.41 / mIoU 84.29 · configs/A1/{cell,tissue}_r50bt_frz_scr.yaml · runs/{cell,tissue}_r50bt_frz_scr/best.pt
2026-11-22 · A-1 · R50-BT full FT re-run ref (seed0, aug v1) · val mF1 66.47 / mIoU 83.15 · configs/A1/{cell,tissue}_r50bt_scr.yaml · runs/{cell,tissue}_r50bt_scr/best.pt
2026-11-22 · A-1 · R50-MoCoV2 full FT (seed0, aug v1) · val mF1 68.74 / mIoU 80.63 · configs/A1/{cell,tissue}_r50moco_scr.yaml · runs/{cell,tissue}_r50moco_scr/best.pt
2026-11-22 · A-1 · ViT-S/16 DINO b4-12 full FT (seed0, aug v1) · val mF1 68.42 / mIoU 82.59 · configs/A1/{cell,tissue}_vits16_b4-12_scr.yaml · runs/{cell,tissue}_vits16_b4-12_scr/best.pt
2026-11-24 · A-1 · R50-BT frozen encoder (seed0, aug v2) · val mF1 69.54 / mIoU 84.35 · configs/A1/aug2/{cell,tissue}_r50bt_frz_aug2_scr.yaml · runs/{cell,tissue}_r50bt_frz_aug2_scr/best.pt
2026-11-24 · A-1 · R50-MoCoV2 frozen encoder (seed0, aug v2) · val mF1 69.14 / mIoU 82.47 · configs/A1/aug2/{cell,tissue}_r50moco_frz_aug2_scr.yaml · runs/{cell,tissue}_r50moco_frz_aug2_scr/best.pt
```
