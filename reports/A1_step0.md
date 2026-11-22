# A-1 Step 0: environment check + screening protocol (2026-11-22)

## Baseline v1 reference point
- No git tag exists (none created). Baseline runs `tissue_r50bt_s0` / `cell_r50bt_s0` were trained at
  `95611d6` ([step 7] training engine; `cell_r50bt_s0` recorded as `-dirty`). Results report: `5e4173e`.
- Setting: DeepLabV3+ OS16, stage 1 = 5 epochs (encoder frozen), stage 2 = 95 epochs (encoder lr × 0.1),
  bs 8, 512 crop, fp16 AMP, AdamW lr 1e-4, val every 5 epochs, train-set mean/std normalization.
- Baseline cost (RTX 2080 Ti): ~10 s/epoch, ~20 min/run, peak 3.3 GiB (8.95 GiB in the first epoch, cudnn benchmark).
- Val: tissue mIoU 83.21, cell mF1 67.40 (BC precision 49.4 %).

## Environment (this run)
- GPU: **Tesla V100-SXM2 16 GB** (idle). Not the 2080 Ti used for baseline v1.
- The pod image now ships torch 2.12.1+cu130, which has no sm_70 kernels. torch 2.5.1+cu124 / torchvision 0.20.1
  (requirements.txt) were installed with `pip install --user`; run everything with `python3` (3.10;
  `python` is 3.11 without torch).
- timm 0.9.2: no `dynamic_img_size`, no `forward_intermediates` → ViT pos-embed resampling and
  block-output extraction are implemented by hand (`resample_abs_pos_embed`).
- RAM 32 GiB, 8 CPU, persistent disk 30 GB (25 GB free).
- Lunit weights (md5): BT e5621a23…, MoCoV2 54f7a12b…, SwAV b817e5e2…, DINO ViT-S/16 8dbbdae7…, ViT-S/8 5b6d6262….
  MoCoV2 / SwAV load into the R50 trunk with no missing / unexpected keys.
- Stream B shared evaluation tool: not on main (no fetch possible from this shell: no GitHub credentials).
  Raw val probabilities are saved per run (`evaluate.py --save-preds` → `runs/<exp>/preds_val/*.npz`,
  fp16; cell = TC, BC channels; tissue = CA channel) for later re-evaluation.

## Screening protocol
- One run costs ~20 min on this GPU, so the **full baseline schedule (5 + 95 epochs) is kept** for screening;
  no epoch reduction is needed to finish in time.
- The reference point is re-trained under the same protocol on this GPU (`*_r50bt_scr`), and all A-1 runs are
  compared to it, not to the baseline v1 numbers.
- Seed 0, `aug_version: v1` (baseline augmentation) for every run in this batch.
- Runs execute sequentially (16 GB GPU) via `scripts/run_A1.sh runs/A1_queue.txt`.
- Order: Step 1 R50 tissue ×3 → cell ×3, Step 2 ViT tissue block combos ×4 → cell top-2, Step 3 freeze runs.
