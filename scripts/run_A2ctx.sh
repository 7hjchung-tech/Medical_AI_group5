#!/usr/bin/env bash
# A-2 ctx pipeline: wait for the 5 tissue fold models -> out-of-fold context maps -> cell ctx-FiLM queue.
#   nohup bash scripts/run_A2ctx.sh > runs/A2ctx.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src TF_CPP_MIN_LOG_LEVEL=3
for i in 0 1 2 3 4; do
  until [[ -f runs/tissue_r50bt_frz_aug2_f$i/DONE && -f runs/tissue_r50bt_frz_aug2_f$i/eval_val/metrics.json ]]; do sleep 60; done
done
rm -rf runs/tissue_r50bt_frz_aug2_f*/preds_val       # disk: fold val preds are not needed
if [ ! -f data/ctx/oof_r50bt_frz_aug2/summary.json ]; then
  echo "[$(date)] building out-of-fold context maps"
  python3 scripts/make_tissue_ctx.py --source oof || { echo "[$(date)] FAILED make_tissue_ctx"; exit 1; }
fi
cat data/ctx/oof_r50bt_frz_aug2/summary.json
bash scripts/run_A2ctx_queue.sh runs/A2ctx_cell_queue.txt
