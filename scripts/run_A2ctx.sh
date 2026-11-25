#!/usr/bin/env bash
# A-2 ctx pipeline: tissue fold models -> out-of-fold context maps -> cell ctx-FiLM queue (single GPU, sequential).
#   nohup bash scripts/run_A2ctx.sh v1 > runs/A2ctx_v1.log 2>&1 &
#   v1   : aug v1 (team default)  configs/A2ctx/v1/,  folds tissue_r50bt_frz_f*,       val tissue tissue_r50bt_frz_scr
#   aug2 : aug v2                 configs/A2ctx/,     folds tissue_r50bt_frz_aug2_f*,  val tissue tissue_r50bt_frz_aug2_scr
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src TF_CPP_MIN_LOG_LEVEL=3
case "${1:-v1}" in
  v1)   CFG=configs/A2ctx/v1; FOLD=tissue_r50bt_frz_f;      FULL=tissue_r50bt_frz_scr;      CTX=oof_r50bt_frz ;;
  aug2) CFG=configs/A2ctx;    FOLD=tissue_r50bt_frz_aug2_f; FULL=tissue_r50bt_frz_aug2_scr; CTX=oof_r50bt_frz_aug2 ;;
  *) echo "usage: $0 v1|aug2"; exit 2 ;;
esac
TAG=${1:-v1}
if [ ! -f data/ctx/$CTX/summary.json ]; then
  ls $CFG/${FOLD}?.yaml > runs/A2ctx_${TAG}_folds_queue.txt
  bash scripts/run_A2ctx_queue.sh runs/A2ctx_${TAG}_folds_queue.txt
  for i in 0 1 2 3 4; do
    [[ -f runs/$FOLD$i/DONE ]] || { echo "[$(date)] fold $i missing"; exit 1; }
  done
  rm -rf runs/${FOLD}?/preds_val
  echo "[$(date)] building out-of-fold context maps $CTX"
  python3 scripts/make_tissue_ctx.py --source oof --name $CTX --fold-prefix $FOLD --full $FULL \
    || { echo "[$(date)] FAILED make_tissue_ctx"; exit 1; }
  rm -f runs/${FOLD}?/best.pt   # disk: fold models are only needed for the maps (re-creatable)
fi
cat data/ctx/$CTX/summary.json
bash scripts/run_A2ctx_queue.sh runs/A2ctx_${TAG}_cell_queue.txt
