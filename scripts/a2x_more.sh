#!/usr/bin/env bash
# Queued after a2x_final.sh (started by go_more.sh; waits on its own, so it can be started any time).
# GPU 0: (after a2x_final is DONE) experiment B step 1 = val context maps with tissue TTA, then FiLM / l4ft scored with
#        those maps (no training); then train l4e150_s2; then (all l4e150 done) l4ft vs l4e150 with TTA.
# GPU 1: (after its a2x_final queue) experiment E = layer4 fine-tuning for 150 epochs, seeds 0 and 1.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src TF_CPP_MIN_LOG_LEVEL=3
G=$1
C=configs/A2next/cell_r50bt_frz_ctxallorgdec
E=cell_r50bt_frz_ctxallorgdec
PYX="${PY:-python3}"
GRID="--thr 0.35 0.4 0.45 0.5 --md 9 11 13 15"
mkdir -p runs
seeds() { echo "$1=${E}_$1_s0,${E}_$1_s1,${E}_$1_s2"; }
trained() { for v in "$@"; do for k in 0 1 2; do [ -f runs/${E}_${v}_s$k/eval_val/metrics.json ] || return 1; done; done; }

if [ "$G" = 0 ]; then
  echo "[$(date)] waiting for a2x_final (GPU 0) to finish"
  until [ -f runs/a2x_final_DONE ]; do
    pgrep -f "a2x_final.sh 0" > /dev/null || break
    sleep 60
  done
  if [ ! -f data/ctx/oof_r50bt_frz_ttaval/summary.json ]; then
    echo "[$(date)] B1: val context maps with tissue TTA"
    $PYX scripts/a2x_ctxtta.py --full tissue_r50bt_frz_scr --name oof_r50bt_frz_ttaval || echo "[$(date)] FAILED a2x_ctxtta"
  fi
  if [ -f data/ctx/oof_r50bt_frz_ttaval/summary.json ] && [ ! -f runs/a2x_more_ctxtta.json ]; then
    echo "[$(date)] B1 eval: FiLM and l4ft with the TTA maps"
    $PYX scripts/a2x_eval.py --methods "film=${E}_s0,${E}_s1,${E}_s2" "$(seeds l4ft)" --ctx-dir data/ctx/oof_r50bt_frz_ttaval \
      $GRID --out runs/a2x_more_ctxtta.json > runs/a2x_more_ctxtta.log 2>&1 || echo "[$(date)] FAILED B1 eval"
  fi
  printf "%s\n" ${C}_l4e150_s2.yaml > runs/a2x_more_q0.txt
  bash scripts/run_A2ctx_queue.sh runs/a2x_more_q0.txt
  until trained l4e150; do
    pgrep -f "a2x_more.sh 1" > /dev/null || { echo "[$(date)] GPU 1 ended; some runs missing"; break; }
    sleep 60
  done
  if [ ! -f runs/a2x_more_e150.json ]; then
    echo "[$(date)] E eval: l4ft vs l4e150"
    $PYX scripts/a2x_eval.py --methods "$(seeds l4ft)" "$(seeds l4e150)" $GRID \
      --out runs/a2x_more_e150.json > runs/a2x_more_e150.log 2>&1 || echo "[$(date)] FAILED E eval"
  fi
  touch runs/a2x_more_DONE
  echo "[$(date)] all done"
else
  echo "[$(date)] waiting for the a2x_final GPU 1 queue"
  while pgrep -f "a2x_final.sh 1" > /dev/null; do sleep 60; done
  printf "%s\n" ${C}_l4e150_s0.yaml ${C}_l4e150_s1.yaml > runs/a2x_more_q1.txt
  bash scripts/run_A2ctx_queue.sh runs/a2x_more_q1.txt
  echo "[$(date)] GPU 1 queue finished"
fi
