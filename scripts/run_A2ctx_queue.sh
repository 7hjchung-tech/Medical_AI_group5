#!/usr/bin/env bash
# A-2 ctx (copy of run_A1.sh; SAVE_PREDS=1 to also save val probs, off by default for disk): train + evaluate the configs listed in a queue file, one at a time (single GPU).
# The queue file is re-read after every run, so configs can be appended while it is running.
# Finished runs (runs/<exp>/DONE + eval_val/metrics.json) are skipped; an interrupted run resumes from last.pt.
#
#   nohup bash scripts/run_A1.sh runs/A1_queue.txt > runs/A1.log 2>&1 &
# queue file: one config path per line (e.g. configs/A1/tissue_r50bt_scr.yaml); '#' lines are ignored.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src TF_CPP_MIN_LOG_LEVEL=3
PY=${PY:-python3}   # `python` may point to an interpreter without torch (go_ctx.sh sets PY)
QUEUE=$1

exp_name() { $PY -c "import sys; sys.path.insert(0,'src'); from ocelot.utils import load_config; print(load_config('$1')['exp_name'])"; }

declare -A FAILED
while true; do
  next=""
  while read -r c; do
    [[ -z "$c" || "$c" == \#* ]] && continue
    exp=$(exp_name "$c")
    [[ -f "runs/$exp/eval_val/metrics.json" && -f "runs/$exp/DONE" ]] && continue
    [[ -n "${FAILED[$c]:-}" ]] && continue
    next=$c; break
  done < "$QUEUE"
  [[ -z "$next" ]] && break
  c=$next; exp=$(exp_name "$c")
  if [ ! -f "runs/$exp/DONE" ]; then
    echo "[$(date)] train $exp ($c)"
    if $PY -m ocelot.engine.train --config "$c" --resume; then
      touch "runs/$exp/DONE"
      rm -f "runs/$exp/last.pt"   # keep best.pt only
    else
      echo "[$(date)] FAILED train $exp (see runs/$exp/train.log)"; FAILED[$c]=1; continue
    fi
  fi
  echo "[$(date)] evaluate $exp"
  sweep=""; [[ $(basename "$c") == cell_* ]] && sweep="--sweep"
  if ! $PY -m ocelot.engine.evaluate --config "$c" $sweep --figures 0 ${SAVE_PREDS:+--save-preds}; then
    echo "[$(date)] FAILED eval $exp"; FAILED[$c]=1
  fi
done
echo "[$(date)] queue empty"
