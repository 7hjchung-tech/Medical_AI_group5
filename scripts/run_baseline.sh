#!/usr/bin/env bash
# Step 8/9: train the 4 baseline experiments sequentially (single GPU), then evaluate on val.
# Safe to re-run after a crash / pod restart: finished experiments (runs/<exp>/DONE) are skipped and an
# interrupted one resumes from runs/<exp>/last.pt.
#
#   nohup bash scripts/run_baseline.sh > runs/baseline.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src TF_CPP_MIN_LOG_LEVEL=3
mkdir -p runs

CONFIGS=(tissue_r50bt cell_r50bt tissue_r50imagenet cell_r50imagenet)

exp_name() { python3 -c "import sys; sys.path.insert(0,'src'); from ocelot.utils import load_config; print(load_config('configs/$1.yaml')['exp_name'])"; }

for c in "${CONFIGS[@]}"; do
  exp=$(exp_name "$c")
  if [ -f "runs/$exp/DONE" ]; then echo "[$(date)] skip $exp (DONE)"; continue; fi
  echo "[$(date)] train $exp"
  if python3 -m ocelot.engine.train --config "configs/$c.yaml" --resume; then
    touch "runs/$exp/DONE"
    rm -f "runs/$exp/last.pt"   # persistent disk is small: keep best.pt only
  else
    echo "[$(date)] FAILED $exp (see runs/$exp/train.log); continuing with next"
  fi
done

for c in "${CONFIGS[@]}"; do
  exp=$(exp_name "$c")
  [ -f "runs/$exp/DONE" ] || continue
  echo "[$(date)] evaluate $exp"
  if [[ $c == cell_* ]]; then
    python3 -m ocelot.engine.evaluate --config "configs/$c.yaml" --sweep --figures 3
  else
    python3 -m ocelot.engine.evaluate --config "configs/$c.yaml" --figures 3
  fi
done
echo "[$(date)] all done"
