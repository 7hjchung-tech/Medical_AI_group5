#!/usr/bin/env bash
# Stream B screening: B-1 statistics -> Macenko copies -> train + evaluate every variant (cell and tissue)
# -> reports/stream_b_results.md with the 즉시 공유 verdict.
#
#   REF_A=<id> REF_B=<id> SCREEN="train.epochs_stage2=45" nohup bash scripts/run_stream_b.sh > runs/stream_b.log 2>&1 &
#
# REF_A / REF_B: Macenko reference sample ids (candidates are listed in reports/stain_stats.md after step 1).
# SCREEN: extra --opts for the shortened screening run (seed 0). Leave empty for full length.
# VARIANTS: subset to run, default all. Finished runs (best.pt + eval_val/metrics.json) are skipped.
#
# Baseline v1 (cell_r50bt_s0 / tissue_r50bt_s0) must already be in runs/ for the comparison.
# If SCREEN shortens training, also train a baseline with the same SCREEN settings, otherwise the comparison
# is not "one change only": set BASELINE_SCREEN=1 to train it as cell_r50bt_screen_s0 / tissue_r50bt_screen_s0.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
VARIANTS=${VARIANTS:-"cj0 cjstrong hed hedstrong randstainna macA macB"}
SCREEN=${SCREEN:-}

[ -f configs/stain/randstainna_train.yaml ] || python scripts/stain_stats.py
for X in A B; do
  ref_var="REF_$X"; ref=${!ref_var:-}
  if [[ " $VARIANTS " == *" mac$X "* ]] && [ ! -f data/macenko_ref$X/macenko.json ]; then
    [ -n "$ref" ] || { echo "set $ref_var (see reports/stain_stats.md)"; exit 1; }
    python scripts/stain_normalize.py --ref "$ref" --out data/macenko_ref$X
  fi
done

run() {  # $1 config, $2 exp name
  local cfg=$1 exp=$2
  if [ -f runs/$exp/eval_val/metrics.json ]; then echo "skip $exp"; return; fi
  local resume=""; [ -f runs/$exp/last.pt ] && resume="--resume"
  python -m ocelot.engine.train --config "$cfg" $resume --opts exp_name=$exp $SCREEN
  local extra=""; [[ $cfg == *cell* ]] && extra="--sweep --diagnostics"
  python -m ocelot.engine.evaluate --config "$cfg" --opts exp_name=$exp $SCREEN $extra --figures 0
  rm -f runs/$exp/last.pt   # disk is small (CLAUDE.md): keep best.pt only
}

if [ "${BASELINE_SCREEN:-0}" = 1 ]; then
  for t in cell tissue; do run configs/${t}_r50bt.yaml ${t}_r50bt_screen_s0; done
fi
for v in $VARIANTS; do
  for t in tissue cell; do run configs/stream_b/${t}_r50bt_$v.yaml ${t}_r50bt_${v}_s0; done
  # refresh the table after every variant, so a passing variant can be shared right away
  if [ "${BASELINE_SCREEN:-0}" = 1 ]; then
    python scripts/compare_stream_b.py --variants $VARIANTS --baseline-tag screen
  else
    python scripts/compare_stream_b.py --variants $VARIANTS
  fi
done
