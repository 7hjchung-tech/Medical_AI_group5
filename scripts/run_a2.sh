#!/usr/bin/env bash
# A-2 (organ FiLM) experiment runner. Run from the repo root, ideally with nohup:
#   nohup bash scripts/run_a2.sh fast > runs/a2_fast.log 2>&1 &      # B0 + screening at once (2 GPUs: 3 jobs each)
#   nohup bash scripts/run_a2.sh b0 > runs/a2_b0.log 2>&1 &          # B0: baseline (FiLM off), seed 0
#   bash scripts/run_a2.sh check                                       # tests + zero-init check against B0
#   nohup bash scripts/run_a2.sh screen > runs/a2_screen.log 2>&1 &  # A2-1, A2-2 (eps 0.3, 1.0), A2-3 (p 0), K2
#   nohup bash scripts/run_a2.sh select kidney,head-and-neck > runs/a2_select.log 2>&1 &   # A2-4 (organs from A2-0)
#   nohup bash scripts/run_a2.sh seeds filme01 "" > runs/a2_seeds.log 2>&1 &              # F1: seeds 1, 2 of B0 + best
#        (2nd arg = tag of the best setting, 3rd = its --opts, e.g.  seeds filme03 "model.organ_film.eps=0.3")
#   python scripts/a2_summary.py                                       # results table (markdown)
# Each job = train (--resume, so an interrupted job continues) -> evaluate --sweep -> evaluate --organ-mode unknown
# (FiLM only) -> delete last.pt. Finished jobs (runs/<exp>/eval_val/metrics.json exists) are skipped.
# Two visible GPUs -> two queues in parallel; one GPU -> one queue. Per-job logs: runs/a2_<exp>.log
set -u
set -f  # no glob expansion: organ lists like [kidney,head-and-neck] must reach --opts as written
export PYTHONPATH=src
mkdir -p runs
NGPU=$(python -c "import torch; print(torch.cuda.device_count())")
FILM=configs/cell_r50bt_film.yaml
BASE=configs/cell_r50bt.yaml
IFS=',' read -r -a VISIBLE <<< "${CUDA_VISIBLE_DEVICES:-}"
phys() { if [ "${#VISIBLE[@]}" -gt 0 ] && [ -n "${VISIBLE[0]}" ]; then echo "${VISIBLE[$1]}"; else echo "$1"; fi; }

run_one() {  # gpu exp config [opts...]
  local gpu exp=$2 cfg=$3
  gpu=$(phys "$1")
  shift 3
  if [ -f "runs/$exp/eval_val/metrics.json" ]; then echo "skip $exp (already evaluated)"; return 0; fi
  CUDA_VISIBLE_DEVICES=$gpu python -m ocelot.engine.train --config "$cfg" --resume --opts "exp_name=$exp" "$@" || return 1
  CUDA_VISIBLE_DEVICES=$gpu python -m ocelot.engine.evaluate --config "$cfg" --sweep --figures 0 \
    --opts "exp_name=$exp" "$@" || return 1
  if [ "$cfg" = "$FILM" ]; then
    CUDA_VISIBLE_DEVICES=$gpu python -m ocelot.engine.evaluate --config "$cfg" --organ-mode unknown --figures 0 \
      --opts "exp_name=$exp" "$@" || return 1
  fi
  rm -f "runs/$exp/last.pt"
}

queue() {  # gpu job...   job = "exp|config|opts"
  local gpu=$1
  shift
  for job in "$@"; do
    IFS='|' read -r exp cfg opts <<< "$job"
    echo "$(date '+%m-%d %H:%M') start  $exp (GPU $gpu)"
    # shellcheck disable=SC2086  # opts is intentionally split into separate --opts items
    if run_one "$gpu" "$exp" "$cfg" $opts >> "runs/a2_${exp}.log" 2>&1; then
      echo "$(date '+%m-%d %H:%M') done   $exp"
    else
      echo "$(date '+%m-%d %H:%M') FAILED $exp -> see runs/a2_${exp}.log"
    fi
  done
}

dispatch() {
  if [ "$NGPU" -ge 2 ] && [ "$#" -ge 2 ]; then
    local a=() b=() i=0
    for j in "$@"; do
      if [ $((i % 2)) -eq 0 ]; then a+=("$j"); else b+=("$j"); fi
      i=$((i + 1))
    done
    queue 0 "${a[@]}" &
    queue 1 "${b[@]}" &
    wait
  else
    queue 0 "$@"
  fi
}

case "${1:-}" in
  b0)
    dispatch "cell_r50bt_s0|$BASE|" ;;
  check)
    python -m pytest tests -q || exit 1
    [ -f runs/cell_r50bt_s0/best.pt ] || { echo "run 'b0' first (needs runs/cell_r50bt_s0/best.pt)"; exit 1; }
    python -m ocelot.engine.evaluate --config "$FILM" --init-check --ckpt runs/cell_r50bt_s0/best.pt --figures 0 \
      --opts exp_name=cell_r50bt_film_initcheck || exit 1
    python - << 'EOF'
import json
a = json.load(open("runs/cell_r50bt_s0/eval_val/metrics.json"))["mf1"]
b = json.load(open("runs/cell_r50bt_film_initcheck/eval_val_initcheck/metrics.json"))["mf1"]
print(f"B0 mF1 {a:.6f} | FiLM zero-init mF1 {b:.6f} ->", "PASS (identical)" if abs(a - b) < 1e-9 else "FAIL: check the FiLM code")
EOF
    ;;
  fast)
    dispatch \
      "cell_r50bt_s0|$BASE|" \
      "cell_r50bt_filme01_s0|$FILM|" \
      "cell_r50bt_filme03_s0|$FILM|model.organ_film.eps=0.3" \
      "cell_r50bt_filme10_s0|$FILM|model.organ_film.eps=1.0" \
      "cell_r50bt_filmp0_s0|$FILM|model.organ_film.dropout_p=0" \
      "cell_r50bt_filmshuf_s0|$FILM|model.organ_film.shuffle_seed=0" ;;
  screen)
    dispatch \
      "cell_r50bt_filme01_s0|$FILM|" \
      "cell_r50bt_filme03_s0|$FILM|model.organ_film.eps=0.3" \
      "cell_r50bt_filme10_s0|$FILM|model.organ_film.eps=1.0" \
      "cell_r50bt_filmp0_s0|$FILM|model.organ_film.dropout_p=0" \
      "cell_r50bt_filmshuf_s0|$FILM|model.organ_film.shuffle_seed=0" ;;
  select)
    [ -n "${2:-}" ] || { echo "usage: bash scripts/run_a2.sh select kidney,head-and-neck"; exit 1; }
    dispatch "cell_r50bt_filmsel_s0|$FILM|model.organ_film.organs=[${2}]" ;;
  seeds)
    [ -n "${2:-}" ] || { echo "usage: bash scripts/run_a2.sh seeds <tag> \"<opts of the best setting>\""; exit 1; }
    tag=$2
    opts=${3:-}
    dispatch \
      "cell_r50bt_s1|$BASE|seed=1" \
      "cell_r50bt_s2|$BASE|seed=2" \
      "cell_r50bt_${tag}_s1|$FILM|seed=1 $opts" \
      "cell_r50bt_${tag}_s2|$FILM|seed=2 $opts" ;;
  day2)  # 11/23: F1 seeds of B0 + top screening setting (A2-3, p 0), A2-4 on top of it, A2-5 (FiLM lr x100)
    [ -n "${2:-}" ] || { echo "usage: bash scripts/run_a2.sh day2 kidney   (A2-4 organs)"; exit 1; }
    dispatch \
      "cell_r50bt_s1|$BASE|seed=1" \
      "cell_r50bt_filmp0_s1|$FILM|seed=1 model.organ_film.dropout_p=0" \
      "cell_r50bt_s2|$BASE|seed=2" \
      "cell_r50bt_filmp0_s2|$FILM|seed=2 model.organ_film.dropout_p=0" \
      "cell_r50bt_filmp0sel_s0|$FILM|model.organ_film.dropout_p=0 model.organ_film.organs=[${2}]" \
      "cell_r50bt_filme01lr100_s0|$FILM|model.organ_film.lr_mult=100" ;;
  *)
    sed -n '2,17p' "$0"
    exit 1 ;;
esac
