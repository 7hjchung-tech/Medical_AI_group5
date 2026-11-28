#!/usr/bin/env bash
# Plan B (no checkpoints from the team lead): rebuild the a-2-ctx pipeline (aug v1, reports/A2ctx_notes.md) on two
# GPUs, then run the learning-free checks (scripts/a2x_eval.py). Started by go_ctx.sh; one process per GPU:
#   CUDA_VISIBLE_DEVICES=0 nohup bash scripts/a2x_pipeline.sh 0 > runs/a2x_gpu0.log 2>&1 &
#   CUDA_VISIBLE_DEVICES=1 nohup bash scripts/a2x_pipeline.sh 1 > runs/a2x_gpu1.log 2>&1 &
#
#   GPU 0: tissue fold 0,1,2 -> (all 6 tissue done) out-of-fold context maps -> cell ctx s0, ctx s2, base s2 -> eval
#   GPU 1: tissue fold 3,4 + full tissue -> cell base s0 -> (maps done) cell ctx s1, base s1
# Same configs as the lead's run_A2ctx.sh v1. Finished runs are skipped and interrupted runs resume (queue runner),
# so after a workspace restart just start it again. Test split is never used.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src TF_CPP_MIN_LOG_LEVEL=3
G=$1
V=configs/A2ctx/v1
CTX=data/ctx/oof_r50bt_frz/summary.json
mkdir -p runs

exp_of() { "${PY:-python3}" -c "import sys; sys.path.insert(0,'src'); from ocelot.utils import load_config; print(load_config('$1')['exp_name'])"; }
finished() { [[ -f runs/$1/DONE && -f runs/$1/eval_val/metrics.json ]]; }

run_q() {  # queue name, config paths...
  local q=runs/a2x_q_$1.txt
  shift
  printf "%s\n" "$@" > "$q"
  bash scripts/run_A2ctx_queue.sh "$q"
  for c in "$@"; do
    e=$(exp_of "$c")
    finished "$e" || { echo "[$(date)] $e did not finish (runs/$e/train.log) -> stop"; touch runs/a2x_FAILED; exit 1; }
  done
}

wait_for() {  # files that must all exist
  echo "[$(date)] waiting for: $*"
  while true; do
    [ -f runs/a2x_FAILED ] && { echo "[$(date)] the other GPU stopped with an error -> stop"; exit 1; }
    ok=1
    for f in "$@"; do [ -e "$f" ] || ok=0; done
    [ $ok = 1 ] && return 0
    sleep 60
  done
}

TISSUE_DONE=""
for e in tissue_r50bt_frz_f0 tissue_r50bt_frz_f1 tissue_r50bt_frz_f2 tissue_r50bt_frz_f3 tissue_r50bt_frz_f4 tissue_r50bt_frz_scr; do
  TISSUE_DONE="$TISSUE_DONE runs/$e/DONE"
done
CELL_DONE=""
for e in cell_r50bt_frz_scr cell_r50bt_frz_s1 cell_r50bt_frz_s2 \
         cell_r50bt_frz_ctxallorgdec_s0 cell_r50bt_frz_ctxallorgdec_s1 cell_r50bt_frz_ctxallorgdec_s2; do
  CELL_DONE="$CELL_DONE runs/$e/eval_val/metrics.json"
done

if [ "$G" = 0 ]; then
  run_q t0 $V/tissue_r50bt_frz_f0.yaml $V/tissue_r50bt_frz_f1.yaml $V/tissue_r50bt_frz_f2.yaml
  wait_for $TISSUE_DONE
  if [ ! -f $CTX ]; then
    echo "[$(date)] building out-of-fold context maps"
    "${PY:-python3}" scripts/make_tissue_ctx.py --source oof --name oof_r50bt_frz --fold-prefix tissue_r50bt_frz_f \
      --full tissue_r50bt_frz_scr || { echo "[$(date)] FAILED make_tissue_ctx"; touch runs/a2x_FAILED; exit 1; }
  fi
  cat $CTX
  rm -f runs/tissue_r50bt_frz_f?/best.pt   # disk: fold models are only needed for the maps (re-creatable)
  run_q c0 $V/cell_r50bt_frz_ctxallorgdec_s0.yaml $V/cell_r50bt_frz_ctxallorgdec_s2.yaml $V/cell_r50bt_frz_s2.yaml
  wait_for $CELL_DONE
  echo "[$(date)] all 6 cell models done -> a2x_eval.py"
  "${PY:-python3}" scripts/a2x_eval.py > runs/a2x_eval.log 2>&1 && echo "[$(date)] eval done: runs/a2x_eval.log" \
    || echo "[$(date)] FAILED a2x_eval.py (see runs/a2x_eval.log)"
  touch runs/a2x_ALL_DONE
else
  run_q t1 $V/tissue_r50bt_frz_f3.yaml $V/tissue_r50bt_frz_f4.yaml configs/A1/tissue_r50bt_frz_scr.yaml
  run_q c1a configs/A1/cell_r50bt_frz_scr.yaml
  wait_for $CTX
  run_q c1b $V/cell_r50bt_frz_ctxallorgdec_s1.yaml $V/cell_r50bt_frz_s1.yaml
  echo "[$(date)] GPU 1 queue finished"
fi
