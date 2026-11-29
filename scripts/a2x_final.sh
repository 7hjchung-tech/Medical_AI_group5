#!/usr/bin/env bash
# A-2 final round on the tissue-context FiLM (2 GPUs). Started by go_final.sh:
#   CUDA_VISIBLE_DEVICES=0 nohup bash scripts/a2x_final.sh 0 >> runs/a2x_final_gpu0.log 2>&1 &
#   CUDA_VISIBLE_DEVICES=1 nohup bash scripts/a2x_final.sh 1 >> runs/a2x_final_gpu1.log 2>&1 &
# GPU 0: eval1  original FiLM vs layer4 fine-tuning (l4ft) vs TC weight x1.5 (tcw15): TTA / ensemble / post-process /
#               per organ / tumour cells outside CA                                   (no training)
#        mix    6-model ensemble = original FiLM 3 + l4ft 3 (ensembles only)          (no training)
#        train  l4c768_s0, then (all training done) eval2: l4ft vs l34ft vs l4c768
# GPU 1: train  l34ft (layer3 + layer4) s0 s1 s2, l4c768 (layer4 + crop 768) s1 s2
# Finished steps are skipped when started again (json / DONE files).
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
  if [ ! -f runs/a2x_final_eval1.json ]; then
    echo "[$(date)] eval1: original FiLM vs l4ft vs tcw15"
    $PYX scripts/a2x_eval.py --methods "film=${E}_s0,${E}_s1,${E}_s2" "$(seeds l4ft)" "$(seeds tcw15)" $GRID \
      --out runs/a2x_final_eval1.json > runs/a2x_final_eval1.log 2>&1 || echo "[$(date)] FAILED eval1"
  fi
  if [ ! -f runs/a2x_final_mix.json ]; then
    echo "[$(date)] mix: 6-model ensemble"
    $PYX scripts/a2x_eval.py --methods "mix6=${E}_s0,${E}_s1,${E}_s2,${E}_l4ft_s0,${E}_l4ft_s1,${E}_l4ft_s2" \
      --ens-only mix6 $GRID --out runs/a2x_final_mix.json > runs/a2x_final_mix.log 2>&1 || echo "[$(date)] FAILED mix"
  fi
  printf "%s\n" ${C}_l4c768_s0.yaml > runs/a2x_final_q0.txt
  bash scripts/run_A2ctx_queue.sh runs/a2x_final_q0.txt
  echo "[$(date)] waiting for GPU 1 training"
  until trained l34ft l4c768; do
    pgrep -f "a2x_final.sh 1" > /dev/null || { echo "[$(date)] GPU 1 ended; some runs missing -> eval with what exists"; break; }
    sleep 60
  done
  if [ ! -f runs/a2x_final_eval2.json ]; then
    echo "[$(date)] eval2: l4ft vs l34ft vs l4c768"
    $PYX scripts/a2x_eval.py --methods "$(seeds l4ft)" "$(seeds l34ft)" "$(seeds l4c768)" $GRID \
      --out runs/a2x_final_eval2.json > runs/a2x_final_eval2.log 2>&1 || echo "[$(date)] FAILED eval2"
  fi
  touch runs/a2x_final_DONE
  echo "[$(date)] all done"
else
  printf "%s\n" ${C}_l34ft_s0.yaml ${C}_l34ft_s1.yaml ${C}_l34ft_s2.yaml ${C}_l4c768_s1.yaml ${C}_l4c768_s2.yaml \
    > runs/a2x_final_q1.txt
  bash scripts/run_A2ctx_queue.sh runs/a2x_final_q1.txt
  echo "[$(date)] GPU 1 queue finished"
fi
