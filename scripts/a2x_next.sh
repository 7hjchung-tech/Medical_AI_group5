#!/usr/bin/env bash
# A-2 next: training-side screening on the adopted tissue-context FiLM (ctxallorgdec), 3 seeds each, then the same
# learning-free evaluation against the original FiLM runs. Needs the a2x_pipeline.sh runs + context maps.
#   tcw15 / tcw20 : focal per-class weight for TC x1.5 / x2 (loss.alpha = [1, w, 1])
#   l4ft          : fine-tune ResNet layer4 only (model.train_trunk_layers = [layer4]); rest of the trunk stays frozen
#   CUDA_VISIBLE_DEVICES=0 nohup bash scripts/a2x_next.sh 0 >> runs/a2x_next_gpu0.log 2>&1 &
#   CUDA_VISIBLE_DEVICES=1 nohup bash scripts/a2x_next.sh 1 >> runs/a2x_next_gpu1.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src TF_CPP_MIN_LOG_LEVEL=3
G=$1
C=configs/A2next/cell_r50bt_frz_ctxallorgdec
E=cell_r50bt_frz_ctxallorgdec
mkdir -p runs

if [ "$G" = 0 ]; then
  printf "%s\n" ${C}_tcw15_s0.yaml ${C}_l4ft_s0.yaml ${C}_tcw20_s1.yaml ${C}_tcw15_s2.yaml ${C}_l4ft_s2.yaml > runs/a2x_next_q0.txt
  bash scripts/run_A2ctx_queue.sh runs/a2x_next_q0.txt
  echo "[$(date)] waiting for the other GPU"
  while true; do
    ok=1
    for v in tcw15 tcw20 l4ft; do for k in 0 1 2; do
      [ -f runs/${E}_${v}_s$k/eval_val/metrics.json ] || ok=0
    done; done
    [ $ok = 1 ] && break
    pgrep -f "a2x_next.sh 1" > /dev/null || { echo "[$(date)] GPU 1 queue ended but some runs are missing -> eval with what exists"; break; }
    sleep 60
  done
  M="ctx=${E}_s0,${E}_s1,${E}_s2"
  for v in tcw15 tcw20 l4ft; do M="$M ${v}=${E}_${v}_s0,${E}_${v}_s1,${E}_${v}_s2"; done
  echo "[$(date)] eval: $M"
  "${PY:-python3}" scripts/a2x_eval.py --methods $M --thr 0.35 0.4 0.45 0.5 --md 9 11 13 15 \
    --out runs/a2x_next_eval.json > runs/a2x_next_eval.log 2>&1 \
    && echo "[$(date)] eval done: runs/a2x_next_eval.log" || echo "[$(date)] FAILED a2x_eval.py (runs/a2x_next_eval.log)"
  touch runs/a2x_next_DONE
else
  printf "%s\n" ${C}_tcw20_s0.yaml ${C}_tcw15_s1.yaml ${C}_l4ft_s1.yaml ${C}_tcw20_s2.yaml > runs/a2x_next_q1.txt
  bash scripts/run_A2ctx_queue.sh runs/a2x_next_q1.txt
  echo "[$(date)] GPU 1 queue finished"
fi
