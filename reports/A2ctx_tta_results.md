# A-2 tissue-context FiLM + TTA · 후처리 · seed 앙상블 (val)

질문: 채택된 tissue-context FiLM(`cell_r50bt_frz_ctxallorgdec`)을 다시 학습하지 않고, 예측 방식(TTA, seed 앙상블)과
후처리(threshold, min_distance)만 바꾸면 점수가 더 오르는가? 대가는 없는가?

![tissue-context FiLM + TTA · seed 앙상블 · 후처리](figures/A2ctx_tta_inference.png)

## 결론

- TTA + min_distance 13 + seed 3개 앙상블: **val mF1 71.09 → 73.14 (+2.05)**. 모델 재학습 없음.
- TTA만: 71.09 → 72.10 (+1.01). seed 3개 모두 상승, 6개 장기 모두 평균 상승(seed별 최저 −0.1).
- 앙상블 없이 TTA + min_distance 13: 72.26 (+1.17).
- 후처리는 거의 모든 경우 threshold 0.4, min_distance 13이 골라짐(지금 설정은 0.4, 9).
- 대가: CA에서 50 µm 넘게 떨어진 TC와 CA가 없는 패치의 TC는 기준 모델보다 덜 찾음(seed당 72개, 134개). CA 경계 바로 밖과 budding 후보는 유지됨.

## 설정

- 모델: `reports/A2ctx_notes.md`의 aug v1 설정 그대로(`configs/A2ctx/v1`, `configs/A1`), `scripts/a2x_pipeline.sh`로 tissue fold 5개 +
  전체 tissue 1개 → out-of-fold 맥락 지도 → cell 기준 3 seed + tissue-context FiLM 3 seed를 다시 학습(RTX 3090 2장).
- 재현: 기준 69.11 (69.45 / 69.04 / 68.84; 보고 69.05), tissue-context FiLM 71.09 (70.04 / 72.04 / 71.18; 보고 71.23).
- 평가: `scripts/a2x_eval.py`, val 137장, test 사용 안 함.
  - **TTA**: 0·90·180·270도 회전 × 좌우 뒤집기 8가지로 예측한 softmax를 원래 방향으로 돌려 평균. 맥락 지도도 같은 변환.
  - **seed 앙상블**: seed 3개 모델의 softmax 평균.
  - **run 후처리**: 각 run의 `postprocess.json`(queue sweep, md ≤ 9) 그대로 → val에서 아무것도 고르지 않은 값.
  - **교차 후처리**: threshold 0.3–0.6 × min_distance 7–17을 val 절반(슬라이드 기준 분할)에서 고르고 나머지 절반에서 채점, 양방향 합산.
  - 확률은 `engine/evaluate.infer`와 같은 float16 반올림 후 후처리(그래서 run 후처리 값 = queue 평가 값).

## 1. mF1 (seed 3개 평균)

| 모델 | 방법 | run 후처리 | 교차 후처리 | val 전체로 고름 (참고) |
|---|---|---|---|---|
| 기준 | 단일 | 69.11 | 69.62 | 69.75 |
| 기준 | 단일 + TTA | 70.19 | 70.71 | 70.71 |
| 기준 | seed 앙상블 | – | 70.14 | 70.52 |
| 기준 | seed 앙상블 + TTA | – | 71.21 | 71.21 |
| tissue-context FiLM | 단일 | 71.09 | 71.42 | 71.66 |
| tissue-context FiLM | 단일 + TTA | **72.10** | 72.26 | 72.46 |
| tissue-context FiLM | seed 앙상블 | – | 72.02 | 72.45 |
| tissue-context FiLM | seed 앙상블 + TTA | – | **73.14** | 73.14 |

seed별 (run 후처리, 단일 → 단일 + TTA)

| | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| 기준 | 69.45 → 70.46 (+1.01) | 69.04 → 70.26 (+1.22) | 68.84 → 69.86 (+1.02) |
| tissue-context FiLM | 70.04 → 71.29 (+1.25) | 72.04 → 72.93 (+0.89) | 71.18 → 72.07 (+0.89) |

교차 후처리에서 고른 값: 대부분 threshold 0.4, min_distance 13 (일부 md 11 또는 15, threshold 0.35 또는 0.45).

## 2. 장기별 (run 후처리, seed 평균; 괄호 = seed별 차이)

| 장기 | 기준 | FiLM | FiLM + TTA | TTA 효과 | FiLM + TTA − 기준 |
|---|---|---|---|---|---|
| bladder | 59.26 | 61.05 | 61.81 | +0.76 (+0.8 / +0.8 / +0.6) | +2.55 (+2.4 / +2.4 / +2.8) |
| endometrium | 71.70 | 73.54 | 74.72 | +1.19 (+1.3 / +0.9 / +1.3) | +3.03 (+2.1 / +4.2 / +2.8) |
| head-and-neck | 57.41 | 63.79 | 63.99 | +0.20 (+0.7 / +0.0 / −0.1) | +6.59 (+6.3 / +7.8 / +5.7) |
| kidney | 73.13 | 74.54 | 75.60 | +1.06 (+1.5 / +0.5 / +1.1) | +2.47 (−1.3 / +4.3 / +4.4) |
| prostate | 62.31 | 64.93 | 66.16 | +1.23 (+1.7 / +1.0 / +1.0) | +3.85 (+4.4 / +3.5 / +3.6) |
| stomach | 67.80 | 70.60 | 71.76 | +1.15 (+2.4 / +0.4 / +0.7) | +3.96 (+2.8 / +4.2 / +4.9) |

- 판정 기준 ②(1점 넘게 떨어지는 장기 없음): TTA 효과는 seed별로도 최저 −0.1 → 통과.
- kidney seed 0의 −1.3은 FiLM seed 0 모델 자체(70.04, 세 seed 중 가장 낮음)에서 온 것이고, 같은 seed에서 TTA는 kidney를 +1.5 올림.
  seed 평균으로는 +2.47.

## 3. CA 밖 종양세포: 정답 TC를 찾은 비율 (run 후처리, seed 합)

| 위치 (seed당 정답 TC 수) | 기준 | 기준 + TTA | FiLM | FiLM + TTA |
|---|---|---|---|---|
| CA 안 (15,317) | 79.7% | 80.0% | 82.4% | 82.3% |
| CA 밖 0–20 µm (456) | 50.9% | 50.7% | 54.0% | 52.9% |
| CA 밖 20–50 µm (123) | 33.6% | 33.1% | 33.9% | 33.6% |
| CA 밖 50 µm 이상 (72) | 50.9% | 47.7% | **25.0%** | 21.3% |
| CA 없는 패치 (134) | 75.4% | 82.1% | **62.2%** | 62.7% |
| tissue UNK 구역 (210) | 48.9% | 47.9% | 63.0% | 63.0% |
| budding 후보 (518) | 50.5% | 50.5% | 49.1% | 49.5% |

- 위치는 GT tissue 기준(정답 TC 점 → tissue 좌표, CA 경계까지의 거리).
- budding 후보 = CA가 있는 패치에서 CA 밖 GT TC 중, 15 µm 안의 TC끼리 이은 무리가 4개 이하인 것(ITBCC 2016 정의를 점 라벨로 근사).
  tissue UNK 구역의 TC도 포함.
- 예측 맥락을 쓴 FiLM은 경계 바로 밖 TC를 오히려 더 찾고 budding 후보도 유지. 대가는 CA에서 먼 TC와 CA 없는 패치의 TC(전체 TC의 약 1%).

## 한계

- val만 사용(137장). test에서 같은 폭으로 오를지는 test를 열어야 알 수 있음.
- 추론 계산량: TTA 8배, seed 앙상블까지 24배.
- 재현은 다른 GPU(RTX 3090)라 보고 값과 seed별로 조금 다름(FiLM seed 0이 보고보다 1.7 낮고 seed 1이 1.2 높음).

## 재현

```bash
# 학습 (GPU 2장, 끝난 run은 건너뜀)
CUDA_VISIBLE_DEVICES=0 nohup bash scripts/a2x_pipeline.sh 0 > runs/a2x_gpu0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 nohup bash scripts/a2x_pipeline.sh 1 > runs/a2x_gpu1.log 2>&1 &
# 평가만 (학습된 6개 run이 있을 때)
PYTHONPATH=src python3 scripts/a2x_eval.py > runs/a2x_eval.log 2>&1
```
결과: `runs/a2x_eval.log`, `runs/a2x_eval.json`.
