# Stream D — Cell head 분리 실험 결과

## 실험 목적과 공통 기준

Stream D는 세포 검출 위치와 TC/BC 분류 성능을 분리해 보고, 원판 반지름·TC loss 가중치·후처리를 비교한다. 학습 및 선택에는 train/val만 사용하며 test split은 사용하지 않는다.

| 항목 | 기준 |
|---|---|
| 데이터 | OCELOT 2023, train 400 / val 137 |
| encoder | Lunit ResNet-50 BT |
| seed | 0 |
| D-1 비교 | 기존 3-class softmax vs objectness 1ch + conditional class 2ch |
| 공식 cell F1 | TC/BC class-aware, 15 px 매칭 |
| 공통 학습 설정 | 5 epoch encoder freeze + 95 epoch full fine-tune; batch 8; AMP fp16; train-stat normalization; augmentation on |
| checkpoint 선택 | 고정 validation 설정(threshold 0.5, min_distance 5)에서 최고 mF1 checkpoint를 선택한 뒤 postprocess sweep |
| D-4 | D-3 weight 1.5 checkpoint를 재학습 없이 평가 |

아래 성능 수치는 모두 백분율(%)이며, 변화량은 percentage point(pp)로 적었다. 델타는 반올림 전 값으로 계산하고 표의 수치는 소수점 둘째 자리까지 표시했다.

## D-1 — 3ch softmax vs split head

### 비교 요약

보고서에 기록된 baseline과 같은 GPU에서 다시 평가한 baseline을 함께 표시했다. split head와 직접 비교할 때는 같은 GPU의 3ch baseline을 기준으로 삼는다.

| 모델 | best epoch | 후처리 (threshold, min_distance) | TC F1 | BC F1 | **mF1** | TC P / R | BC P / R | FP_BC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3ch softmax baseline (기존 보고서) | 69 | 0.4, 9 | 74.51 | 60.29 | **67.40** | 76.22 / 72.88 | 49.41 / 77.31 | 6,650 |
| 3ch softmax baseline (이번 GPU) | 69 | 0.4, 9 | 73.63 | 59.21 | **66.42** | 74.59 / 72.69 | 49.52 / 73.60 | 6,301 |
| objectness + class split (이번 GPU) | 94 | 0.4, 9 | 66.29 | 54.46 | **60.38** | 65.28 / 67.32 | 44.70 / 69.68 | 7,241 |
| split − 같은 GPU baseline |  |  | −7.34 pp | −4.74 pp | **−6.04 pp** |  | −4.82 / −3.92 pp | +940 |

새 evaluator의 localization/classification 분해 지표는 같은 GPU에서 다시 평가한 baseline과 split head에 대해 비교한다.

| 모델 | class-agnostic detection F1 | matched class accuracy |
|---|---:|---:|
| 3ch softmax baseline (이번 GPU) | 81.94 | 82.86 |
| objectness + class split (이번 GPU) | 75.55 | 81.38 |
| split − baseline | −6.40 pp | −1.49 pp |

### Validation mF1 후처리 sweep

세 sweep 모두 최고점은 threshold 0.4, min_distance 9였다. 기존 보고서 baseline은 67.40, 이번 GPU baseline은 66.42, split head는 60.38이었다.

**기존 보고서의 3ch baseline (mF1 %)**

| threshold \ min_distance |     3 |     5 |     7 |         9 |
| -----------------------: | ----: | ----: | ----: | --------: |
|                      0.3 | 58.92 | 62.39 | 64.65 |     65.36 |
|                      0.4 | 62.92 | 65.38 | 66.91 | **67.40** |
|                      0.5 | 63.43 | 64.47 | 65.19 |     65.38 |
|                      0.6 | 44.06 | 44.19 | 44.26 |     44.27 |
|                      0.7 | 13.93 | 13.93 | 13.93 |     13.93 |

**이번 GPU의 3ch baseline (mF1 %)**

| threshold \ min_distance | 3 | 5 | 7 | 9 |
| -----------------------: | --: | --: | --: | --: |
| 0.3 | 58.14 | 61.49 | 63.74 | 64.49 |
| 0.4 | 62.29 | 64.44 | 65.96 | **66.42** |
| 0.5 | 62.08 | 62.97 | 63.58 | 63.75 |
| 0.6 | 41.45 | 41.59 | 41.63 | 41.64 |
| 0.7 | 12.49 | 12.50 | 12.50 | 12.50 |

**D-1 split head 원격 GPU (mF1 %)**

| threshold \ min_distance |     3 |     5 |     7 |         9 |
| -----------------------: | ----: | ----: | ----: | --------: |
|                      0.3 | 45.10 | 51.08 | 56.34 |     58.38 |
|                      0.4 | 51.01 | 55.13 | 58.97 | **60.38** |
|                      0.5 | 48.51 | 49.78 | 51.07 |     51.48 |
|                      0.6 | 23.18 | 23.25 | 23.32 |     23.34 |
|                      0.7 |  3.11 |  3.11 |  3.11 |      3.11 |

### D-1 결론

이번 GPU 3ch baseline과 비교해 split head의 mF1은 6.04%p 낮았고, TC/BC F1도 낮았다. class-agnostic detection F1은 81.94%에서 75.55%로, matched class accuracy는 82.86%에서 81.38%로 낮아졌다. FP_BC도 6,301에서 7,241로 증가했다. 따라서 **D-1 split head는 채택하지 않고 3ch softmax를 유지**한다. 기존 보고서 baseline mF1 67.40과 비교해도 split head는 7.02%p 낮다.

## D-2 — 원판 반지름 5 / 7 / 9 px

기존 3ch softmax head와 BT encoder를 유지하고 radius만 바꿨다. radius 7은 같은 원격 GPU의 baseline run을 대조군으로 사용했다. 모든 행은 validation sweep 최고점(threshold 0.4, min_distance 9)이다.

| radius (px) | exp | best epoch | TC F1 | BC F1 | **mF1** | TC P / R | BC P / R | FP_BC | detection F1 | matched class accuracy |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | `cell_r50bt_d2_r5_s0` | 44 | 71.54 | 58.37 | **64.96** | 74.22 / 69.05 | 49.03 / 72.13 | 6,300 | 81.25 | 81.53 |
| 7 | `cell_r50bt_s0` (control) | 69 | 73.63 | 59.21 | **66.42** | 74.59 / 72.69 | 49.52 / 73.60 | 6,301 | 81.94 | 82.86 |
| 9 | `cell_r50bt_d2_r9_s0` | 64 | 74.19 | 60.54 | **67.36** | 75.37 / 73.03 | 49.99 / 76.75 | 6,450 | 81.86 | 83.92 |

radius 9가 이번 sweep에서 가장 높은 mF1과 matched classification accuracy를 냈다. radius 7 대비 mF1은 0.95%p, BC recall은 3.15%p 높았다. BC precision 증가는 0.47%p로 작다. 기존 보고서의 radius 7 baseline mF1은 67.40이므로 radius 9의 67.36과 비슷하다. 단일 seed 결과이며 후처리 선택도 val에 맞춘 값이다.

### D-3 — TC class loss weight 1 / 1.5 / 2

D-2에서 가장 높았던 radius 9를 고정하고 TC weight만 바꾼다. weight 1은 `cell_r50bt_d2_r9_s0` (기존 `alpha: null`)을 사용한다. 1.5와 2 설정도 radius 9로 맞췄으며, TC 가중치는 내부 클래스 순서 `[BG, TC, BC]`의 기존 FocalLoss `alpha`에 적용한다.

```bash
# weight 1 control은 이미 완료된 cell_r50bt_d2_r9_s0
PYTHONPATH=src python -m ocelot.engine.train --config configs/cell_d3_base_tc15.yaml
PYTHONPATH=src python -m ocelot.engine.train --config configs/cell_d3_base_tc20.yaml
```

**D-3 sweep 결과 (radius 9)**

| TC weight | best epoch | mF1 | TC P / R | BC P / R | FP_BC | detection F1 | matched class accuracy |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.0 (radius 9 control) | 64 | 67.36 | 75.37 / 73.03 | 49.99 / 76.75 | 6,450 | 81.86 | 83.92 |
| 1.5 | 64 | **67.91** | 72.77 / 76.28 | **52.37 / 73.99** | **5,653** | 81.61 | **85.15** |
| 2.0 | 64 | 67.17 | 71.43 / 76.32 | 51.64 / 73.18 | 5,756 | 81.12 | 84.78 |

weight 1.5가 세 설정 중 mF1과 BC precision이 가장 높았다. weight 1 대비 mF1은 +0.54%p, BC precision은 +2.38%p, matched classification accuracy는 +1.23%p였고, BC recall은 2.76%p 낮았다. weight 2.0은 mF1 67.17, BC precision 51.64%로 weight 1.5보다 낮았다. 세 설정 모두 최적 후처리는 threshold 0.4, min_distance 9다. 따라서 D-3에서는 **TC weight 1.5를 우선 설정으로 선택**한다.

### D-4 — 클래스별 cutoff, min_distance 11–15, TTA

모델을 재학습하지 않고 validation에서 후처리만 비교한다. D-1에서 선택하지 않은 split head는 제외하고, 최종 후보인 softmax 모델 `cell_r50bt_d3_base_tc15_s0`에 적용했다. threshold 0.3/0.4/0.5/0.6/0.7, min_distance 11–15, TC/BC cutoff 조합 (0/0), (0.2/0.2), (0.2/0.4), (0.3/0.4), (0.4/0.5)을 sweep했다. `--tta`는 좌우 flip 및 90도 회전 8개 view의 예측을 평균한다.

```bash
PYTHONPATH=src python -m ocelot.engine.evaluate --config configs/cell_d4_softmax.yaml \
  --ckpt runs/cell_r50bt_d3_base_tc15_s0/best.pt --sweep --figures 0
PYTHONPATH=src python -m ocelot.engine.evaluate --config configs/cell_d4_softmax.yaml \
  --ckpt runs/cell_r50bt_d3_base_tc15_s0/best.pt --sweep --tta --figures 0
```

**D-4 sweep 결과**

| 모델 | TTA | threshold | min_distance | TC / BC cutoff | TC F1 | TC P / R | BC F1 | **mF1** | BC P / R | FP_BC | detection F1 | matched class accuracy |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| D-3 weight 1.5, radius 9 (epoch 64) | off | 0.4 | 12 | 0.3 / 0.4 | 75.10 | 75.54 / 74.66 | 62.20 | 68.65 | 56.04 / 69.87 | 4,603 | 82.04 | 85.75 |
| D-3 weight 1.5, radius 9 (epoch 64) | on | 0.4 | 11 | 0.3 / 0.4 | 76.36 | 76.99 / 75.74 | 62.60 | **69.48** | 57.21 / 69.12 | **4,343** | 82.82 | 86.13 |

TTA 적용 시 미적용 대비 mF1은 +0.83%p, BC precision은 +1.16%p, detection F1은 +0.79%p, matched classification accuracy는 +0.38%p였다. BC recall은 −0.75%p였다. 두 설정 모두 TC/BC cutoff는 0.3 / 0.4였고, TTA 결과의 최적 min_distance는 탐색 범위 하한인 11이다.

## 최종 요약

### 실험별 결론

| 실험 | 결과 | 결정 |
|---|---|---|
| D-1 head 분리 | split mF1 60.38, 3ch baseline 67.40 | split head는 채택하지 않고 3ch softmax 유지 |
| D-2 원판 반지름 | radius 5: 64.96, 7 baseline: 66.42 (기존 보고서: 67.40), 9: 67.36 | 후속 실험에 radius 9 사용 |
| D-3 TC loss weight | weight 1: 67.36, 1.5: 67.91, 2: 67.17 | TC weight 1.5 선택; BC precision 상승, recall 하락 |
| D-4 후처리 / TTA | TTA 적용 mF1 69.48, BC precision 57.21 | threshold 0.4, min_distance 11, TC/BC cutoff 0.3/0.4, TTA 적용 |

### 최종 설정과 baseline 비교

최종 변화량은 같은 GPU에서 재학습한 3ch baseline과 비교했다. 기존 보고서 baseline은 참고값으로만 병기한다.

| 모델 | mF1 | BC precision / recall | FP_BC | class-agnostic detection F1 | matched class accuracy |
|---|---:|---:|---:|---:|---:|
| 3ch baseline (이번 GPU, radius 7) | 66.42 | 49.52 / 73.60 | 6,301 | 81.94 | 82.86 |
| Stream D 최종 설정 | **69.48** | **57.21 / 69.12** | **4,343** | **82.82** | **86.13** |
| 변화량 | **+3.06%p** | **+7.68 / −4.48%p** | **−1,958 (−31.1%)** | **+0.88%p** | **+3.27%p** |

기존 보고서의 baseline mF1은 67.40이며, 최종 설정은 그 참고값보다 2.08%p 높다. 주요 개선은 BC precision과 FP_BC이며, BC recall은 낮아지는 trade-off가 있다. 최종 값에는 D-2 radius, D-3 TC weight, D-4 후처리/TTA가 모두 반영되어 있다.

**권장 Stream D 설정:** Lunit R50 BT, 3ch softmax head, cell disk radius 9 px, TC loss weight 1.5, threshold 0.4, min_distance 11, TC cutoff 0.3, BC cutoff 0.4, TTA on.

지표 정의: class-agnostic detection F1은 TC/BC 라벨을 무시하고 15 px 안에서 점을 매칭해 계산한다. matched class accuracy는 그 매칭된 점 가운데 TC/BC 라벨까지 맞춘 비율이다. FP_BC는 BC로 예측했으나 GT BC와 매칭되지 않은 점 수다.

FP_BC는 baseline 대비 31.1% 줄었고, class-agnostic detection F1은 +0.88%p, matched class accuracy는 +3.27%p였다. 위치 검출 개선보다 분류 정확도의 증가 폭이 더 커서, FP_BC 감소는 TC/BC 분류 개선과 더 일치하는 결과다. 다만 FP_BC에는 위치 불일치와 잘못된 BC 라벨이 함께 포함되므로, 이 지표만으로 감소 원인을 완전히 분해했다고 볼 수는 없다.

모든 epoch 및 후처리 선택은 validation을 사용했고 seed는 0 하나뿐이므로, val 점수는 held-out 성능의 낙관적 추정치다. test split은 사용하지 않았으며 사전 등록된 최종 평가에서만 사용한다. TTA sweep의 최적 min_distance 11은 탐색 범위 하한이므로, 추가 여유가 있다면 9–12 px 구간을 좁혀 확인할 수 있다.
