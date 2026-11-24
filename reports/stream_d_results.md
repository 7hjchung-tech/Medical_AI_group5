# Stream D — Cell head 분리 실험 결과

## 실험 목적과 공통 기준

Stream D는 세포 검출 위치와 TC/BC 분류 성능을 분리해 보고, 원판 반지름·TC loss 가중치·후처리를 비교한다. 학습 및 선택에는 train/val만 사용하며 test split은 사용하지 않는다.

| 항목         | 기준                                                           |
| ------------ | -------------------------------------------------------------- |
| 데이터       | OCELOT 2023, train 400 / val 137                               |
| encoder      | Lunit ResNet-50 BT                                             |
| seed         | 0                                                              |
| D-1 비교     | 기존 3-class softmax vs objectness 1ch + conditional class 2ch |
| 점수 선택    | validation 후처리 sweep 최고 mF1                               |
| 공식 cell F1 | TC/BC class-aware, 15 px 매칭                                  |

## D-1 — 3ch softmax vs split head

### 비교 요약

| 모델 | best epoch | 후처리 (threshold, min_distance) | TC F1 | BC F1 | **mF1** | TC P / R | BC P / R | class-agnostic detection F1 | matched class accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3ch softmax baseline | 69 | 0.4, 9 | 74.51 | 60.29 | **67.40** | 76.22 / 72.88 | 49.41 / 77.31 | — | — |
| objectness + class split | 94 | 0.4, 9 | 66.29 | 54.46 | **60.38** | 65.28 / 67.32 | 44.70 / 69.68 | 75.55 | 81.38 |
| split − baseline |  |  | −8.22 pp | −5.83 pp | **−7.02 pp** |  |  |  |  |

### Validation mF1 후처리 sweep

두 모델 모두 sweep 최고점은 threshold 0.4, min_distance 9였다.

**기존 보고서의 3ch baseline (mF1 %)**

| threshold \ min_distance |     3 |     5 |     7 |         9 |
| -----------------------: | ----: | ----: | ----: | --------: |
|                      0.3 | 58.92 | 62.39 | 64.65 |     65.36 |
|                      0.4 | 62.92 | 65.38 | 66.91 | **67.40** |
|                      0.5 | 63.43 | 64.47 | 65.19 |     65.38 |
|                      0.6 | 44.06 | 44.19 | 44.26 |     44.27 |
|                      0.7 | 13.93 | 13.93 | 13.93 |     13.93 |

**D-1 split head 원격 GPU (mF1 %)**

| threshold \ min_distance |     3 |     5 |     7 |         9 |
| -----------------------: | ----: | ----: | ----: | --------: |
|                      0.3 | 45.10 | 51.08 | 56.34 |     58.38 |
|                      0.4 | 51.01 | 55.13 | 58.97 | **60.38** |
|                      0.5 | 48.51 | 49.78 | 51.07 |     51.48 |
|                      0.6 | 23.18 | 23.25 | 23.32 |     23.34 |
|                      0.7 |  3.11 |  3.11 |  3.11 |      3.11 |

### D-1 결론

기존 보고서의 baseline mF1 67.40에 비해 split head mF1은 60.38로 7.02%p 낮다. TC와 BC F1, precision, recall도 모두 split head가 낮았다. 따라서 현재 결과에서는 **D-1 split head를 후속 D-2/D-3의 기본 head로 채택하지 않고, 기존 3ch softmax를 기준으로 유지**한다.

split head는 class-agnostic detection F1 75.55%, matched classification accuracy 81.38%를 기록했다. baseline의 같은 지표는 아직 기록되지 않았다.

## 남은 실험

### D-2 — 원판 반지름 5 / 7 / 9 px

baseline 3ch head를 유지하고 반지름만 바꾼다. 각 값은 새 학습이 필요하다.

```bash
for r in 5 7 9; do
  PYTHONPATH=src python -m ocelot.engine.train --config configs/cell_r50bt.yaml \
    --opts data.cell_disk_radius=$r exp_name=cell_r50bt_d2_r${r}_s0
done
```

### D-3 — TC class loss weight 1 / 1.5 / 2

기존 FocalLoss의 `alpha`를 내부 클래스 순서 `[BG, TC, BC]`로 지정한다. weight 1은 `cell_r50bt.yaml`의 `alpha: null` 기준이며, 1.5와 2 설정은 각각 `cell_d3_base_tc15.yaml`, `cell_d3_base_tc20.yaml`이다.

```bash
PYTHONPATH=src python -m ocelot.engine.train --config configs/cell_r50bt.yaml
PYTHONPATH=src python -m ocelot.engine.train --config configs/cell_d3_base_tc15.yaml
PYTHONPATH=src python -m ocelot.engine.train --config configs/cell_d3_base_tc20.yaml
```

### D-4 — 클래스별 cutoff, min_distance 11–15, TTA

모델을 재학습하지 않고 validation에서 후처리만 비교한다. softmax 모델은 `cell_d4_softmax.yaml`, split 모델은 `cell_d4_split.yaml`을 사용한다. 각 설정은 min_distance 11–15와 클래스별 cutoff 후보를 sweep한다. `--tta`는 좌우 flip 및 90도 회전 8개 view의 예측을 평균한다.

```bash
PYTHONPATH=src python -m ocelot.engine.evaluate --config configs/cell_d4_softmax.yaml \
  --ckpt runs/cell_r50bt_s0/best.pt --sweep --figures 0
PYTHONPATH=src python -m ocelot.engine.evaluate --config configs/cell_d4_softmax.yaml \
  --ckpt runs/cell_r50bt_s0/best.pt --sweep --tta --figures 0
```

최종 보고에는 class-aware mF1, class-agnostic detection precision/recall/F1, matched-cell classification accuracy, TC/BC별 precision·recall을 함께 기록한다. BC precision과 FP_BC 변화를 중심으로 본다. 후처리 선택은 val에서만 하고 test split은 사전 등록된 최종 평가에만 사용한다.
