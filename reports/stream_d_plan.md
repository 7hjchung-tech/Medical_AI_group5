# Stream D 실험 실행안

모든 학습과 후처리 선택은 train/val만 사용한다. test split은 사전에 정한 최종 평가에서만 사용한다.

## D-1: head와 loss 분리

같은 BT encoder, seed, 학습 설정으로 기존 3-class softmax baseline과 split head를 비교한다.

```bash
PYTHONPATH=src python -m ocelot.engine.train --config configs/cell_r50bt.yaml
PYTHONPATH=src python -m ocelot.engine.train --config configs/cell_d1_split.yaml
```

split 설정은 objectness 한 채널과 TC/BC 두 class 채널을 사용한다. objectness loss는 cell disk mask 전체에서 계산하고, class loss는 GT cell disk 내부에서만 계산한다.

## D-2: cell disk 반지름

선택한 D-1 head/loss를 고정하고 radius만 바꾼다. 아래 예시는 split head를 사용하는 경우다. baseline head를 선택했다면 `cell_d1_split.yaml` 대신 `cell_r50bt.yaml`을 사용한다.

```bash
for r in 5 7 9; do
  PYTHONPATH=src python -m ocelot.engine.train --config configs/cell_d1_split.yaml \
    --opts data.cell_disk_radius=$r exp_name=cell_r50bt_d2_r${r}_s0
done
```

## D-3: TC class loss weight

D-1에서 선택한 head를 고정하고 TC weight만 1, 1.5, 2로 비교한다. `cell_d1_split.yaml`이 weight 1 기준이다.

```bash
PYTHONPATH=src python -m ocelot.engine.train --config configs/cell_d1_split.yaml
PYTHONPATH=src python -m ocelot.engine.train --config configs/cell_d3_tc15.yaml
PYTHONPATH=src python -m ocelot.engine.train --config configs/cell_d3_tc20.yaml
```

## D-4: 후처리와 TTA

학습된 checkpoint에 대해 D-4 config로 val에서 `threshold_abs × min_distance × class cutoff`를 sweep한다. 거리 후보는 11–15 px이고, `--tta`는 좌우 flip과 90도 회전 8개 view의 확률을 평균한다.

```bash
PYTHONPATH=src python -m ocelot.engine.evaluate --config configs/cell_d4_split.yaml \
  --ckpt runs/cell_r50bt_d1_split_s0/best.pt --sweep --figures 0
PYTHONPATH=src python -m ocelot.engine.evaluate --config configs/cell_d4_split.yaml \
  --ckpt runs/cell_r50bt_d1_split_s0/best.pt --sweep --tta --figures 0
```

class-specific cutoff은 `eval.sweep_class_thresholds`의 후보 조합으로 함께 sweep한다. 후보마다 BC precision을 보고 cutoff를 고른다. 더 촘촘히 탐색하려면 후보 조합을 추가한다. 선택한 설정은 val 결과로 고정한다.

## 보고 지표

평가 결과 JSON에 official class-aware mF1과 class-agnostic detection precision/recall/F1, 매칭된 점의 TC/BC classification accuracy가 함께 저장된다. FP_BC와 BC precision도 같이 기록해 localization과 class 오류를 구분한다.
