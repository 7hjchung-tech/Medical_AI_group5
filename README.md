# OCELOT × Lunit SSL — Medical AI Group 5

연세대 「인공지능 개론」 팀 프로젝트. Lunit 병리 SSL 사전학습 encoder(ResNet-50, Barlow Twins)를 초기값으로
OCELOT 2023 데이터의 두 task를 학습/평가한다.

- **Task A — Cell detection**: TC(tumor cell) / BC(background cell)를 점으로 검출 (mF1, 15 px 매칭)
- **Task B — Tissue segmentation**: CA(cancer area) / BG 분할, UNK 무시 (mIoU)

현재 단계: **Baseline** = tissue-only / cell-only 독립 DeepLabV3+ 모델 (encoder: Lunit R50-BT vs ImageNet R50).
이후: Phase 2 Pred-to-inter-2 fusion, Phase 3 encoder 비교(MoCoV2, SwAV, ViT-S).

## Baseline 결과 (val)

자세한 내용: [reports/baseline_results.md](reports/baseline_results.md)

| task | metric (val) | Lunit R50 BT | ImageNet R50 |
|---|---|---|---|
| Tissue (CA/BG) | mIoU | **83.21** | 77.69 |
| Cell (TC/BC) | mF1 | **67.40** | 64.92 |

DeepLabV3+ (OS16), 5 + 95 epochs, single seed. Reference: OCELOT paper Cell-only (ResNet-34) val 68.9 mF1.

## 설치

```bash
git clone https://github.com/7hjchung-tech/Medical_AI_group5.git && cd Medical_AI_group5
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

## 데이터 / 가중치 준비

```bash
python scripts/download_data.py                 # Zenodo 8417503 → data/ocelot2023_v1.0.1/ocelot2023_v1.0.1 (md5 검증)
python scripts/download_weights.py --keys BT    # Lunit SSL R50 BT → weights/ (MoCoV2, SwAV도 가능)
python scripts/inspect_data.py                  # → reports/data_report.md, reports/figures/align_*.jpg
python scripts/compute_norm_stats.py            # train mean/std → configs/base.yaml
python scripts/env_report.py                    # GPU/환경 점검 → reports/env_report.md
```

ImageNet R50 가중치는 torchvision이 처음 실행 시 자동으로 받는다.

## 학습 / 평가

```bash
export PYTHONPATH=src

# 4개 baseline 순차 학습 + val 평가 (재실행 시 끝난 실험은 skip, 중단된 실험은 last.pt에서 resume)
nohup bash scripts/run_baseline.sh > runs/baseline.log 2>&1 &

# 단일 실험
python -m ocelot.engine.train --config configs/cell_r50bt.yaml [--resume] [--opts train.batch_size=4 ...]
python -m ocelot.engine.evaluate --config configs/cell_r50bt.yaml --sweep --figures 3   # cell: 후처리 sweep (val)
python -m ocelot.engine.evaluate --config configs/tissue_r50bt.yaml --figures 3
python scripts/make_report.py                     # → reports/baseline_results.md
python -m ocelot.engine.evaluate --config configs/cell_r50bt.yaml --diagnostics --figures 0  # B-0: FP_BC 분해·장기별·CA 경계 거리 구간별 → runs/<exp>/eval_val/diagnostics.{json,md}

tensorboard --logdir runs
python -m pytest tests -q                         # 68 tests
```

**Test split(126쌍)은 학습/튜닝/평가에 쓰지 않는다.** `--allow-test` 없이는 로더와 평가 CLI가 거부한다.

## Stream B — 염색·Augmentation + 공통 평가 도구

```bash
export PYTHONPATH=src
# B-0 공통 평가 도구 (모든 Stream): FP_BC 분해, 장기별, CA 경계 거리 구간별 F1, class-agnostic 검출 F1 / 분류 정확도
python -m ocelot.engine.evaluate --config configs/cell_r50bt.yaml --diagnostics --figures 0   # → runs/<exp>/eval_val/diagnostics.{json,md}

# B-1 장기별 HED/LAB 색 통계 (train+val, test는 읽지 않음) → reports/stain_stats.{md,csv}, figures/stain_hed_by_organ.png,
#     configs/stain/randstainna_train.yaml (RandStainNA 통계, train만), Macenko 기준 이미지 후보
python scripts/stain_stats.py
python scripts/preview_stain_aug.py            # 학습 전 augmentation 눈으로 확인 → reports/figures/stain_aug_preview.jpg

# B-3 Macenko 정규화 사본 (train·val; 최종 test 평가 때만 --splits test --include-test)
python scripts/stain_normalize.py --ref <train id> --out data/macenko_refA

# B-2/B-3 screening 전체 + 즉시 공유 판정표 (reports/stream_b_results.md)
REF_A=<id> REF_B=<id> SCREEN="train.epochs_stage2=45" BASELINE_SCREEN=1 nohup bash scripts/run_stream_b.sh > runs/stream_b.log 2>&1 &
python scripts/compare_stream_b.py [--baseline-tag screen]
```

변형 config: `configs/stream_b/{cell,tissue}_r50bt_<variant>.yaml`, baseline v1과 한 가지만 다름.

| variant | 내용 |
|---|---|
| cj0 / cjstrong | color jitter 없음 / 강 (b·c·s 0.35, hue 0.08) |
| hed / hedstrong | color jitter 대신 HED jitter (σ 0.05, bias 0.01 / σ 0.2, bias 0.03) |
| randstainna | color jitter 대신 RandStainNA (LAB, train 통계) |
| macA / macB | Macenko 정규화 사본(`data.image_root`), 기준 이미지 2개 비교. color jitter는 baseline 그대로 |

모두 기본값은 꺼져 있어 baseline v1 결과는 바뀌지 않는다 (`data.aug.hed.p = 0`, `data.aug.randstainna.p = 0`, `data.image_root = null`).

## Repo 구조

```
configs/            base.yaml (공통) + {tissue,cell}_{r50bt,r50imagenet}.yaml (`_base_` 상속, --opts로 덮어쓰기)
src/ocelot/
  data/labels.py        클래스 매핑 (유일한 정의 위치)
  data/dataset.py       OcelotDataset(split, task="cell"|"tissue"|"pair")
  data/transforms.py    flip/rot90 (점·mask·offset 동시 변환), random crop, color aug, 정규화
  data/stain.py         HED jitter, RandStainNA, Macenko (Stream B)
  models/backbones.py   Backbone 인터페이스, LunitResNet50, ImageNetResNet50 (OS16), ViTSmall(자리만)
  models/deeplabv3plus.py  ASPP / Decoder / Head + extra_channels fusion hook
  models/build.py       config → model
  losses.py             Focal, Dice, CE+Dice (ignore_index=255)
  postprocess.py        cell 확률맵 → 점 (peak_local_max)
  metrics/cell_f1.py    OCELOT 공식 평가와 동일한 F1 (공식 코드와 비교 테스트)
  metrics/tissue_miou.py  UNK 제외 mIoU
  metrics/diagnostics.py  B-0: FP/FN 원인 분해, 장기별·CA 경계 거리 구간별 지표
  engine/train.py       2-stage fine-tuning, AMP, resume, best/last 저장
  engine/evaluate.py    val 평가, 후처리 sweep, 장기별 지표, 정성 그림
  utils/                config 로드, seed, checkpoint, git hash
scripts/            env_report, download_data, download_weights, inspect_data, compute_norm_stats,
                    run_baseline.sh, make_report
tests/              test_dataset / test_metrics / test_models
reports/            env_report.md, data_report.md, smoke_tests.md, baseline_results.md, figures/
data/ weights/ runs/   (gitignore)
```

## 팀 작업 규칙 (브랜치)

- `main`은 보호 브랜치로 둔다(직접 push 금지). GitHub Settings → Branches에서 PR 필수로 설정.
- 작업은 `feat/<이름>-<내용>` 브랜치에서 하고 PR로 올린다. 예: `feat/hj-pred2inter`.
- 데이터, 가중치, 체크포인트(`*.pt`, `*.torch`)는 commit하지 않는다.
- 실험 이름: `{task}_{encoder}_{variant}_s{seed}` (baseline은 variant 생략, 예: `cell_r50bt_s0`).
- commit 메시지: `[step N] ...` 또는 `[feat] ...` 형식.

## 참고

- OCELOT 논문: https://arxiv.org/abs/2303.13110
- Lunit SSL 논문: https://arxiv.org/abs/2212.04690 · 가중치: https://github.com/lunit-io/benchmark-ssl-pathology
- OCELOT 챌린지 코드(평가): https://github.com/lunit-io/ocelot23algo · 데이터: https://zenodo.org/records/8417503
- 데이터 라이선스 CC BY-NC 4.0, Lunit 가중치는 비상업적 연구용.
