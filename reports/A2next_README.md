# A-2 next: tissue-context FiLM 위에서 학습 변형 실험하기

tissue-context FiLM(`ctxallorgdec`)에 학습 변형을 하나씩 얹어 seed 3개로 비교하기 위한 설정과 스크립트.
모든 숫자는 val 기준이며 test는 쓰지 않음.

## 지금까지 (RTX 3090, val mF1, TTA 없이 각 run 자체 후처리)

| 설정 | seed 0 / 1 / 2 | 평균 |
|---|---|---|
| tissue-context FiLM (`ctxallorgdec`) | 70.04 / 72.04 / 71.18 | 71.09 |
| + layer4만 미세조정 (`l4ft`) | 71.36 / 72.32 / 71.98 | 71.89 |
| + TC 가중치 ×1.5 (`tcw15`) | 71.76 / 71.46 / 71.16 | 71.46 |
| + TC 가중치 ×2 (`tcw20`) | 71.11 / 71.10 / 71.16 | 71.12 |

TTA·후처리·앙상블을 더한 값과 장기별 결과는 `scripts/a2x_eval.py`로 계산(`reports/A2ctx_tta_results.md`).

## 준비물

1. 이 브랜치 코드 (`feat/gb-ctx-tta`)
2. OCELOT 데이터와 Lunit BT 가중치 (main README와 같음)
3. 맥락 지도 `data/ctx/oof_r50bt_frz/` (train + val, 약 0.5GB)
   - 받은 압축 파일이 있으면 레포 맨 위에서 `tar xzf ctx_maps_oof_r50bt_frz.tar.gz`
   - 없으면 `scripts/a2x_pipeline.sh`로 tissue fold 5개 + 전체 tissue 1개 학습 후 생성 (GPU 2장 약 40분)

## 학습 변형 추가하는 법

1. `configs/A2next/cell_r50bt_frz_ctxallorgdec_l4ft_s0.yaml`을 `_base_`로 하는 새 설정을 만들고, 바꿀 값 하나만 적기
   (예시: `cell_r50bt_frz_ctxallorgdec_l4e150_s0.yaml`은 학습 길이만 바꿈). seed 1·2는 `_s0`를 `_base_`로 하고 `seed`만 바꿈
2. 새 기능이 필요하면 설정값으로 켜고 끌 수 있게 추가 (예: `model.train_trunk_layers`는 `src/ocelot/engine/train.py`에 있음.
   비워 두면 원래 동작과 같음)
3. 학습: 설정 경로를 한 줄씩 적은 파일을 만들어
   ```bash
   PYTHONPATH=src bash scripts/run_A2ctx_queue.sh my_queue.txt
   ```
   기준 비교용 `l4ft` 3 seed도 같은 GPU에서 함께 학습하는 것을 권장 (GPU가 다르면 seed별 숫자가 조금 다름)
4. 평가 (TTA, 후처리, seed 앙상블, 장기별, CA 밖 종양세포까지):
   ```bash
   E=cell_r50bt_frz_ctxallorgdec
   PYTHONPATH=src python3 scripts/a2x_eval.py \
     --methods "l4ft=${E}_l4ft_s0,${E}_l4ft_s1,${E}_l4ft_s2" "새이름=${E}_새이름_s0,${E}_새이름_s1,${E}_새이름_s2" \
     --thr 0.35 0.4 0.45 0.5 --md 9 11 13 15 --out runs/my_eval.json > runs/my_eval.log
   ```
   첫 번째 방법이 기준이고, 장기별 표는 기준 대비 seed별 차이로 나옴.

## 판정 기준

- ① seed 3개 평균이 기준(`l4ft`)보다 높음
- ② 1점 넘게 떨어지는 장기가 없음
- 후처리 값은 val 절반(슬라이드 기준)에서 고르고 나머지 절반에서 채점 (`교차 후처리` 칸)

## 파일

| 파일 | 내용 |
|---|---|
| `src/ocelot/engine/train.py` | `model.train_trunk_layers` 옵션 추가 (인코더 일부 블록만 학습) |
| `configs/A2next/` | tcw15, tcw20, l4ft, l34ft, l4c768, l4e150 × seed 3개 |
| `scripts/a2x_eval.py` | 평가 (`--methods`, `--ens-only`, `--ctx-dir`) |
| `scripts/a2x_ctxtta.py` | tissue TTA로 val 맥락 지도 다시 만들기 (실험 B 1단계) |
| `scripts/a2x_pipeline.sh` | tissue부터 전체 재현 |
| `scripts/a2x_next.sh`, `a2x_final.sh`, `a2x_more.sh` | 실제로 돌린 GPU 2장 순서 (참고용) |
