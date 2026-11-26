# A-2 ctx: 임상 이론 기반 tissue-context FiLM (cell 모델)

질문: tissue 예측에서 계산한 "이 위치가 종양 구조의 어디인가" 정보를 cell 모델에 공간 FiLM으로 넣으면 TC/BC 구분이 좋아지는가?

## 배경 (A-2 결과에서)
- 장기 FiLM(`origin/a-2`, reports/A2_film_results.md)은 기준 미달: seed 3개 평균 +0.28이고, 모델이 장기 정보를 쓰지 않았습니다.
- 같은 보고서의 정답 기반 정보량 비교: TC/BC 정확도가 정보 없음 75.2%, 장기 76.2%, **CA 경계 거리 구간 90.1%**였습니다. 경계 거리를 알면 장기는 추가로 0.05%p만 보탭니다.
- 그래서 조건을 장기(이미지당 라벨 1개)에서 **공간 지도(픽셀마다 tissue 맥락)**로 바꿉니다.

## 이론 → 조건 채널 (`src/ocelot/data/tissue_ctx.py`)

| ch | 이름 | 계산 (tissue 1024² 전체에서 계산 후 cell FoV 256² crop) | 근거 이론 |
|---|---|---|---|
| 0 | p_ca | CA 확률 | 기본 |
| 1 | sdist | CA 경계까지 부호 있는 거리 (안 +, 밖 −), µm/100, ±250 µm에서 clip | ② tumor budding, ③ 침윤 선단 EMT, ⑤ 면역세포 띠 (invasive margin) |
| 2–4 | dens25/100/250 | p_ca를 σ 25 / 100 / 250 µm Gaussian으로 흐린 값 | ① collective invasion, ④ WPOI |
| 5 | frag_pa | 국소 창(σ 100 µm) 안의 CA 둘레/면적 × 25 µm, [0, 4] | ④ WPOI 1–2형(밀고 나감) vs 4–5형(침윤성) |
| 6 | frag_cc | log(1 + σ 100 µm 창 안의 CA 연결 성분 수) | ④ WPOI 4–5형(작은 섬, 위성 병변) |
| – | organ | 장기 embedding (6개 + 모름), organ dropout 0.3 | ④ 장기별 침윤 양상, PNI |

참고문헌: Friedl & Wolf 2003, Friedl et al. 2012 / Lugli et al. 2017 (ITBCC) / Brabletz et al. 2005 /
Brandwein-Gensler et al. 2005 / Galon et al. 2006, Chen & Mellman 2017 / Liebig et al. 2009.

## 모델 (`src/ocelot/models/ctx_film.py`)
- ctx [B, C, H/4, W/4] → conv3×3–GELU ×2 (64 ch) → (+ organ embedding) → 위치별 conv head → γ, β (256 ch).
- `F' = F · (1 + tanh γ) + β`. head를 0으로 초기화하므로 시작 시 baseline과 출력이 같습니다(테스트로 확인).
- 적용 위치는 ASPP 출력(stride 16, A-2 장기 FiLM과 같은 자리)이고, 선택으로 decoder 출력(stride 4)에도 적용합니다.
- 인코더 뒤 구조(ASPP, decoder, head)는 baseline과 같습니다. FiLM 모듈은 decoder 학습률로 학습합니다.

## train/val 맥락이 같은 분포가 되게 (out-of-fold)
- tissue 모델이 자기 학습 이미지를 예측하면 거의 정답에 가까워서, train에서만 맥락이 지나치게 정확해집니다.
- train은 tissue fold 모델 5개(장기 층화, seed 0, 각 320장 학습)가 **보지 않은** fold를 예측한 값을 씁니다.
- val은 train 400장 전체로 학습한 tissue 모델(`tissue_r50bt_frz_aug2_scr`, mIoU 84.35)의 예측을 씁니다.
- tissue 모델 레시피는 A-1 최선(R50-BT 고정, aug v2)입니다. 지도 품질은 `data/ctx/<name>/summary.json`에 있습니다.
- **오라클**(GT tissue로 만든 맥락)은 상한 확인용일 뿐이며 배포할 수 있는 모델이 아닙니다.

## 실험 (cell, R50-BT 고정 + aug v2, seed 0; 기준 = `cell_r50bt_frz_aug2_scr` 69.54)

| exp | 채널 | organ | 위치 |
|---|---|---|---|
| ctxp | p_ca | – | aspp |
| ctxpd | + sdist | – | aspp |
| ctxpdm | + dens×3 | – | aspp |
| ctxall | + frag×2 (전체) | – | aspp |
| ctxallorg | 전체 | ✓ | aspp |
| ctxallorgdec | 전체 | ✓ | aspp + decoder |
| ctxallorg_gt | 전체 (GT 맥락, 오라클) | ✓ | aspp |

판정 기준은 A-2와 같습니다: ① seed 3개 평균 mF1이 기준보다 높을 것, ② 어떤 장기도 1점 넘게 떨어지지 않을 것. screening(seed 0)에서 고른 설정만 seed 1·2를 돌립니다.

## 기준 모델의 경계 거리별 오류 (`scripts/a2ctx_errors.py`, val, GT CA 경계 기준)

| 구간 | GT TC | GT BC | F1 TC | F1 BC | BC precision | TC→BC 혼동 | BC→TC 혼동 |
|---|---|---|---|---|---|---|---|
| 밖 >50 µm | 210 | 5008 | 0.202 | 0.707 | 0.651 | 0.286 | 0.112 |
| 밖 0–50 µm | 785 | 2241 | 0.457 | 0.642 | 0.534 | **0.462** | 0.096 |
| 안 0–50 µm | 11995 | 890 | 0.800 | 0.369 | **0.262** | 0.086 | 0.301 |
| 안 >50 µm | 3322 | 261 | 0.810 | 0.428 | 0.316 | 0.055 | 0.245 |

- 경계 바로 밖의 TC는 46%가 BC로 혼동됩니다. budding이나 EMT 세포가 이 구역에 있다는 이론(②③)과 맞습니다.
- CA 안의 BC 예측은 26–32%만 맞습니다. BC 오검출의 대부분이 CA 안쪽의 TC입니다.
- 경계 ±50 µm 구역에 TC 12,780개와 BC 3,131개가 몰려 있어, 맥락 정보가 가장 필요한 곳입니다.

## aug v1 screening 결과 (seed 0, val; 기준 `cell_r50bt_frz_scr` 69.41)
out-of-fold CA 지도 mIoU: train 86.9, val 84.3.

| exp | mF1 | Δ | F1 TC | F1 BC | BC prec | Δ 장기 (bladder / endo / H&N / kidney / prostate / stomach) |
|---|---|---|---|---|---|---|
| 기준 | 69.41 | – | 76.36 | 62.46 | 55.09 | (58.7 / 71.6 / 57.9 / 74.5 / 62.6 / 69.5) |
| ctxp | 71.01 | +1.60 | 77.90 | 64.12 | 57.43 | +1.1 / +2.3 / +3.3 / +1.0 / +3.6 / +1.5 |
| ctxpd | 70.65 | +1.24 | 77.38 | 63.92 | 55.99 | +0.1 / +1.6 / +4.2 / +0.6 / +2.8 / +3.1 |
| ctxpdm | 70.17 | +0.76 | 76.94 | 63.40 | 55.07 | −1.6 / +1.4 / +2.0 / +1.0 / +2.7 / +1.9 |
| ctxall | 71.11 | +1.70 | 77.84 | 64.38 | 55.16 | +1.2 / +1.9 / +3.4 / +0.8 / +3.6 / +4.3 |
| ctxallorg | 70.93 | +1.52 | 77.61 | 64.26 | 57.18 | +0.1 / +1.8 / +4.0 / +1.9 / +2.7 / +4.9 |
| **ctxallorgdec** | **71.71** | **+2.30** | 78.32 | 65.10 | **58.62** | +1.6 / +2.2 / +4.4 / +1.7 / +4.5 / +3.7 |
| 오라클 (GT 맥락) | 72.86 | +3.45 | 79.46 | 66.26 | 58.33 | +6.0 / +1.7 / +14.4 / −0.0 / +9.1 / −7.9 |

- 모든 맥락 설정이 기준보다 높습니다(+0.8 ~ +2.3). p_ca 하나만으로 +1.6이 나오고, 채널을 늘린 효과는 seed 하나로는 구분되지 않습니다.
- ctxallorgdec(7채널 + 장기, ASPP + decoder)가 가장 좋고, 6개 장기가 모두 올랐습니다. 이 설정과 기준의 seed 1·2를 돌려 판정합니다.

### 경계 거리별 (val, `reports/A2ctx_v1_errors_by_distance.csv`)

| 구간 | F1 TC 기준 → ctx → 오라클 | BC prec 기준 → ctx → 오라클 | TC→BC 기준 → ctx → 오라클 |
|---|---|---|---|
| 밖 >50 µm (TC 210) | 0.211 → 0.172 → 0.080 | 0.663 → 0.671 → 0.657 | 0.162 → 0.343 → 0.767 |
| 밖 0–50 µm | 0.439 → 0.486 → 0.451 | 0.540 → 0.565 → 0.545 | 0.433 → 0.404 → 0.470 |
| 안 0–50 µm | 0.810 → 0.824 → 0.825 | 0.272 → 0.312 → 0.331 | 0.070 → 0.049 → 0.033 |
| 안 >50 µm | 0.803 → 0.820 → 0.812 | 0.312 → 0.410 → 0.302 | 0.057 → 0.032 → 0.030 |

- 맥락 모델은 CA 안쪽의 BC 오검출을 줄였고(BC precision +4 ~ +10점), 경계 바로 밖 TC도 더 잘 찾습니다.
- 대가로 CA에서 멀리 떨어진 TC(210개, 1%)는 BC로 더 많이 바뀝니다. 오라클은 이 경향이 극단적이라 "CA 밖 = BC" 규칙에 가깝게 학습했습니다(TC→BC 77%).
  오라클의 이득은 대부분 이 규칙에서 나오며, 예측 맥락은 tissue 오류가 섞여 있어 규칙에 덜 의존합니다.

## aug v2에서 먼저 돌린 결과 (중단, 참고용)
Stream B 결정(aug 기본값 유지 = aug v1)에 따라 11/25 11:00에 aug v2 queue를 멈추고 aug v1로 다시 돌립니다.
멈추기 전에 끝난 run (seed 0, val, 같은 aug v2 기준 `cell_r50bt_frz_aug2_scr` 69.54):

| exp | mF1 | Δ | F1 TC | F1 BC | BC precision |
|---|---|---|---|---|---|
| ctxp (p_ca) | 70.91 | +1.37 | 77.51 | 64.30 | 55.41 |
| ctxall (7채널) | 71.00 | +1.46 | 77.78 | 64.23 | 55.03 |
| ctxallorg_gt (오라클) | 73.33 | +3.79 | 79.50 | 67.15 | 57.56 |

out-of-fold CA 지도의 품질은 train mIoU 87.5, val 84.4였습니다. train 쪽이 3점 높지만, 자기 학습 이미지를 예측했을 때보다는 차이가 훨씬 작습니다.
