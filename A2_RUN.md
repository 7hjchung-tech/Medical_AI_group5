# A-2 (organ FiLM) 실행 순서

레포 최상위에서 실행해요. `export PYTHONPATH=src`를 먼저 해 두세요.

## 0. 준비 (워크스페이스를 만들거나 Pause 후 다시 켤 때마다)

```bash
bash scripts/a2_resume.sh      # 패키지 설치, OCELOT 다운로드(처음 한 번, /shared/ocelot), 로컬 디스크 복사, BT 가중치
python -m pytest tests -q      # 처음 한 번: 75개 통과 확인
```

VESSL Cloud에서 Pause하면 로컬 디스크(/tmp)와 설치한 패키지가 지워져요. 레포·runs·가중치는 /shared(Object storage)에 두고, 다시 켜면 위 명령만 다시 실행해요.

`src/ocelot/data/`는 팀장님 원본(fix-gitignore-data 브랜치)이에요. 11/22 밤 실험 6개(B0 + screening)는 임시 재구현으로 돌렸는데, 증강 없는 입력(val)은 원본과 비트 단위로 같고, 기하 증강·crop·정답 지도도 같은 파라미터에서 같으며, 차이는 난수를 뽑는 방식(numpy vs torch)과 blur 커널 크기 반올림(픽셀값 차이 최대 0.0014)뿐이라 다시 돌리지 않아요.

## 1. 분석 (GPU 없음)

```bash
python scripts/a2_organ_curves.py            # -> reports/a2_organ_curves.csv / .png
```

장기별 "CA 경계까지 거리 → TC 비율 / BC 밀도" 곡선이에요. 곡선이 뚜렷이 다른 장기를 A2-4 목록으로 골라요.

## 2. 학습 (GPU, 끝나면 알아서 다음 실험으로 넘어가요)

```bash
nohup bash scripts/run_a2.sh fast > runs/a2_fast.log 2>&1 &        # GPU 2장: B0 + screening 6개를 3개씩 동시에
# 또는 한 단계씩:
nohup bash scripts/run_a2.sh b0 > runs/a2_b0.log 2>&1 &            # B0 baseline, 약 30분 (2080 Ti 기준)
bash scripts/run_a2.sh check                                         # 0 초기화 점검: PASS가 떠야 다음 단계
nohup bash scripts/run_a2.sh screen > runs/a2_screen.log 2>&1 &    # A2-1, A2-2 x2, A2-3, K2 (5회)
nohup bash scripts/run_a2.sh select kidney,head-and-neck > runs/a2_select.log 2>&1 &   # A2-4 (예시 장기)
nohup bash scripts/run_a2.sh seeds filme01 "" > runs/a2_seeds.log 2>&1 &              # F1 (상위 설정 이름/옵션)
nohup bash scripts/run_a2.sh day2 kidney > runs/a2_day2.log 2>&1 &   # 11/23: F1(B0, A2-3 seed 1·2) + A2-4(A2-3+kidney) + A2-5(FiLM lr x100)
```

11/22 screening에서 FiLM 값이 노이즈 수준(lr × √step ≈ 0.005)만 움직여서, A2-5로 FiLM 전용 학습률을 100배(`model.organ_film.lr_mult=100`)로 올려 "움직일 수 있으면 장기를 쓰는가"를 확인해요. 학습된 FiLM 크기는 `python scripts/a2_film_stats.py`로 봐요.

- 진행 상황: `tail -f runs/a2_screen.log`, 실험별 로그는 `runs/a2_<exp>.log`
- 끊겨도 같은 명령을 다시 실행하면 끝난 실험은 건너뛰고, 중단된 실험은 이어서 학습해요.
- GPU가 2장 보이면 두 줄로 나눠 동시에 돌려요.

## 3. 결과 표

```bash
python scripts/a2_summary.py
```

mF1, F1 TC/BC, BC precision, B0 대비 가장 많이 떨어진 장기, "장기 모름" 평가 mF1이 한 줄씩 나와요.

## 4. 평가만 하는 분석 (학습 없음, GPU 없어도 됨)

```bash
nohup python scripts/a2_k1_errors.py > runs/a2_k1.log 2>&1 &   # B0 seed 0·1·2: K1 + 경계 거리별 오류, CPU면 약 20분
```

K1은 장기별로 후처리 값(threshold, min_distance)을 따로 고른 점수와, 장기 라벨을 섞어서 같은 방식으로 고른 대조 점수를 같이 보여줘요.
A2-0b는 B0의 오류(놓침 / 없는 데 찍음 / TC↔BC 혼동)가 CA 경계에서 몇 µm 떨어진 곳에 있는지 구간별로 세요.
결과: reports/a2_k1.csv, reports/a2_errors_by_distance.csv

