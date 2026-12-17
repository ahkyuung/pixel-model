# 실험 기록

환경: 맥미니 (Apple Silicon, MPS), Python 3.12, PyTorch 2.15
공통 설정: 6층 · 6헤드 · 임베딩 384, dropout 0.1, batch 64, lr 3e-4 (워밍업 500 → 코사인, 최저 10%), AdamW (betas 0.9/0.95, wd 0.1), 캡션 드롭아웃 10%, seed 1337

> 원칙: 한 번에 하나만 바꾼다. 어휘(팔레트 크기)나 데이터가 바뀌면 loss를 직접 비교하지 않고, 같은 프롬프트로 만든 샘플 그림을 비교한다.

---

## exp1: 기준 실험 (원본 4,097색)

```bash
python prepare.py --limit 200000
python train.py --max_steps 2000 \
  --prompts "desktop computer,coffee cup,printer,gold coin,office chair,smartphone,cardboard box,potted plant"
```

| 항목 | 값 |
|---|---|
| 데이터 | 무작위 20만 장 (학습 199,404 / 검증 596), 서로 다른 캡션 196,725종 |
| 팔레트 | 원본 4,096색 + 투명 |
| 파라미터 | 12.5M (어휘가 4,355개라 임베딩과 출력층이 큼) |
| 속도 | 약 1,218 ms/step |
| val loss | 1.731 (2,000스텝, 마지막이 최저 → 과적합 없음) |

관찰
- 1,000스텝: 색 덩어리와 외곽선이 생기기 시작합니다.
- 2,000스텝: 어두운 외곽선, 2~3단 명암, 투명 배경 같은 **픽셀아트 스타일은 확실히 배웠습니다.**
- 캡션을 따르는 능력은 약합니다. `desktop computer`가 납작한 파란 물체로, `gold coin`이 회색 덩어리로 나왔습니다.

## exp32: Endesga 32 팔레트

```bash
python prepare.py --limit 200000 --palette_file palettes/endesga-32.hex --out data32
python train.py --data data32/dataset.npz --out runs/exp32 --max_steps 20000 \
  --prompts "desktop computer,coffee cup,printer,gold coin,office chair,smartphone,cardboard box,potted plant"
```

- 팔레트 변환: 원본의 각 색을 **Lab 색공간**에서 가장 가까운 Endesga 32 색으로 바꿉니다. RGB 거리보다 사람이 느끼는 색 차이에 가깝습니다.
- 어휘 4,355 → 291, 파라미터 12.5M → 10.9M

| 항목 | exp1 | exp32 |
|---|---|---|
| ms/step | 1,218 | 약 1,100 (1,077~1,149) |
| val loss @2,000 | 1.731 | 0.727 (어휘가 달라 직접 비교 불가) |
| val loss @20,000 | | 0.596 |

해석
- 속도는 약 10%만 빨라졌습니다. 어휘를 줄이면 임베딩과 출력층만 작아지는데, 계산 대부분은 트랜스포머 블록(어텐션 + MLP)에서 일어나기 때문입니다.
- 장점은 속도보다 **출력이 처음부터 게임 팔레트로 나온다는 것**입니다.
- 2만 스텝까지 val loss가 꾸준히 내려갔지만, 캡션 일치도는 여전히 아쉬웠습니다. 긴 캡션이 거의 다 서로 달라서, 같은 물건을 가리키는 표현이 흩어져 있는 것이 원인으로 보였습니다.

## exp_office: 짧은 품목명 300종

```bash
python prepare.py --use_objects --objects_file labels/office300_v1.txt \
  --palette_file palettes/endesga-32.hex --limit 0 --out data_office
python train.py --data data_office/dataset.npz --out runs/exp_office --max_steps 20000 \
  --prompts "desktop computer,printer,office chair,mug,coffee pot,desk,computer monitor,microwave oven"
```

- 바꾼 것: 라벨을 긴 캡션 대신 데이터셋의 `objects.json` 품목명(예: `office chair`)으로 바꾸고, 게임에 쓸 300종 목록과 정확히 일치하는 것만 남겼습니다.
- 데이터: 77,803장 (학습 77,441 / 검증 362)
- val loss: 0.790 (500) → 0.602 (2,000) → 0.463 (10,000) → **0.438 (20,000)**

결과
- 캡션 일치도가 크게 좋아졌습니다. 컴퓨터, 프린터, 의자, 머그, 커피포트, 책상, 모니터, 전자레인지가 모두 알아볼 수 있는 형태로 나옵니다.
- 사무실 아이템 20종 생성: `scripts/sample_office.sh` → `assets/office_items_grid.png`

## exp_office_v2: 품목 목록 v2

v1 목록을 실제 게임에 필요한 품목과 맞춰보니 문제가 있었습니다.
- 칼 종류(chef's knife, steak knife 등), 조리도구, 약병처럼 사무실 게임에 필요 없는 품목이 많았습니다.
- 화이트보드, 서버랙, 책장, 프로젝터, 쓰레기통처럼 꼭 필요한 품목은 빠져 있었습니다.

→ **46종을 빼고 46종을 넣었습니다** (`labels/office300_v2.txt`). 데이터는 76,256장 (학습 75,908 / 검증 348)입니다.

```bash
python prepare.py --use_objects --objects_file labels/office300_v2.txt \
  --palette_file palettes/endesga-32.hex --limit 0 --out data_office2
bash scripts/train_office_v2.sh   # exp_office 20,000스텝에서 이어서 28,000스텝까지
```

- val loss (v2 검증 세트): 0.462 (20,500) → 0.454 (25,000) → 0.451 (28,000)
- ⚠️ 이 실험의 28,000스텝 가중치는 이후 exp_office 체크포인트로 덮어써져서 남아 있지 않습니다. loss 기록과 학습 중 샘플만 남았습니다. 교훈: 실험 폴더의 체크포인트는 읽기 전용으로 보관하거나 별도로 백업할 것.

## ft: 약한 품목 집중 파인튜닝

- 출발점: `runs/exp_office_v2/best.pt` (위 사정으로 실제 가중치는 exp_office 20,000스텝과 동일)
- v2 목록 중 생성 품질이 약한 품목 위주로 390스텝 추가 학습 (CPU, batch 16, lr 1.5e-4)
- 이 단계의 학습 스크립트는 레포에 포함되어 있지 않습니다. 체크포인트에 남은 설정값만 기록했습니다.

결과 (같은 프롬프트, 같은 시드, temperature 0.6, `scripts/compare_ft.sh`)

| 프롬프트 | exp_office | ft |
|---|---|---|
| whiteboard | 책상, 탁자 | 다리 달린 화이트보드 |
| server rack | 나무 상자 | 어두운 랙 + LED |
| bookshelf | 칼, 도구 | 책이 꽂힌 책장 |
| espresso machine | 형태 불분명 | 에스프레소 머신 |
| trash can | 의자, 벤치 | 쓰레기통 |
| projector | 둥근 통 | 렌즈가 있는 프로젝터 |
| envelope letter | 병 | 봉투 |
| money bag | 녹색 항아리 | 돈주머니 |

8개 모두 v1 목록에 없고 v2에서 새로 넣은 품목입니다. 학습하지 않은 캡션이 들어오면 모델은 이미 배운 다른 물건으로 대신 그린다는 것을 확인했습니다.

---

## 남은 과제

- 학습 목록 밖의 캡션(pizza, cake, trophy 등)은 여전히 다른 물건으로 대체됩니다. → 게임 품목을 먼저 확정하고, 그 품목이 데이터에 충분한지 확인한 뒤 목록에 넣기
- 정량 평가 부재: 지금은 눈으로 비교합니다. 다음 단계로는 생성 이미지에 대한 분류기 정확도나 CLIP 점수 같은 자동 지표를 검토할 수 있습니다.
- 후보 실험: CFG 세기 (1 / 3 / 5), temperature, 모델 크기 (4층·256 vs 8층·512)
