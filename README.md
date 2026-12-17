# pixel-model

게임용 16×16 픽셀아트 아이템을 그리는 작은 GPT를 **처음부터** 학습한 프로젝트입니다.

캡션(예: `office chair`)을 넣으면 16×16 스프라이트를 생성합니다. 사전학습 모델 없이 약 1,100만 파라미터 트랜스포머를 맥미니(Apple Silicon, MPS)에서 직접 학습했습니다. 언어 모델이 "다음 글자"를 맞히듯, 이 모델은 **"다음 픽셀 색"** 을 맞히도록 학습합니다.

## 생성 결과

<p align="center">
  <img src="assets/showcase.png" width="900" alt="최종 모델로 생성한 사무실 아이템 36종">
</p>

<p align="center">
  <img src="assets/showcase_actual_2x.png" alt="실제 크기에 가까운 스프라이트">
  <br><sub>위: 6배 확대 / 아래: 2배 확대 (실제 게임에서 쓰는 크기에 가까움)</sub>
</p>

최종 모델(ft)로 품목마다 8장씩 생성하고(temperature 0.6, seed 7), 그중 가장 잘 나온 1장씩 골랐습니다. 모든 스프라이트는 Endesga 32 팔레트와 투명 배경으로 바로 출력됩니다. 고르지 않은 원본 결과는 아래에서 볼 수 있습니다.

<details>
<summary>고르지 않은 결과: 사무실 아이템 20종 × 8장 (exp_office 모델)</summary>
<p align="center">
  <img src="assets/office_items_grid.png" width="600" alt="사무실 아이템 20종 × 8장">
</p>
</details>

## 핵심 결과

**학습하지 않은 품목은 엉뚱한 물건이 되고, 품목 목록을 고쳐 다시 학습하면 바로 잡힌다.**

같은 프롬프트, 같은 시드로 비교했습니다. 위에서부터 whiteboard, server rack, bookshelf, espresso machine, trash can, projector, envelope letter, money bag 순서입니다.

| exp_office (품목 목록 v1) | 파인튜닝 후 (품목 목록 v2) |
|:---:|:---:|
| <img src="assets/cmp_exp_office.png" width="380"> | <img src="assets/cmp_exp_office_v2_ft.png" width="380"> |
| 화이트보드 → 책상, 서버랙 → 상자, 책장 → 칼 | 각 품목이 알아볼 수 있는 형태로 생성됨 |

왼쪽 모델은 첫 번째 품목 목록(v1)으로 학습했습니다. 그런데 v1에는 칼, 조리도구처럼 게임에 필요 없는 품목이 많았고, 화이트보드나 서버랙 같은 사무실 물건은 빠져 있었습니다. 처음 보는 캡션이 들어오면 모델은 **이미 배운 다른 물건**으로 대신 그립니다. 목록을 게임에 맞게 46개 바꾼(v2) 뒤 약한 품목 위주로 파인튜닝하자 형태가 제대로 잡혔습니다.

## 모델

| 항목 | 값 |
|---|---|
| 구조 | GPT (nanoGPT와 같은 decoder-only 트랜스포머), 6층 · 6헤드 · 임베딩 384 |
| 파라미터 | 10.9M (33색 팔레트 기준) |
| 입력 시퀀스 | `[캡션 UTF-8 바이트 96칸] [SEP] [픽셀 256개]` = 353 토큰 |
| 어휘 | 픽셀 색 P개 + 바이트 256 + PAD + SEP |
| 손실 | **픽셀 위치에서만** 계산 (캡션 부분은 무시) |
| 생성 | 캡션 드롭아웃 10%로 학습 → **Classifier-Free Guidance** (기본 3.0), 후보를 픽셀 토큰으로 제한 |
| 학습 | AdamW (wd 0.1), lr 3e-4, 워밍업 500 → 코사인 감소, batch 64, grad clip 1.0 |

캡션을 바이트 단위로 넣어서 토크나이저가 따로 없고, 어떤 캡션이든 어휘 밖 문제(OOV) 없이 입력할 수 있습니다.

## 실험 흐름

한 번에 하나씩만 바꿔서 비교했습니다. 자세한 기록은 [docs/experiments.md](docs/experiments.md)에 있습니다.

| 실험 | 바꾼 것 | 데이터 | 스텝 | 결과 |
|---|---|---|---|---|
| exp1 | 기준 | 무작위 20만 장, 원본 4,097색, 긴 캡션 | 2,000 | 픽셀아트 스타일(외곽선, 명암)은 배우지만 캡션은 거의 못 따름 |
| exp32 | 팔레트를 **Endesga 32색**으로 | 같은 20만 장 | 20,000 | 게임 팔레트로 바로 출력. 속도는 약 10%만 빨라짐 |
| exp_office | 라벨을 **짧은 품목명 300종**으로 | 품목 목록 v1, 7.8만 장 | 20,000 | 캡션 일치도가 크게 오름 (위 그리드) |
| exp_office_v2 | 품목 목록 **v2** (46종 교체) | 7.6만 장 | +8,000 | val loss 0.452에서 수렴 (가중치는 보존 안 됨, 기록만 남음) |
| ft | v2의 약한 품목 위주 **집중 파인튜닝** | exp_office 가중치에서 출발 | +390 | 화이트보드, 서버랙 등 해결 (위 비교) |

| exp1 (4,097색, 2천 스텝) | exp32 (32색, 2만 스텝) | exp_office (품목명 300종, 2만 스텝) |
|:---:|:---:|:---:|
| <img src="assets/exp1_step2000.png" width="260"> | <img src="assets/exp32_step20000.png" width="260"> | <img src="assets/exp_office_step20000.png" width="260"> |

## 배운 점

1. **스타일은 빨리, 의미는 늦게 배운다.** 2천 스텝이면 외곽선, 2~3단 명암, 투명 배경 같은 "픽셀아트다움"은 나옵니다. 하지만 캡션이 무엇을 뜻하는지는 훨씬 오래 걸립니다.
2. **라벨 설계가 스텝 수보다 중요했다.** 20만 종에 가까운 서로 다른 긴 캡션(`sleek desktop computer in flat colors` 등)으로는 2만 스텝을 돌려도 캡션 일치도가 낮았습니다. 짧은 품목명 300종으로 바꾸자 같은 스텝에서 결과가 뚜렷하게 좋아졌습니다.
3. **어휘를 줄여도 속도는 별로 안 빨라진다.** 4,097색을 33개로 줄여 파라미터가 12.5M에서 10.9M가 됐지만, 속도는 1,218에서 1,100 ms/step으로 약 10%만 빨라졌습니다. 계산 대부분은 임베딩이나 출력층이 아니라 트랜스포머 블록 안에서 일어나기 때문입니다.
4. **어휘가 다르면 loss를 직접 비교할 수 없다.** 같은 2,000스텝에서 exp1의 val loss는 1.73, exp32는 0.73이지만, 4,097개 중에서 고르는 문제와 33개 중에서 고르는 문제는 난이도가 다릅니다. 실험끼리 비교할 때는 같은 프롬프트로 만든 샘플 그림을 기준으로 삼았습니다.
5. **데이터에 없는 건 못 그린다.** 학습 목록 밖의 캡션(pizza, cake, trophy 등)은 생김새가 비슷한 다른 물건으로 대체됩니다. 게임에 필요한 품목을 먼저 정하고, 그 품목이 데이터에 충분히 있는지부터 확인해야 했습니다.

## 실행 방법

### 학습된 모델로 바로 생성해보기

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.txt

# 최종 모델(ft, 약 43MB) 다운로드
curl -L -o pixelgpt_office_ft.pt \
  https://github.com/ahkyuung/pixel-model/releases/download/v0.1/pixelgpt_office_ft.pt

python sample.py --ckpt pixelgpt_office_ft.pt --temperature 0.6 --n 8 \
  --prompt "whiteboard" --prompt "server rack" --prompt "office chair"
# → outputs/grid.png (확대 미리보기) + outputs/*.png (실제 16x16)
```

학습한 품목 이름은 [labels/office300_v2.txt](labels/office300_v2.txt)에 있습니다. 목록에 있는 이름을 그대로 넣어야 결과가 가장 좋습니다.

### 처음부터 학습하기

```bash
# 1) 데이터 준비: Hugging Face에서 받아 팔레트를 변환하고 품목을 필터링 (원본 zip 약 259MB)
python prepare.py --use_objects --objects_file labels/office300_v2.txt \
  --palette_file palettes/endesga-32.hex --limit 0 --out data_office2

# 2) 학습: 학습 중 runs/<이름>/samples/에 미리보기 그림이 저장됨
python train.py --data data_office2/dataset.npz --out runs/office --max_steps 20000 \
  --prompts "desktop computer,printer,office chair,mug,coffee pot,desk,computer monitor,microwave oven"

# 3) 생성: 프롬프트마다 8장 → outputs/grid.png + 실제 16x16 PNG
python sample.py --ckpt runs/office/best.pt --prompt "office chair" --prompt "mug" --n 8 --temperature 0.6
```

`sample.py` 옵션: `--guidance` (CFG 세기, 1이면 끔), `--temperature`, `--top_k`, `--seed`

## 파일 구조

```
pixel-model/
├── common.py        시퀀스 구조, 캡션 인코딩, 렌더링, 장치 선택
├── prepare.py       데이터 다운로드 → 팔레트 변환(Lab 색공간 최근접) → 필터링 → dataset.npz
├── model.py         PixelGPT + CFG 생성
├── train.py         학습 루프, 검증, 체크포인트, 샘플 저장, 이어서 학습(--resume)
├── sample.py        체크포인트로 스프라이트 생성
├── labels/          학습 품목 목록 (v1, v2)
├── palettes/        Endesga 32 팔레트
├── scripts/         실험에 쓴 명령어 모음
├── assets/          README 이미지
└── docs/            실험 기록
```

## 데이터와 출처

- 데이터셋: [Angais/pixel-art-atlas-1.4m](https://huggingface.co/datasets/Angais/pixel-art-atlas-1.4m) (CC0 1.0, 약 140만 장, 16×16 RGBA). AI(Krea 2)로 생성한 이미지라 생성 도구의 라이선스 조건은 별도로 확인해야 합니다.
- 팔레트: [Endesga 32](https://lospec.com/palette-list/endesga-32) (ENDESGA)
- 모델 구조: [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT)를 참고했습니다.
