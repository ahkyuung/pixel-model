#!/bin/bash
# exp_office(20,000스텝)에서 이어서, 품목 목록 v2 데이터로 28,000스텝까지 학습
set -e
OUT=runs/exp_office_v2

# 출발점 준비: 이미 있으면 덮어쓰지 않음 (두 번 돌려도 안전)
if [ -f "$OUT/last.pt" ]; then
  echo "$OUT/last.pt 가 이미 있어요. 그 지점에서 이어갑니다."
else
  mkdir -p "$OUT"
  cp runs/exp_office/last.pt "$OUT/last.pt"
  cp runs/exp_office/best.pt "$OUT/best.pt"
  echo "runs/exp_office → $OUT 복사 완료 (20,000스텝 지점에서 출발)"
fi

caffeinate -i python train.py \
  --data data_office2/dataset.npz \
  --out "$OUT" \
  --resume \
  --max_steps 28000 \
  --prompts "whiteboard,server rack,trash can,bookshelf,cardboard box,projector,printer,mug"
