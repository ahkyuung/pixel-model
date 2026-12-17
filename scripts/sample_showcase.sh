#!/bin/bash
# README 상단 쇼케이스의 후보 생성: 품목 46종 × 8장 (최종 모델, seed 7)
# 이 중 품목마다 가장 잘 나온 1장을 골라 assets/showcase.png를 만들었어요.
set -e
CKPT=${1:-pixelgpt_office_ft.pt}
ITEMS=("desktop computer" "computer monitor" "laptop" "keyboard" "computer mouse" "office chair" "desk"
  "mug" "coffee pot" "coffee maker" "espresso machine" "printer" "microwave oven" "refrigerator"
  "smartphone" "wall clock" "alarm clock" "desk lamp" "whiteboard" "server rack" "bookshelf"
  "trash can" "projector" "cardboard box" "money bag" "coin" "flower pot" "envelope letter"
  "backpack" "headphones" "water bottle" "floppy disk" "hard drive" "takeaway coffee cup"
  "arcade cabinet" "sofa" "calculator" "notebook" "sticky note pad" "basket" "table lamp"
  "security camera" "microphone" "wallet" "banknote" "battery pack")
ARGS=()
for p in "${ITEMS[@]}"; do ARGS+=(--prompt "$p"); done
python sample.py --ckpt "$CKPT" --temperature 0.6 --n 8 --seed 7 --out outputs_showcase "${ARGS[@]}"
