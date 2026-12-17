#!/bin/bash
# 같은 프롬프트·같은 시드로 두 체크포인트 비교 (README의 비교 이미지)
set -e
PROMPTS=(--prompt "whiteboard" --prompt "server rack" --prompt "bookshelf" --prompt "espresso machine"
         --prompt "trash can" --prompt "projector" --prompt "envelope letter" --prompt "money bag")
for m in exp_office exp_office_v2_ft; do
  python sample.py --ckpt runs/$m/best.pt --temperature 0.6 --n 8 --seed 0 --out outputs_cmp/$m "${PROMPTS[@]}"
done
