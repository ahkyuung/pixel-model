#!/bin/bash
# 사무실 아이템 20종을 8장씩 생성 → outputs_office/
# (README의 assets/office_items_grid.png를 만든 명령)
set -e
python sample.py --ckpt runs/exp_office/best.pt --temperature 0.6 --n 8 --out outputs_office \
  --prompt "desktop computer" --prompt "computer monitor" --prompt "computer tower" \
  --prompt "laptop" --prompt "keyboard" --prompt "computer mouse" \
  --prompt "desk" --prompt "writing desk" --prompt "office chair" --prompt "sofa" \
  --prompt "mug" --prompt "coffee pot" --prompt "coffee maker" \
  --prompt "printer" --prompt "microwave oven" --prompt "refrigerator" \
  --prompt "smartphone" --prompt "sticky note pad" --prompt "notebook" --prompt "wall clock"
