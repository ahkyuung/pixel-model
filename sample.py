"""4단계: 학습한 모델로 그림 그리기.

사용 예:
    python sample.py --prompt "graphics card" --prompt "iced americano" --n 8
    python sample.py --prompt "red apple" --guidance 1   # CFG 끄기(비교용)

결과:
    out/grid.png           한눈에 보는 확대 미리보기 (줄마다 프롬프트 하나)
    out/<프롬프트>_<번호>.png   게임에 바로 쓸 수 있는 실제 16x16 PNG
"""

import argparse
import re
from pathlib import Path

import torch

from common import pick_device, save_grid, save_sprite
from model import GPTConfig, PixelGPT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/exp1/best.pt")
    ap.add_argument("--prompt", action="append", required=True)
    ap.add_argument("--n", type=int, default=8, help="프롬프트마다 몇 장")
    ap.add_argument("--guidance", type=float, default=3.0)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top_k", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = pick_device(args.device)
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = PixelGPT(GPTConfig(**ck["config"])).to(device)
    model.load_state_dict(ck["model"])
    palette = ck["palette"]
    torch.manual_seed(args.seed)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    all_toks = []
    for p in args.prompt:
        toks = model.generate([p] * args.n, guidance=args.guidance,
                              temperature=args.temperature, top_k=args.top_k).numpy()
        slug = re.sub(r"[^a-z0-9]+", "_", p.lower()).strip("_") or "sprite"
        for i, t in enumerate(toks):
            save_sprite(t, palette, out / f"{slug}_{i:02d}.png")
        all_toks.extend(toks)
        print(f"'{p}' {args.n}장 완료")
    save_grid(all_toks, palette, out / "grid.png", cols=args.n)
    print(f"미리보기: {out / 'grid.png'}")


if __name__ == "__main__":
    main()
