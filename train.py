"""3단계: 학습.

사용 예:
    python train.py                          # 기본 설정(약 1천만 파라미터)
    python train.py --max_steps 2000         # 짧게 한 바퀴 돌려보기
    python train.py --resume                 # 이어서 학습

학습 중에 runs/<이름>/samples/ 폴더에 그림이 저장돼요.
스텝이 늘수록 노이즈 → 덩어리 → 물체 모양으로 변하는 걸 볼 수 있어요.
"""

import argparse
import csv
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from common import MAX_TEXT, pick_device, save_grid, vocab_info
from model import GPTConfig, PixelGPT

DEFAULT_PROMPTS = [
    "red apple", "cup of coffee", "laptop computer", "gold coin",
    "potted plant", "keyboard", "energy drink can", "treasure chest",
]


def get_batch(data, ids, P, drop_p, device):
    pad, sep, _ = vocab_info(P)
    pix = torch.from_numpy(data["tokens"][ids].astype(np.int64))       # (B, 256)
    txt = torch.from_numpy(data["text"][ids].astype(np.int64)) + P     # (B, 96)
    tlen = torch.from_numpy(data["text_len"][ids].astype(np.int64))
    is_pad = torch.arange(MAX_TEXT)[None, :] >= tlen[:, None]
    if drop_p > 0:  # 일부 캡션을 지워서 '캡션 없이 그리기'도 배우게 해요(CFG용)
        is_pad |= (torch.rand(len(ids)) < drop_p)[:, None]
    txt[is_pad] = pad
    seq = torch.cat([txt, torch.full((len(ids), 1), sep), pix], 1)    # (B, 353)
    x = seq[:, :-1]
    y = seq[:, 1:].clone()
    y[:, :MAX_TEXT] = -100   # 캡션 부분은 채점하지 않아요. 픽셀만 맞히면 돼요.
    return x.to(device), y.to(device)


def lr_at(step, args):
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    t = min(1.0, (step - args.warmup) / max(1, args.max_steps - args.warmup))
    return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t)))


@torch.no_grad()
def evaluate(model, data, val_ids, P, args, device):
    model.eval()
    losses = []
    rng = np.random.default_rng(123)
    for _ in range(args.eval_batches):
        ids = rng.choice(val_ids, size=min(args.batch, len(val_ids)), replace=False)
        x, y = get_batch(data, ids, P, 0.0, device)
        _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/dataset.npz")
    ap.add_argument("--out", default="runs/exp1")
    ap.add_argument("--n_layer", type=int, default=6)
    ap.add_argument("--n_head", type=int, default=6)
    ap.add_argument("--n_embd", type=int, default=384)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--max_steps", type=int, default=20000)
    ap.add_argument("--drop_caption", type=float, default=0.1)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--eval_batches", type=int, default=20)
    ap.add_argument("--sample_every", type=int, default=1000)
    ap.add_argument("--prompts", default=",".join(DEFAULT_PROMPTS),
                    help="학습 중 미리보기에 쓸 캡션(쉼표 구분)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = pick_device(args.device)
    out = Path(args.out)
    (out / "samples").mkdir(parents=True, exist_ok=True)

    print("데이터 불러오는 중...")
    npz = np.load(args.data, allow_pickle=False)
    data = {k: npz[k] for k in ["tokens", "text", "text_len", "split"]}
    palette = npz["palette"]
    P = len(palette)
    train_ids = np.where(data["split"] == 0)[0]
    val_ids = np.where(data["split"] == 1)[0]
    if len(val_ids) < args.batch:  # 검증 데이터가 너무 적으면 학습 데이터 일부를 떼어 써요
        n = max(args.batch, len(train_ids) // 100)
        val_ids, train_ids = train_ids[-n:], train_ids[:-n]
    print(f"학습 {len(train_ids):,}개 / 검증 {len(val_ids):,}개 / 색 {P}개 / 장치 {device}")

    _, _, vocab_size = vocab_info(P)
    cfg = GPTConfig(vocab_size=vocab_size, n_colors=P, n_layer=args.n_layer,
                    n_head=args.n_head, n_embd=args.n_embd, dropout=args.dropout)
    model = PixelGPT(cfg).to(device)
    print(f"모델 파라미터: {model.num_params() / 1e6:.1f}M")

    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95))

    step, best_val = 0, float("inf")
    ckpt_last = out / "last.pt"
    if args.resume and ckpt_last.exists():
        ck = torch.load(ckpt_last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step, best_val = ck["step"], ck.get("best_val", best_val)
        print(f"{step} 스텝부터 이어서 학습해요")

    with open(out / "config.json", "w") as f:
        json.dump({"model": asdict(cfg), "train": vars(args)}, f, indent=2, ensure_ascii=False)

    log_path = out / "loss_log.csv"
    log_f = open(log_path, "a", newline="")
    log = csv.writer(log_f)
    if log_path.stat().st_size == 0:
        log.writerow(["step", "train_loss", "val_loss", "lr"])

    prompts = [p.strip() for p in args.prompts.split(",") if p.strip()]

    def save_ckpt(path):
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "config": asdict(cfg), "palette": palette, "step": step,
                    "best_val": best_val}, path)

    model.train()
    t0 = time.time()
    running = 0.0
    while step < args.max_steps:
        lr = lr_at(step, args)
        for g in opt.param_groups:
            g["lr"] = lr
        ids = train_ids[np.random.randint(0, len(train_ids), size=args.batch)]
        x, y = get_batch(data, ids, P, args.drop_caption, device)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        running += loss.item()

        if step % args.log_every == 0:
            dt = (time.time() - t0) / args.log_every
            avg = running / args.log_every
            remain = (args.max_steps - step) * dt / 60
            print(f"step {step:>6} | loss {avg:.4f} | lr {lr:.2e} | "
                  f"{dt * 1000:.0f}ms/step | 남은 시간 약 {remain:.0f}분")
            log.writerow([step, f"{avg:.5f}", "", f"{lr:.3e}"])
            log_f.flush()
            running, t0 = 0.0, time.time()

        if step % args.eval_every == 0 or step == args.max_steps:
            val = evaluate(model, data, val_ids, P, args, device)
            tag = ""
            if val < best_val:
                best_val = val
                save_ckpt(out / "best.pt")
                tag = "  ← 최고 기록, best.pt 저장"
            print(f"  [검증] step {step} | val_loss {val:.4f}{tag}")
            log.writerow([step, "", f"{val:.5f}", f"{lr:.3e}"])
            log_f.flush()
            save_ckpt(ckpt_last)
            t0 = time.time()

        if step % args.sample_every == 0 or step == args.max_steps:
            toks = model.generate(prompts, guidance=3.0, temperature=0.9)
            model.train()
            path = out / "samples" / f"step_{step:06d}.png"
            save_grid(list(toks.numpy()), palette, path, cols=len(prompts))
            print(f"  [샘플] {path}  ({', '.join(prompts)})")
            t0 = time.time()

    log_f.close()
    print(f"학습 끝! 최고 val_loss {best_val:.4f} → {out / 'best.pt'}")


if __name__ == "__main__":
    main()
