"""1단계: 데이터 준비.

허깅페이스에서 pixel-art-atlas-1.4m의 zip(약 259MB)을 받아서,
학습용 파일 data/dataset.npz 하나로 정리해요.

사용 예:
    python prepare.py                         # 전체(약 140만 장)
    python prepare.py --limit 200000          # 무작위 20만 장만
    python prepare.py --keywords apple,coffee,computer,coin

    # 게임 팔레트(예: Endesga 32)로 색을 바꿔서 준비하기
    python prepare.py --limit 200000 --palette_file palettes/endesga-32.hex --out data32
      → 원본의 4096색을 .hex 파일의 색으로 바꿔요(가장 비슷한 색으로).
        .hex 파일은 Lospec 팔레트 페이지의 Downloads에서 받을 수 있어요.
"""

import argparse
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download

from common import MAX_TEXT, encode_caption, save_grid

REPO_ID = "Angais/pixel-art-atlas-1.4m"
ZIP_NAME = "pixel-art-16x16-1.4m.zip"
NEEDED = {"tokens.npy", "palette.npy", "captions.json", "objects.json", "split.npy"}


def extract(raw: Path):
    if all((raw / n).exists() for n in NEEDED):
        print("이미 압축이 풀려 있어요. 다운로드를 건너뛰어요.")
        return
    print("zip 다운로드 중... (처음 한 번만, 약 259MB)")
    zip_path = hf_hub_download(REPO_ID, ZIP_NAME, repo_type="dataset")
    with zipfile.ZipFile(zip_path) as z:
        for m in z.infolist():
            name = Path(m.filename).name  # 폴더 구조는 무시하고 필요한 파일만 꺼내요
            if name in NEEDED:
                with z.open(m) as src, open(raw / name, "wb") as dst:
                    shutil.copyfileobj(src, dst)
    missing = [n for n in NEEDED if not (raw / n).exists()]
    if missing:
        raise SystemExit(f"zip 안에서 파일을 못 찾았어요: {missing}")


def load_hex_palette(path) -> np.ndarray:
    """.hex 파일(한 줄에 색 하나, 예: be4a2f)을 (K, 3) 배열로 읽어요."""
    colors = []
    for line in Path(path).read_text().splitlines():
        h = line.strip().lstrip("#")
        if len(h) == 6:
            colors.append([int(h[i:i + 2], 16) for i in (0, 2, 4)])
    if not colors:
        raise SystemExit(f"{path}에서 색을 하나도 못 읽었어요")
    return np.array(colors, dtype=np.uint8)


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """RGB(0~255) → Lab. 사람 눈이 느끼는 색 차이에 가깝게 비교하려고 써요."""
    c = rgb.astype(np.float64) / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    m = np.array([[0.4124, 0.3576, 0.1805],
                  [0.2126, 0.7152, 0.0722],
                  [0.0193, 0.1192, 0.9505]])
    xyz = c @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    L = 116 * f[:, 1] - 16
    a = 500 * (f[:, 0] - f[:, 1])
    b = 200 * (f[:, 1] - f[:, 2])
    return np.stack([L, a, b], 1)


def remap_palette(src_palette: np.ndarray, target: np.ndarray):
    """원본 팔레트의 각 색을 target에서 가장 비슷한 색으로 연결하는 표를 만들어요.

    반환: (lut, new_palette)
        lut[원본 번호] = 새 번호 (0번 투명은 그대로 0)
        new_palette[0] = 투명 자리(색은 의미 없음), 1~K = target 색
    """
    src = np.asarray(src_palette)[:, :3].astype(np.float64)
    if src.max() <= 1.0:  # 0~1 범위로 저장된 경우 대비
        src = src * 255
    src_lab = rgb_to_lab(np.clip(src, 0, 255))
    tgt_lab = rgb_to_lab(target)
    dist = ((src_lab[:, None, :] - tgt_lab[None, :, :]) ** 2).sum(-1)
    nearest = dist.argmin(1)
    lut = (nearest + 1).astype(np.uint8)
    lut[0] = 0
    new_palette = np.vstack([np.zeros((1, 3), np.uint8), target])
    return lut, new_palette


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--raw", default="data/raw", help="원본 압축을 풀어둘 폴더(여러 번 재사용)")
    ap.add_argument("--palette_file", default="",
                    help="게임 팔레트 .hex 파일. 주면 모든 색을 이 팔레트로 바꿔요")
    ap.add_argument("--keywords", default="",
                    help="쉼표로 구분. 캡션이나 subject에 하나라도 들어간 것만 남겨요")
    ap.add_argument("--use_objects", action="store_true",
                    help="긴 캡션 대신 objects.json의 짧은 품목명을 학습 라벨로 써요")
    ap.add_argument("--objects_file", default="",
                    help="한 줄에 품목명 하나. 그 목록과 정확히 일치하는 것만 남겨요")
    ap.add_argument("--limit", type=int, default=0, help="0이면 전부 사용")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    raw = Path(args.raw)
    raw.mkdir(parents=True, exist_ok=True)
    extract(raw)

    tokens = np.load(raw / "tokens.npy", mmap_mode="r", allow_pickle=False)
    palette = np.load(raw / "palette.npy", allow_pickle=False)
    split = np.load(raw / "split.npy", allow_pickle=False)
    with open(raw / "captions.json", encoding="utf-8") as f:
        captions = json.load(f)
    with open(raw / "objects.json", encoding="utf-8") as f:
        objects = json.load(f)

    labels = [str(o) for o in objects] if args.use_objects else list(captions)

    print(f"tokens  : {tokens.shape} {tokens.dtype}")
    print(f"palette : {palette.shape} {palette.dtype}  (색 {len(palette)}개, 0번 = 투명)")
    print(f"라벨    : {len(labels)}개 "
          f"(출처 = {'objects.json 품목명' if args.use_objects else 'captions.json 캡션'}, "
          f"서로 다른 라벨 {len(set(labels))}종)")
    print("라벨 예시:")
    for c in labels[:10]:
        print("   -", c)

    idx = np.arange(len(labels))
    if args.objects_file:
        wanted = {ln.strip().lower() for ln in
                  Path(args.objects_file).read_text(encoding="utf-8").splitlines() if ln.strip()}
        idx = np.array([i for i in idx if labels[i].lower() in wanted], dtype=np.int64)
        got = {labels[i].lower() for i in idx}
        print(f"품목 목록 {len(wanted)}종 → {len(idx)}개 남음 "
              f"(목록 중 {len(got)}종이 실제로 있었어요)")
        if wanted - got:
            print(f"   ⚠️ 데이터에 없는 품목 {len(wanted - got)}개: {sorted(wanted - got)[:8]}")
    if args.keywords:
        kws = [k.strip().lower() for k in args.keywords.split(",") if k.strip()]
        keep = [i for i in idx
                if any(k in captions[i].lower() or k in str(objects[i]).lower() for k in kws)]
        idx = np.array(keep, dtype=np.int64)
        print(f"키워드 {kws} → {len(idx)}개 남음")
    if args.limit and len(idx) > args.limit:
        rng = np.random.default_rng(args.seed)
        idx = np.sort(rng.choice(idx, size=args.limit, replace=False))
        print(f"무작위로 {len(idx)}개만 사용")
    if len(idx) == 0:
        raise SystemExit("남은 데이터가 없어요. 키워드를 바꿔보세요.")

    print(f"라벨 인코딩 중... (남은 라벨 {len({labels[i] for i in idx})}종)")
    text = np.zeros((len(idx), MAX_TEXT), dtype=np.uint8)
    text_len = np.zeros(len(idx), dtype=np.uint8)
    for j, i in enumerate(idx):
        b = encode_caption(labels[i])
        text[j, : len(b)] = b
        text_len[j] = len(b)

    tok_sel = np.ascontiguousarray(tokens[idx])
    split_sel = np.asarray(split)[idx]

    if args.palette_file:
        target = load_hex_palette(args.palette_file)
        lut, palette = remap_palette(palette, target)
        tok_sel = lut[tok_sel]
        used = len(np.unique(tok_sel))
        print(f"팔레트 변환: 원본 {len(lut)}색 → {len(target)}색 (+투명). "
              f"실제로 쓰인 번호 {used}개")
    np.savez(out / "dataset.npz", tokens=tok_sel, text=text, text_len=text_len,
             split=split_sel, palette=palette)
    print(f"저장 완료: {out / 'dataset.npz'}  (학습 {int((split_sel == 0).sum())}개, "
          f"검증 {int((split_sel == 1).sum())}개)")

    save_grid(tok_sel[:64], palette, out / "preview.png")
    print(f"미리보기: {out / 'preview.png'}  ← 열어서 데이터가 어떻게 생겼는지 확인해 보세요")


if __name__ == "__main__":
    main()
