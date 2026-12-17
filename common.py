"""공통 설정과 도우미 함수.

시퀀스 구조 (모델이 보는 '문장' 한 줄):
    [캡션 글자 96칸] [SEP] [픽셀 256개]
    - 캡션은 UTF-8 바이트 단위로 넣어요. 남는 칸은 PAD로 채워요.
    - 픽셀은 팔레트 번호(0 = 투명)예요. 16x16을 한 줄로 편 것이에요.

토큰 번호 배치 (P = 팔레트 색 개수):
    0 ~ P-1        : 픽셀(팔레트 번호)
    P ~ P+255      : 캡션 바이트
    P+256          : PAD (빈칸)
    P+257          : SEP (캡션 끝, 그림 시작)
"""

import numpy as np
import torch
from PIL import Image

MAX_TEXT = 96          # 캡션 최대 길이(바이트)
N_PIXELS = 256         # 16 x 16
SIDE = 16
SEQ_LEN = MAX_TEXT + 1 + N_PIXELS  # 353
BLOCK_SIZE = SEQ_LEN - 1           # 모델 입력 길이 352


def vocab_info(n_colors: int):
    pad = n_colors + 256
    sep = n_colors + 257
    vocab_size = n_colors + 258
    return pad, sep, vocab_size


def encode_caption(text: str) -> np.ndarray:
    """캡션을 소문자 UTF-8 바이트 배열(최대 96)로 바꿔요."""
    b = text.strip().lower().encode("utf-8")[:MAX_TEXT]
    return np.frombuffer(b, dtype=np.uint8)


def build_prefix(texts, n_colors: int, drop: bool = False) -> torch.Tensor:
    """캡션들을 [캡션 96칸][SEP] 형태의 토큰 텐서로 만들어요.

    drop=True면 캡션을 전부 비워요(무조건부 생성용, CFG에 사용).
    """
    pad, sep, _ = vocab_info(n_colors)
    out = torch.full((len(texts), MAX_TEXT + 1), pad, dtype=torch.long)
    out[:, -1] = sep
    if not drop:
        for i, t in enumerate(texts):
            b = encode_caption(t)
            out[i, : len(b)] = torch.from_numpy(b.astype(np.int64)) + n_colors
    return out


def tokens_to_rgba(tokens, palette: np.ndarray) -> np.ndarray:
    """픽셀 토큰 256개 -> 16x16 RGBA 배열. 0번은 투명이에요."""
    pix = np.asarray(tokens, dtype=np.int64).reshape(SIDE, SIDE)
    rgb = palette[pix][..., :3].astype(np.uint8)
    alpha = ((pix != 0).astype(np.uint8) * 255)
    return np.dstack((rgb, alpha))


def save_sprite(tokens, palette, path, scale: int = 1):
    img = Image.fromarray(tokens_to_rgba(tokens, palette), "RGBA")
    if scale > 1:
        img = img.resize((SIDE * scale, SIDE * scale), Image.NEAREST)
    img.save(path)


def save_grid(token_list, palette, path, scale: int = 8, cols: int = 8,
              bg=(232, 224, 208, 255)):
    """여러 스프라이트를 한 장에 모아 저장해요(확대는 Nearest Neighbor)."""
    n = len(token_list)
    cols = max(1, min(cols, n))
    rows = (n + cols - 1) // cols
    cell = SIDE * scale
    gap = scale
    W = cols * cell + (cols + 1) * gap
    H = rows * cell + (rows + 1) * gap
    canvas = Image.new("RGBA", (W, H), bg)
    for i, tok in enumerate(token_list):
        img = Image.fromarray(tokens_to_rgba(tok, palette), "RGBA")
        img = img.resize((cell, cell), Image.NEAREST)
        r, c = divmod(i, cols)
        x = gap + c * (cell + gap)
        y = gap + r * (cell + gap)
        canvas.alpha_composite(img, (x, y))
    canvas.save(path)


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")   # 맥(애플 실리콘) GPU
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
