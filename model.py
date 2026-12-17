"""2단계: 모델 정의. 아주 작은 GPT예요.

Karpathy의 nanoGPT와 같은 구조예요:
    토큰 임베딩 + 위치 임베딩 → 트랜스포머 블록 N개 → 다음 토큰 확률

"다음 글자 맞히기"를 배우는 것처럼, 여기서는 "다음 픽셀 색 맞히기"를 배워요.
캡션을 앞에 붙여주니까, 캡션에 맞는 픽셀을 고르는 법도 같이 배워요.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import BLOCK_SIZE, N_PIXELS, build_prefix


@dataclass
class GPTConfig:
    vocab_size: int
    n_colors: int
    block_size: int = BLOCK_SIZE
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.1


class SelfAttention(nn.Module):
    """각 위치가 '앞쪽' 토큰들만 보고 정보를 모아요(causal)."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.dropout = cfg.dropout
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            dropout_p=self.dropout if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = SelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd),
            nn.GELU(),
            nn.Linear(4 * cfg.n_embd, cfg.n_embd),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class PixelGPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight  # 입력/출력 임베딩 공유(파라미터 절약)
        self.apply(self._init)
        for name, p in self.named_parameters():
            if name.endswith("proj.weight") or name.endswith("mlp.2.weight"):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        for blk in self.blocks:
            x = blk(x)
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                   targets.reshape(-1), ignore_index=-100)
        return logits, loss

    @torch.no_grad()
    def generate(self, prompts, guidance: float = 3.0, temperature: float = 1.0,
                 top_k: int = 0):
        """캡션 목록 -> 픽셀 토큰 (len(prompts), 256).

        guidance(CFG): '캡션 있을 때'와 '캡션 없을 때'의 예측 차이를 몇 배로 키울지.
            1.0 = 캡션만 사용, 클수록 캡션을 강하게 따라요(너무 크면 그림이 깨져요).
        """
        self.eval()
        dev = next(self.parameters()).device
        P = self.cfg.n_colors
        B = len(prompts)
        use_cfg = guidance != 1.0
        seq = build_prefix(prompts, P)
        if use_cfg:
            seq = torch.cat([seq, build_prefix(prompts, P, drop=True)], 0)
        seq = seq.to(dev)
        for _ in range(N_PIXELS):
            logits, _ = self(seq)
            logits = logits[:, -1, :P].float() / max(temperature, 1e-5)  # 픽셀 토큰만 후보
            if use_cfg:
                cond, uncond = logits[:B], logits[B:]
                logits = uncond + guidance * (cond - uncond)
            if top_k and top_k < P:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = -float("inf")
            nxt = torch.multinomial(F.softmax(logits, dim=-1), 1)
            if use_cfg:
                nxt = torch.cat([nxt, nxt], 0)
            seq = torch.cat([seq, nxt], 1)
        return seq[:B, -N_PIXELS:].cpu()
