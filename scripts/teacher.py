"""蒸留の先生: Sarashina2.2(同じトークナイザ、語彙 102,400)。

生徒の入力には先生の知らない特殊トークン(文体タグ・役割など、id >= 102,400)が混じる。
先生には特殊トークンを抜いて詰めた列を読ませ、生徒の各位置に対応づけ直す:
  生徒の位置 j(次の j+1 を当てる)で、j+1 が普通のトークンなら、先生の詰めた列で j+1 の1つ前の位置の
  出力が「次は j+1 の場所に来るトークン」の分布になる。j+1 が特殊トークンなら蒸留しない(CE だけ)。
"""
from __future__ import annotations

from pathlib import Path

import torch


class Teacher:
    def __init__(self, path: str | Path, alpha: float, dev="cuda"):
        from transformers import AutoModelForCausalLM
        m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="sdpa")
        self.model = m.to(dev).eval().requires_grad_(False)
        self.w = self.model.lm_head.weight
        self.vocab = self.w.shape[0]
        self.alpha = alpha
        self.n_params = sum(p.numel() for p in self.model.parameters())

    @torch.no_grad()
    def __call__(self, x: torch.Tensor):
        B, T = x.shape
        keep = x < self.vocab
        c = keep.cumsum(1) - 1
        Lc = int(keep.sum(1).max())
        comp = x.new_zeros(B, Lc + 1)
        comp.scatter_(1, torch.where(keep, c, Lc), torch.where(keep, x, 0))
        comp = comp[:, :Lc]  # 短い行の末尾は 0 で埋まる(因果的なので前には影響しない)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = self.model.model(input_ids=comp).last_hidden_state
        idx = c[:, 1:] - 1
        mask = keep[:, 1:] & (idx >= 0)
        h_al = torch.gather(h, 1, idx.clamp_min(0)[..., None].expand(-1, -1, h.shape[-1]))
        return h_al, self.w, mask, self.alpha
