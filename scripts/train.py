"""jp-chat-1b の学習ループ。

  python scripts/train.py --run t0 --preset tiny --tokens 50M
  torchrun --nproc_per_node 8 scripts/train.py ...   # 複数 GPU(DDP、Linux)

- モデル: Qwen4(--arch qwen4、ハイパーコネクション)か Qwen3.5(--arch qwen35)
- 最適化: 行列は Muon、埋め込み・ノルム・スカラーは AdamW。学習率は WSD(上げる→一定→下げる)
- 文書を詰めた行の中で、文書をまたいで見ない(DocMask)
- ループ: --loop 4:24 --loop-n 1,2 --loop-p 0.5,0.5 で、層 4..23 を1周か2周(ステップごとに抽選)
- MTP: --mtp 0.3 で、1つ先の予測の補助損失を重み 0.3 で足す
- データ: data/tokenized/<名前>/*.bin。--mix 名前:倍率,... で配合(倍率 × 大きさ に比例して抽選)
- ckpt/<run>/last.pt に定期保存。同じ --run で起動すると続きから再開する
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).parent))
from qwen4_model import DocMask, Qwen4ForCausalLM, compile_parts, qwen4_config  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TOK = ROOT / "data" / "tokenized"
VOCAB = 102_528
BOS, EOS = 1, 2

# 形の候補(語彙 102,528、tied)。数字は hidden, 層, FFN, 注意ヘッド, KV ヘッド, ヘッド次元, GDN の k/v ヘッド, GDN ヘッド次元
PRESETS = {
    "tiny": (256, 8, 768, 4, 2, 64, 4, 4, 64),
    "small": (512, 12, 1536, 8, 2, 64, 8, 8, 64),
    "s_deep": (384, 21, 1056, 6, 2, 64, 6, 6, 64),    # small を細く深く(deep40 の縮小版、パラメータ ≈0.93 倍)
    "s_ffn": (512, 9, 2304, 8, 2, 64, 8, 8, 64),      # small の層を減らし MLP を厚く(ffn_heavy の縮小版)
    "m1": (1280, 28, 3584, 10, 2, 128, 10, 10, 128),
    "ffn_heavy": (1280, 24, 4608, 10, 2, 128, 10, 10, 128),  # v1 本番: 24層・FFN厚め(shape_ffn 採用、約769M、DDG×8)
    "m2": (1280, 32, 3584, 10, 2, 128, 10, 10, 128),
    "b": (1536, 36, 4096, 12, 2, 128, 12, 12, 128),
}


def parse_tokens(s: str) -> int:
    m = {"K": 1e3, "M": 1e6, "B": 1e9}
    return int(float(s[:-1]) * m[s[-1].upper()]) if s[-1].upper() in m else int(float(s))


# ---------------------------------------------------------------- データ

class Mixture:
    """複数のデータを、倍率 × 大きさ に比例した確率で混ぜて、長さ T の窓を切り出す。
    各データの最後の val_tokens は検証用に取っておく。"""

    def __init__(self, mix: dict[str, float] | None, T: int, val_tokens: int = 262_144):
        self.T = T
        names = sorted(d.name for d in TOK.iterdir() if d.is_dir() and any(d.glob("*.bin")))
        if mix:
            missing = [n for n in mix if n not in names]
            assert not missing, f"トークン化されていないデータ: {missing}"
            names = [n for n in names if mix.get(n, 0) > 0]
        self.names = names
        self.files, self.val = [], {}
        weights = []
        for n in names:
            arrs = [np.memmap(f, dtype=np.uint32, mode="r") for f in sorted((TOK / n).glob("*.bin"))]
            last = arrs[-1]
            v = min(val_tokens, len(last) // 10)
            self.val[n] = last[len(last) - v:]
            fixed = ROOT / "data" / "val" / f"{n}.bin"  # 固定した検証データ(scripts/make_val.py)があればそちら
            if fixed.exists():
                self.val[n] = np.memmap(fixed, dtype=np.uint32, mode="r")
            arrs[-1] = last[: len(last) - v]
            for a in arrs:
                if len(a) > T + 1:
                    self.files.append((n, a))
            size = sum(len(a) for a in arrs)
            weights.append(size * (mix.get(n, 1.0) if mix else 1.0))
        w = np.array(weights, dtype=np.float64)
        self.p_source = w / w.sum()
        self.by_source = {n: [a for m, a in self.files if m == n] for n in names}

    def describe(self):
        for n, p in zip(self.names, self.p_source):
            size = sum(len(a) for a in self.by_source[n])
            print(f"  {n:20s} {size / 1e6:8.1f}M トークン  抽選 {p * 100:5.1f}%")

    def batch(self, B: int, rng: np.random.Generator, T: int | None = None) -> torch.Tensor:
        """T を渡すと、その長さで切り出す(TST の袋の段階は s 倍の長さを読む)"""
        if T is not None and T != self.T:
            saved, self.T = self.T, T
            try:
                return self.batch(B, rng)
            finally:
                self.T = saved
        out = np.empty((B, self.T), dtype=np.int64)
        src = rng.choice(len(self.names), size=B, p=self.p_source)
        for i, s in enumerate(src):
            arrs = self.by_source[self.names[s]]
            sizes = np.array([max(0, len(a) - self.T) for a in arrs], dtype=np.float64)
            if sizes.sum() > 0:
                a = arrs[rng.choice(len(arrs), p=sizes / sizes.sum())]
                o = rng.integers(0, len(a) - self.T)
                out[i] = a[o: o + self.T]
            else:
                lens = np.array([len(a) for a in arrs], dtype=np.float64)
                a = arrs[rng.choice(len(arrs), p=lens / lens.sum())]
                o = rng.integers(0, len(a))
                out[i] = a[(o + np.arange(self.T)) % len(a)]
        return torch.from_numpy(out)

    def val_batches(self, name: str, B: int, n: int):
        v = self.val[name]
        step = max(1, (len(v) - self.T) // max(1, n * B))
        for k in range(n):
            rows = [v[(k * B + i) * step: (k * B + i) * step + self.T] for i in range(B)]
            rows = [r for r in rows if len(r) == self.T]
            if rows:
                yield torch.from_numpy(np.stack(rows).astype(np.int64))


# ---------------------------------------------------------------- Muon

def newton_schulz(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    tall = G.size(-2) > G.size(-1)
    if tall:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        X = a * X + (b * A + c * A @ A) @ X
    return X.mT if tall else X


class Muon(torch.optim.Optimizer):
    """行列用。更新の大きさは max(1, 出力/入力)^0.5 倍(幅を変えても学習率が移るように)"""

    def __init__(self, params, lr=0.02, momentum=0.95, weight_decay=0.0, buf_dtype=None, chunk=0, variant=""):
        """variant: "" = ふつうの Muon、"plus" = Muon+(直交化のあと列ごとに長さをそろえる、arXiv 2602.21545)、
        "vs" = Muon-VS(直交化の前に勾配のばらつきで割る、arXiv 2601.14603。ばらつきの記録が 1 つ増える)"""
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay))
        self.buf_dtype, self.chunk, self.variant = buf_dtype, chunk, variant

    def _update_var(self, ps, bufs, grads, beta):
        """Muon-VS のばらつき Γ ← βΓ + β(1-β)(前の勢い - 勾配)^2。全体の倍率は直交化で消えるので初期の補正は省く"""
        out = []
        for p, m, gr in zip(ps, bufs, grads):
            st = self.state[p]
            if "var" not in st:
                st["var"] = torch.zeros_like(gr, dtype=self.buf_dtype or gr.dtype)
            v = st["var"].float().mul_(beta).add_((m.float() - gr).square_(), alpha=beta * (1 - beta))
            st["var"].copy_(v)
            out.append(v)
        return torch.stack(out)

    @torch.no_grad()
    def step(self):
        """同じ形の行列はまとめて(バッチで)直交化する。1つずつ計算するのと結果は同じで、呼び出しの回数が減る"""
        for g in self.param_groups:
            by_shape: dict[tuple, list] = {}
            for p in g["params"]:
                if p.grad is not None:
                    by_shape.setdefault(tuple(p.shape), []).append(p)
            groups = []
            for shape, ps in by_shape.items():
                n = self.chunk or len(ps)
                groups += [(shape, ps[i:i + n]) for i in range(0, len(ps), n)]
            for shape, ps in groups:
                bufs = []
                for p in ps:
                    st = self.state[p]
                    if "buf" not in st:
                        st["buf"] = torch.zeros_like(p.grad, dtype=self.buf_dtype or p.grad.dtype)
                    bufs.append(st["buf"])
                grads = [p.grad for p in ps]
                var = self._update_var(ps, bufs, grads, g["momentum"]) if self.variant == "vs" else None
                if bufs[0].dtype != grads[0].dtype:  # bf16 の勢い: 足し込みは fp32 で計算して bf16 に戻す
                    g32 = torch.stack(grads)
                    b32 = torch.stack(bufs).float().lerp_(g32, 1 - g["momentum"])
                    torch._foreach_copy_(bufs, list(b32.unbind(0)))
                    upd = g32.lerp_(b32, g["momentum"])
                    del b32
                else:
                    torch._foreach_lerp_(bufs, grads, 1 - g["momentum"])
                    upd = torch.stack(grads).lerp_(torch.stack(bufs), g["momentum"])  # Nesterov
                if var is not None:
                    upd = upd.div_(var.sqrt_().add_(1e-8))
                    del var
                if len(shape) == 3:  # MoE の専門家: [E, 出力, 入力] を E 個の行列として
                    upd = newton_schulz(upd.reshape(len(ps) * shape[0], shape[1], shape[2])).reshape(len(ps), *shape)
                    scale = max(1.0, shape[1] / shape[2]) ** 0.5
                else:
                    upd = newton_schulz(upd.reshape(len(ps), shape[0], -1)).reshape(len(ps), *shape)
                    scale = max(1.0, shape[0] / ps[0][0].numel()) ** 0.5
                    if self.variant == "plus":  # 列の長さを 1 に。倍率は論文の (出力/入力)^0.5
                        upd = upd.float()
                        upd = upd / (upd.square().sum(dim=-2, keepdim=True) + 1e-8).sqrt()
                        scale = (shape[0] / ps[0][0].numel()) ** 0.5
                torch._foreach_mul_(ps, 1 - g["lr"] * g["weight_decay"])
                torch._foreach_add_(ps, list(upd.to(ps[0].dtype).unbind(0)), alpha=-g["lr"] * scale)


def _pin_cpu(t: torch.Tensor, dtype: torch.dtype | None = None) -> torch.Tensor:
    out = t.detach().to(device="cpu", dtype=dtype or t.dtype).contiguous()
    return out.pin_memory() if torch.cuda.is_available() else out


class OffloadMuon(torch.optim.Optimizer):
    """Muon の CPU オフロード版: GPU 上は bf16 重みのみ常駐し、fp32 マスターと momentum は
    pinned CPU RAM に保持。grad_bufs があるときは fp32 累積勾配から読み、step() 時にチャンク単位で更新する"""

    def __init__(self, params, masters: dict[int, torch.Tensor], lr=0.02, momentum=0.95, weight_decay=0.0,
                 buf_dtype=None, chunk=4, variant="", grad_bufs: dict[int, torch.Tensor] | None = None):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay))
        self.masters = masters
        self.grad_bufs = grad_bufs
        self.buf_dtype, self.chunk, self.variant = buf_dtype, max(1, chunk or 4), variant

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        for st in self.state.values():
            if "buf" in st:
                st["buf"] = _pin_cpu(st["buf"], self.buf_dtype or torch.float32)
            if "var" in st:
                st["var"] = _pin_cpu(st["var"], self.buf_dtype or torch.float32)

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            by_shape: dict[tuple, list] = {}
            for p in g["params"]:
                has_g = (id(p) in self.grad_bufs) if self.grad_bufs is not None else (p.grad is not None)
                if has_g:
                    by_shape.setdefault(tuple(p.shape), []).append(p)
            groups = []
            for shape, ps in by_shape.items():
                n = self.chunk or len(ps)
                groups += [(shape, ps[i:i + n]) for i in range(0, len(ps), n)]
            for shape, ps in groups:
                dev = ps[0].device
                bdtype = self.buf_dtype or torch.float32
                bufs_cpu = []
                for p in ps:
                    st = self.state[p]
                    if "buf" not in st:
                        st["buf"] = _pin_cpu(torch.zeros(shape, dtype=bdtype), bdtype)
                    bufs_cpu.append(st["buf"])
                if self.grad_bufs is not None:
                    grads = [self.grad_bufs.pop(id(p)) for p in ps]
                else:
                    grads = [p.grad.float() for p in ps]
                    for p in ps:
                        p.grad = None
                bufs_g = [b.to(dev, non_blocking=True) for b in bufs_cpu]
                var = None
                if self.variant == "vs":
                    v_out = []
                    for p, mg, gr in zip(ps, bufs_g, grads):
                        st = self.state[p]
                        if "var" not in st:
                            st["var"] = _pin_cpu(torch.zeros(shape, dtype=bdtype), bdtype)
                        vg = st["var"].to(dev, non_blocking=True).float()
                        vg.mul_(g["momentum"]).add_((mg.float() - gr).square_(), alpha=g["momentum"] * (1 - g["momentum"]))
                        st["var"].copy_(vg.to(bdtype), non_blocking=True)
                        v_out.append(vg)
                    var = torch.stack(v_out)
                g32 = torch.stack(grads)
                b32 = torch.stack(bufs_g).float().lerp_(g32, 1 - g["momentum"])
                for bc, b_new in zip(bufs_cpu, b32.to(bdtype).unbind(0)):
                    bc.copy_(b_new)
                upd = g32.lerp_(b32, g["momentum"])
                del b32, bufs_g, grads, g32
                if var is not None:
                    upd = upd.div_(var.sqrt_().add_(1e-8))
                    del var
                if len(shape) == 3:
                    upd = newton_schulz(upd.reshape(len(ps) * shape[0], shape[1], shape[2])).reshape(len(ps), *shape)
                    scale = max(1.0, shape[1] / shape[2]) ** 0.5
                else:
                    upd = newton_schulz(upd.reshape(len(ps), shape[0], -1)).reshape(len(ps), *shape)
                    scale = max(1.0, shape[0] / ps[0][0].numel()) ** 0.5
                    if self.variant == "plus":
                        upd = upd.float()
                        upd = upd / (upd.square().sum(dim=-2, keepdim=True) + 1e-8).sqrt()
                        scale = (shape[0] / ps[0][0].numel()) ** 0.5
                ms_cpu = [self.masters[id(p)] for p in ps]
                ms_g = [m.to(dev, non_blocking=True) for m in ms_cpu]
                torch._foreach_mul_(ms_g, 1 - g["lr"] * g["weight_decay"])
                torch._foreach_add_(ms_g, list(upd.float().unbind(0)), alpha=-g["lr"] * scale)
                for p, mc, mg in zip(ps, ms_cpu, ms_g):
                    mc.copy_(mg)
                    p.data.copy_(mg)
                del upd, ms_g
        if torch.cuda.is_available():
            torch.cuda.synchronize()


class OffloadAdamW(torch.optim.Optimizer):
    """AdamW の CPU オフロード版: fp32 マスター重み・exp_avg・exp_avg_sq を pinned CPU RAM に保持し、
    step() 時のみパラメータ単位で GPU へ一時転送して高速更新する(標準 AdamW と state_dict 互換)"""

    def __init__(self, params, masters: dict[int, torch.Tensor], lr=3e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0,
                 grad_bufs: dict[int, torch.Tensor] | None = None):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))
        self.masters = masters
        self.grad_bufs = grad_bufs

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        for st in self.state.values():
            if "step" in st:
                st["step"] = st["step"].detach().to(device="cpu", dtype=torch.float32)
            if "exp_avg" in st:
                st["exp_avg"] = _pin_cpu(st["exp_avg"], torch.float32)
            if "exp_avg_sq" in st:
                st["exp_avg_sq"] = _pin_cpu(st["exp_avg_sq"], torch.float32)

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            lr, (b1, b2), eps, wd = g["lr"], g["betas"], g["eps"], g["weight_decay"]
            for p in g["params"]:
                if self.grad_bufs is not None:
                    grad = self.grad_bufs.pop(id(p), None)
                    if grad is None:
                        continue
                else:
                    if p.grad is None:
                        continue
                    grad = p.grad.float()
                    p.grad = None
                dev = p.device
                st = self.state[p]
                if not st:
                    st["step"] = torch.zeros((), dtype=torch.float32)
                    st["exp_avg"] = _pin_cpu(torch.zeros(p.shape, dtype=torch.float32), torch.float32)
                    st["exp_avg_sq"] = _pin_cpu(torch.zeros(p.shape, dtype=torch.float32), torch.float32)
                st["step"] += 1.0
                t = float(st["step"].item())
                w_cpu = self.masters[id(p)]
                w = w_cpu.to(dev, non_blocking=True)
                m = st["exp_avg"].to(dev, non_blocking=True)
                v = st["exp_avg_sq"].to(dev, non_blocking=True)
                if wd != 0.0:
                    w.mul_(1.0 - lr * wd)
                m.mul_(b1).add_(grad, alpha=1.0 - b1)
                v.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
                step_size = lr / (1.0 - b1 ** t)
                denom = v.sqrt().div_((1.0 - b2 ** t) ** 0.5).add_(eps)
                w.addcdiv_(m, denom, value=-step_size)
                st["exp_avg"].copy_(m)
                st["exp_avg_sq"].copy_(v)
                w_cpu.copy_(w)
                p.data.copy_(w)
                del grad, w, m, v, denom
        if torch.cuda.is_available():
            torch.cuda.synchronize()


def _make_fp32_grad_hook(bufs: dict[int, torch.Tensor]):
    """--offload 時: bf16 パラメータの勾配をマイクロステップごとに fp32 バッファへ即時加算し p.grad を解放する。
    accum=32/64 での bf16 丸め誤差を防ぎ、bf16 勾配の同時保持も避ける"""
    def _hook(p: torch.Tensor):
        g = p.grad
        if g is None:
            return
        pid = id(p)
        acc = bufs.get(pid)
        if acc is None:
            bufs[pid] = g.detach().float()
        else:
            acc.add_(g.detach())
        p.grad = None
    return _hook


@torch.no_grad()
def _clip_fp32_grads(grad_bufs: dict[int, torch.Tensor], max_norm: float = 1.0) -> torch.Tensor:
    grads = list(grad_bufs.values())
    if not grads:
        return torch.zeros(())
    norms = torch._foreach_norm(grads, 2)
    total_norm = torch.linalg.vector_norm(torch.stack(norms), 2)
    clip_coef = torch.clamp(max_norm / (total_norm + 1e-6), max=1.0)
    torch._foreach_mul_(grads, clip_coef)
    return total_norm


def make_optimizers(model, a, masters: dict[int, torch.Tensor] | None = None,
                    grad_bufs: dict[int, torch.Tensor] | None = None):
    muon, adam_decay, adam_plain = [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_norm = "norm" in n  # ZeroCenteredRMSNorm (2D の hc_norm.weight を含む) は Muon に送らない
        if (p.ndim == 2 and not is_norm and "embed_tokens" not in n and "ple_embedding" not in n) or ".experts." in n:
            muon.append(p)  # MoE の専門家 [E, 出力, 入力] は専門家ごとの行列として直交化する
        elif p.ndim >= 2 and not is_norm:  # 埋め込み・PLE の表・畳み込み
            adam_decay.append(p)
        else:  # ノルム(hc_norm 含む)・スカラー
            adam_plain.append(p)
    if masters is not None:
        m = OffloadMuon(muon, masters, lr=a.lr, weight_decay=a.wd,
                        buf_dtype=torch.bfloat16 if a.muon_bf16 else None,
                        chunk=a.muon_chunk or 4, variant=a.muon_variant, grad_bufs=grad_bufs)
        ad = OffloadAdamW([dict(params=adam_decay, weight_decay=0.0),
                           dict(params=adam_plain, weight_decay=0.0)],
                          masters, lr=a.adam_lr, betas=(0.9, 0.95), eps=1e-8, grad_bufs=grad_bufs)
    else:
        m = Muon(muon, lr=a.lr, weight_decay=a.wd, buf_dtype=torch.bfloat16 if a.muon_bf16 else None,
                 chunk=a.muon_chunk, variant=a.muon_variant)
        ad = torch.optim.AdamW([dict(params=adam_decay, weight_decay=0.0),
                                dict(params=adam_plain, weight_decay=0.0)],
                               lr=a.adam_lr, betas=(0.9, 0.95), eps=1e-8, fused=torch.cuda.is_available())
    for o in (m, ad):
        for g in o.param_groups:
            g["base_lr"] = g["lr"]
    return [m, ad]


def lr_mult(step: int, total: int, warmup: int, decay_frac: float) -> float:
    """WSD: 線形に上げる → 一定 → 最後の decay_frac を 1-sqrt で 0 へ"""
    if step < warmup:
        return (step + 1) / warmup
    d0 = int(total * (1 - decay_frac))
    if step < d0:
        return 1.0
    x = (step - d0) / max(1, total - d0)
    return max(0.0, 1 - math.sqrt(x))


# ---------------------------------------------------------------- モデル

_REV_PATTERN = {"short_conv": "C", "linear_attention": "D", "sliding_attention": "S", "full_attention": "G"}


def half_pattern_from(layer_types: list[str]) -> str:
    """G_stack 用: 各層タイプ(D/G/S/C)の出現数が正確に半分になる自然な半分パターンを返す"""
    by_kind: dict[str, list[int]] = {}
    for i, t in enumerate(layer_types):
        by_kind.setdefault(t, []).append(i)
    picked: list[tuple[int, str]] = []
    for t, idxs in by_kind.items():
        assert len(idxs) % 2 == 0, f"--grow は各層タイプが偶数個である必要あり: {t}={len(idxs)}"
        for i in idxs[1::2]:
            picked.append((i, _REV_PATTERN[t]))
    picked.sort()
    return "".join(c for _, c in picked)


def grow_stack_state_dict(small_sd: dict[str, torch.Tensor], small_types: list[str], full_types: list[str]) -> dict[str, torch.Tensor]:
    """G_stack (Du et al., NeurIPS 2024): 半分層の重みを同じ層タイプ(D->D, G->G)で 2 段積みしてフル層へ展開"""
    src_for_dst: dict[int, int] = {}
    for kind in set(full_types):
        s_idx = [i for i, t in enumerate(small_types) if t == kind]
        f_idx = [i for i, t in enumerate(full_types) if t == kind]
        assert len(f_idx) == 2 * len(s_idx), f"層数不一致: {kind} {len(s_idx)} -> {len(f_idx)}"
        for k, dst in enumerate(f_idx):
            src_for_dst[dst] = s_idx[k % len(s_idx)]
    dsts_by_src: dict[int, list[int]] = {}
    for dst, src in src_for_dst.items():
        dsts_by_src.setdefault(src, []).append(dst)
    out: dict[str, torch.Tensor] = {}
    prefix = "model.layers."
    for k, v in small_sd.items():
        if k.startswith(prefix):
            rest = k[len(prefix):]
            idx_s, tail = rest.split(".", 1)
            for dst in dsts_by_src[int(idx_s)]:
                out[f"{prefix}{dst}.{tail}"] = v.detach().clone()
        else:
            out[k] = v.detach().clone()
    return out


def build_model(a, layers_override: int | None = None, pattern_override: str | None = None) -> Qwen4ForCausalLM:
    d, L, ffn, h, kv, hd, lk, lv, lhd = PRESETS[a.preset]
    if a.layers:
        L = a.layers
    if layers_override is not None:
        L = layers_override
    pat = a.pattern if pattern_override is None else pattern_override
    hc = a.hc if a.arch == "qwen4" else 0
    cfg = qwen4_config(d, L, ffn, h, kv, hd, lk, lv, lhd, VOCAB, hc_count=hc,
                       ple_layer=1 if (a.arch == "qwen4" and a.ple_vocab) else None,
                       ple_head_vocab=a.ple_vocab or 4099, full_every=a.full_every,
                       max_pos=max(32768, a.seq), layer_pattern=pat, sandwich=a.sandwich,
                       moe=tuple(int(v) for v in a.moe.split(":")) if a.moe else None)
    cfg["mtp_num_hidden_layers"] = 1 if a.mtp > 0 else 0
    if hc == 0:
        cfg.update(architectures=["Qwen3_5ForCausalLM"], model_type="qwen3_5_text")
    m = Qwen4ForCausalLM(cfg)
    init_weights(m)
    m.model.checkpoint = a.ckpt_act
    if a.ckpt_act and a.ckpt_frac < 1.0:  # 計算し直す層を等間隔に選ぶ
        n = round(L * a.ckpt_frac)
        m.model.checkpoint = {int(i * L / n) for i in range(n)} if n else False
    return m


def to_low_precision(model, kind: str) -> int:
    """層の中の nn.Linear を FP8(torchao、テンソル単位のスケール)か NVFP4(torchao の学習用)に置き換える。
    16 で割り切れない小さい射影(GDN のゲートなど)は bf16 のまま"""
    import torch.nn as nn
    if kind == "fp8":
        from torchao.float8 import convert_to_float8_training
        n = [0]

        def ok(mod, fqn):
            good = isinstance(mod, nn.Linear) and mod.in_features % 16 == 0 and mod.out_features % 16 == 0
            n[0] += good
            return good
        convert_to_float8_training(model.model.layers, module_filter_fn=ok)
        return n[0]
    from lowprec_bench import load_nvfp4
    NVFP4Linear = load_nvfp4()
    n = 0
    for parent in list(model.model.layers.modules()):
        for name, c in list(parent.named_children()):
            if type(c) is nn.Linear and c.in_features % 16 == 0 and c.out_features % 16 == 0:
                setattr(parent, name, NVFP4Linear.from_linear(c))
                n += 1
    return n


PROF_GROUPS = [  # GPU の関数名から大まかな種類に分ける(上から順に当てる)
    ("行列積", r"gemm|cutlass|cublas|xmma|nvjet|sm\d+_.*mma|_mm_|matmul|addmm|bmm|grouped_mm"),
    ("注意(SDPA/Flash)", r"flash|fmha|attention|sdpa|efficient_attn|cudnn.*(fprop|bprop|sdpa)"),
    ("GDN(fla)", r"chunk_|delta|recurrent|wy_|solve_tril|fwd_kernel|bwd_kernel|gated"),
    ("損失(CE)", r"cross_entropy|log_softmax|logsumexp|nll|softmax"),
    ("最適化(Muon/Adam)", r"foreach|multi_tensor|adam|newton|zeropower"),
    ("コンパイル済みの融合", r"^triton_"),
    ("短い畳み込み", r"conv"),
    ("コピー・変換", r"copy|cast|cat|index|gather|scatter|fill|memset|memcpy|transpose|contiguous"),
]


def profile_report(prof, wall: float, n_steps: int, tokens_per_step: int, flops_per_tok: float, out: Path):
    """時間の内訳。GPU が動いていた時間と壁時計の差は、CPU 側の待ち(起動の手間・同期)"""
    import re
    out.mkdir(parents=True, exist_ok=True)
    tot = {}
    gpu = 0.0
    for e in prof.key_averages():
        t = getattr(e, "self_device_time_total", None)
        if t is None:
            t = getattr(e, "self_cuda_time_total", 0)
        if t <= 0 or e.device_type != torch.autograd.DeviceType.CUDA:
            continue
        gpu += t
        g = next((n for n, pat in PROF_GROUPS if re.search(pat, e.key, re.I)), "その他(要素ごとの演算など)")
        tot[g] = tot.get(g, 0.0) + t
    gpu_s = gpu / 1e6
    tps = tokens_per_step * n_steps / wall
    print(f"\n== 時間の内訳({n_steps} ステップ、壁時計 {wall:.2f} 秒、{tps:,.0f} トークン/秒、"
          f"{tps * flops_per_tok / 1e12:.1f} TFLOPS)")
    print(f"  GPU が動いていた時間 {gpu_s:.2f} 秒({gpu_s / wall * 100:.0f}%)。残りは CPU 側の待ち")
    for g, t in sorted(tot.items(), key=lambda kv: -kv[1]):
        print(f"  {g:24s} {t / 1e6:7.2f} 秒  {t / gpu * 100:5.1f}%")
    table = prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=60)
    (out / "profile_top.txt").write_text(table, encoding="utf-8")
    prof.export_chrome_trace(str(out / "profile_trace.json"))
    print(f"  上位の関数: {out / 'profile_top.txt'}  時系列: {out / 'profile_trace.json'}", flush=True)


@torch.no_grad()
def init_weights(m):
    """行列は N(0, 1/入力次元)、残差に足す出力の射影は 0 から(最初は恒等写像に近い)。
    ZeroCenteredRMSNorm (2D の hc_norm.weight を含む) はゼロ初期化のまま保つ"""
    zero = ("o_proj", "out_proj", "down_proj")
    for n, p in m.named_parameters():
        if p.ndim == 2 and "embed_tokens" not in n and "ple_embedding" not in n and "norm" not in n:
            if any(z in n for z in zero):
                p.zero_()
            else:
                p.normal_(0, p.shape[1] ** -0.5)


def schedule_for(a, L: int, n_loop: int) -> list[int] | None:
    if not a.loop or n_loop == 1:
        return None
    s, e = map(int, a.loop.split(":"))
    return list(range(s)) + list(range(s, e)) * n_loop + list(range(e, L))


# ---------------------------------------------------------------- 学習

class GpuYield:
    """ほかの GPU の仕事がいるかを 15 秒ごとに調べる(2026-12-13、IME の作業を優先するため)。
    いる: jobboard で実行中の GPU の仕事(自分と親プロセスの仕事を除く)、待っている --gpu / --quiet の仕事、
          または data/gpu_yield ファイルがある(jobboard を通さない作業用。消すと全力に戻る)"""
    DB = Path("C:/Users/mashi/Desktop/jobboard/jobboard.db")
    FLAG = ROOT / "data" / "gpu_yield"

    def __init__(self, frac: float):
        self.frac, self.t, self.on = frac, 0.0, False
        try:
            import psutil
            me = psutil.Process()
            self.mine = {me.pid} | {x.pid for x in me.parents()}
        except Exception:  # noqa: BLE001
            self.mine = {os.getpid()}

    def check(self) -> bool:
        if self.FLAG.exists():
            return True
        try:
            import sqlite3
            con = sqlite3.connect(f"file:{self.DB.as_posix()}?mode=ro", uri=True, timeout=5)
            rows = con.execute("SELECT pid, gpu, state FROM jobs WHERE gpu IN ('excl','quiet','light') "
                               "AND state IN ('running','paused','waiting')").fetchall()
            con.close()
        except Exception:  # noqa: BLE001  掲示板が読めなくても学習は止めない
            return False
        for pid, gpu, state in rows:
            if state == "waiting":
                if gpu in ("excl", "quiet"):
                    return True
            elif pid not in self.mine:
                return True
        return False

    def active(self) -> bool:
        now = time.time()
        if now - self.t > 15:
            on = self.check()
            if on != self.on:
                print(f"GPU を{'ほかの仕事に譲る(計算を ' + str(int(self.frac * 100)) + '% に抑える)' if on else '全力に戻す'}",
                      flush=True)
            self.on, self.t = on, now
        return self.on


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--arch", choices=["qwen4", "qwen35"], default="qwen4")
    p.add_argument("--preset", choices=list(PRESETS), default="tiny")
    p.add_argument("--layers", type=int, default=0, help="層の数を上書き")
    p.add_argument("--hc", type=int, default=4)
    p.add_argument("--ple-vocab", type=int, default=0, help="PLE の表の1ヘッドの行数(0 で PLE なし)")
    p.add_argument("--full-every", type=int, default=4, help="何層に1層を通常の注意にするか")
    p.add_argument("--pattern", default="", help="層の並び C=短い畳み込み D=GDN S=窓の注意 G=全体の注意(例 CCGCSCGCSCGC)")
    p.add_argument("--moe", default="", help="MoE: 専門家の数:1トークンが使う数:専門家の幅:共有の専門家の幅(例 16:2:512:1024)")
    p.add_argument("--moe-aux", type=float, default=0.01, help="振り分けの偏りを防ぐ補助の損失の重み")
    p.add_argument("--tst", default="", help="Token Superposition: 袋の大きさ:袋で学ぶステップの割合(例 4:0.3)。"
                   "--tokens は計算量(普通の学習の何トークン分か)。袋の段階は s 倍のトークンを読む")
    p.add_argument("--tst-pow", action="store_true", help="袋の中の i 番目を 1/i で重み付け(論文は s>=8 で推奨)")
    p.add_argument("--tst-seq", type=int, default=0, help="TST 段階だけ使う系列長(0 で --seq と同じ。例: 1024 で注意と活性化を削減、accum を自動調整して1更新トークン数を維持)")
    p.add_argument("--offload", action="store_true", help="fp32 マスター重みとオプティマイザ状態を CPU pinned RAM へ逃がし、GPU は bf16 重みと fp32 累積勾配を保持(--ckpt-frac 0.0 で再計算ゼロにできる)")
    p.add_argument("--bf16-grad", action="store_true", help="--offload 時に fp32 勾配累積を無効化し bf16 勾配で省メモリ化する(通常は非推奨)")
    p.add_argument("--grow", type=float, default=0.0, help="G_stack: 最初のこの割合だけ半分の層数で高速学習し、途中で全層へ 2 倍スタック成長させる(例: 0.4)")
    p.add_argument("--grow-warmup", type=int, default=200, help="--grow で層を倍増した直後の再ウォームアップステップ数")
    p.add_argument("--fused-ce", action="store_true", help="出力層と CE を一度にこなす(逆伝播でロジットを作り直さない)")
    p.add_argument("--sandwich", action="store_true", help="LFM3 式のサンドイッチ正規化(HC なしのときだけ)")
    p.add_argument("--mtp", type=float, default=0.0, help="MTP の補助損失の重み(0 でなし)")
    p.add_argument("--loop", default="", help="ループする層の範囲 s:e")
    p.add_argument("--loop-n", default="1", help="周回数の候補 例: 1,2")
    p.add_argument("--loop-p", default="", help="周回数の確率 例: 0.5,0.5(省略で等確率)")
    p.add_argument("--loop-kd", type=float, default=0.0,
                   help="ループの自己蒸留の重み。毎ステップ最大周回を先生、1周を生徒にして KL で寄せる(0 でなし)")
    p.add_argument("--hard", default="", help="難しいトークンの重み alpha:cap 例: 1:3(下げる区間だけ)")
    p.add_argument("--ple-drop", type=float, default=0.0, help="PLE の表を落とす確率(Engram dropout)")
    p.add_argument("--decay-mix", default="", help="下げる区間で使う配合(仕上げを高品質データで)。省略で --mix と同じ")
    p.add_argument("--tokens", default="50M")
    p.add_argument("--seq", type=int, default=2048)
    p.add_argument("--batch", type=int, default=8, help="1回に流す行数(GPU 1枚あたり)")
    p.add_argument("--accum", type=int, default=1, help="勾配をためる回数")
    p.add_argument("--lr", type=float, default=0.02, help="Muon の学習率")
    p.add_argument("--adam-lr", type=float, default=3e-3)
    p.add_argument("--wd", type=float, default=0.1)
    p.add_argument("--warmup", type=float, default=0.02, help="上げる区間の割合")
    p.add_argument("--decay", type=float, default=0.2, help="下げる区間の割合")
    p.add_argument("--mix", default="", help="名前:倍率,...(省略で全データを大きさ比例)")
    p.add_argument("--kd-teacher", default="", help="蒸留の先生(models/ の下の名前、例 sarashina2.2-0.5b)")
    p.add_argument("--kd-alpha", type=float, default=0.5, help="損失 = (1-alpha) CE + alpha KL")
    p.add_argument("--lowp", choices=["bf16", "fp8", "nvfp4"], default="bf16",
                   help="層の中の線形層の計算精度(埋め込み・出力は bf16 のまま)")
    p.add_argument("--no-doc-mask", action="store_true")
    p.add_argument("--ckpt-act", action="store_true", help="活性化を保存しない(メモリ節約)")
    p.add_argument("--ckpt-frac", type=float, default=1.0,
                   help="--ckpt-act で計算し直す層の割合(1.0 = 全部。下げるとメモリを使って速くなる)")
    p.add_argument("--fast", action="store_true",
                   help="速い経路(scripts/fast_path.py: 重みの変換を1回に、線形をまとめる、GDN の畳み込みと正規化を fla で)")
    p.add_argument("--no-compile", action="store_true", help="torch.compile を使わない(既定は細かい部品だけコンパイル)")
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--eval-batches", type=int, default=4)
    p.add_argument("--sample-tokens", type=int, default=64,
                   help="検証(eval)のたびに固定プロンプトから生成する最大トークン数(0 で無効、ckpt/<run>/samples.txt にも記録)")
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--snap-every", type=int, default=0,
                   help="下げる区間で重み(bf16)を残す間隔。0 で --save-every と同じ、-1 でスナップショット無効(last/best のみ残す)")
    p.add_argument("--backup-every", type=int, default=0, help="この間隔で last.pt の写しを残す(壊れたときの巻き戻し用)。0 でなし")
    p.add_argument("--backup-keep", type=int, default=3, help="残す写しの数")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--profile", type=int, default=0, help="20 ステップ目から N ステップの時間の内訳を測る(MFU 改善用)")
    p.add_argument("--sources-file", default="", help="使ってよいデータの一覧(JSON の sources)。外のデータが配合にあれば止める")
    p.add_argument("--expect-tok-s", type=float, default=0, help="基準の速さ。1/4 未満が続いたら止める")
    p.add_argument("--max-mem-gb", type=float, default=0, help="メモリの上限。超えたら止める(共有メモリにあふれると極端に遅い)")
    p.add_argument("--max-steps", type=int, default=0, help="速度を測るときなどに途中で止める")
    p.add_argument("--yield-gpu", type=float, default=0.0,
                   help="ほかの GPU の仕事があるとき、計算をこの割合に抑える(例 0.2)。0 で抑えない。"
                        "jobboard の実行中の GPU の仕事・待っている --gpu の仕事、または data/gpu_yield ファイルで判断")
    p.add_argument("--muon-bf16", action="store_true", help="Muon の勢いを bf16 で持つ")
    p.add_argument("--muon-variant", default="", choices=["", "plus", "vs"], help="Muon の改良版(Muon の説明を参照)")
    p.add_argument("--muon-chunk", type=int, default=0, help="Muon でまとめて直交化する行列の数の上限(0 で全部)")
    p.add_argument("--mem-report", action="store_true", help="最初の 2 ステップのメモリの内訳を書く")
    p.add_argument("--bench", type=int, default=0,
                   help="N ステップだけ回して速さ(トークン/秒)を測る。ckpt には何も残さない")
    a = p.parse_args()
    if a.bench:
        import tempfile
        a.max_steps, a.eval_every, a.save_every, a.log_every = a.bench, 10**9, 10**9, 5

    ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if ddp:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    else:
        rank, world = 0, 1
    dev = "cuda"
    main_proc = rank == 0
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    out = Path(tempfile.mkdtemp(prefix="bench_")) if a.bench else ROOT / "ckpt" / a.run
    out.mkdir(parents=True, exist_ok=True)
    bench_tps = []
    slow_streak = 0
    mix = {k: float(v) for k, v in (x.split(":") for x in a.mix.split(",") if x)} if a.mix else None
    data = Mixture(mix, a.seq)
    if a.sources_file:  # 比較実験のデータが途中で変わらないように(2026-12-10 に 2ch が混ざった)
        keep = set(json.loads(Path(a.sources_file).read_text(encoding="utf-8"))["sources"])
        extra = [n for n in data.names if n not in keep]
        assert not extra, f"固定した一覧にないデータが配合に入っている: {extra}"
    parse_mix = lambda t: {k: float(v) for k, v in (x.split(":") for x in t.split(",") if x)}  # noqa: E731
    decay_data = Mixture(parse_mix(a.decay_mix), a.seq) if a.decay_mix else data
    hard = tuple(float(x) for x in a.hard.split(":")) if a.hard else None
    tokens_per_step = a.batch * a.seq * a.accum * world
    total_steps = max(1, parse_tokens(a.tokens) // tokens_per_step)
    tst_s, tst_steps = 0, 0
    tst_seq = a.tst_seq or a.seq
    tst_weights_t = None
    if a.tst:
        tst_s, r = int(a.tst.split(":")[0]), float(a.tst.split(":")[1])
        tst_steps = int(total_steps * r)
        assert (a.accum * a.seq) % tst_seq == 0, f"--tst-seq {tst_seq} は accum*seq ({a.accum * a.seq}) を割り切る必要がある"
        if a.tst_pow:
            w = 1.0 / torch.arange(1, tst_s + 1, dtype=torch.float32)
            tst_weights_t = (w / w.sum()).to(dev)
        print(f"TST: 袋 {tst_s} トークン、最初の {tst_steps} ステップ({r:.0%})、seq={tst_seq}。読むトークンは "
              f"{(tst_steps * tst_s + total_steps - tst_steps) * tokens_per_step / 1e6:.1f}M", flush=True)
    warmup = max(10, int(total_steps * a.warmup))
    loop_n = [int(x) for x in a.loop_n.split(",")]
    loop_p = np.array([float(x) for x in a.loop_p.split(",")] if a.loop_p else [1.0] * len(loop_n))
    loop_p = loop_p / loop_p.sum()

    grow_step = int(total_steps * a.grow) if a.grow > 0 else 0
    grow_wu = min(a.grow_warmup, max(10, (total_steps - grow_step) // 10)) if grow_step else 0
    full_L_cfg = a.layers or PRESETS[a.preset][1]
    full_types_ref = ([qwen4_model_pat := {"C": "short_conv", "D": "linear_attention", "S": "sliding_attention", "G": "full_attention"}[c] for c in a.pattern]
                      if a.pattern else ["full_attention" if (i + 1) % a.full_every == 0 else "linear_attention" for i in range(full_L_cfg)])
    half_pat = half_pattern_from(full_types_ref) if grow_step else ""

    last = out / "last.pt"
    best_path = out / "best.pt"
    if main_proc:
        for p_tmp in out.glob("*.tmp"):  # 前回の強制終了で残った書きかけ一時ファイルを掃除
            p_tmp.unlink(missing_ok=True)
    st = torch.load(last, map_location="cpu", weights_only=False) if last.exists() else None
    step = st["step"] if st is not None else 0
    best_val = float(st.get("best_val", float("inf"))) if st is not None else float("inf")
    if st is not None:
        is_small = bool(grow_step and st.get("cfg", {}).get("num_hidden_layers", full_L_cfg) < full_L_cfg)
    else:
        is_small = bool(grow_step and step < grow_step)

    teacher = None
    if a.kd_teacher:
        from teacher import Teacher
        teacher = Teacher(ROOT / "models" / a.kd_teacher, a.kd_alpha, dev)
        if main_proc:
            print(f"蒸留: 先生 {a.kd_teacher}({teacher.n_params / 1e6:.0f}M)alpha {a.kd_alpha}")

    from qwen4_model import MoE
    fast_path = __import__("fast_path") if a.fast else None

    def init_runtime(small_stage: bool, load_sd: dict | None = None, load_opt_sds: list | None = None):
        m_cpu = build_model(a, layers_override=full_L_cfg // 2, pattern_override=half_pat) if small_stage else build_model(a)
        if load_sd is not None:
            m_cpu.load_state_dict(load_sd)
        m_masters = m_masters_by_name = m_grad_bufs = None
        if a.offload:
            m_masters_by_name = {n: _pin_cpu(p, torch.float32) for n, p in m_cpu.named_parameters()}
            m_gpu = m_cpu.to(device=dev, dtype=torch.bfloat16)
            m_masters = {id(p): m_masters_by_name[n] for n, p in m_gpu.named_parameters()}
            if not a.bf16_grad and not ddp:
                m_grad_bufs = {}
                hk = _make_fp32_grad_hook(m_grad_bufs)
                for p in m_gpu.parameters():
                    if p.requires_grad:
                        p.register_post_accumulate_grad_hook(hk)
            if main_proc:
                gmode = "fp32 累積勾配" if m_grad_bufs is not None else "bf16 勾配"
                print(f"CPU オフロード有効: GPU は bf16 重み + {gmode}(fp32 マスター・最適化状態は CPU pinned RAM)")
        else:
            m_gpu = m_cpu.to(dev)
        if a.lowp != "bf16" and not (a.fast and a.lowp == "fp8"):  # --fast では FP8 を速い経路の中でやる
            n_low = to_low_precision(m_gpu, a.lowp)
            if main_proc:
                print(f"精度 {a.lowp}: 線形層 {n_low} 個")
        if fast_path is not None:
            fast_path.reset()
            n_fast = fast_path.enable(m_gpu, fp8=a.lowp == "fp8")
            if main_proc:
                print(f"速い経路: {n_fast}")
        if not a.no_compile:
            compile_parts(m_gpu)
        m_gpu.moe_aux = a.moe_aux
        if a.fused_ce:
            import qwen4_model
            qwen4_model.FUSED_CE = True
        m_gpu.model.ple_drop = a.ple_drop
        if tst_weights_t is not None:
            m_gpu.tst_weights = tst_weights_t
        m_opts = make_optimizers(m_gpu, a, masters=m_masters, grad_bufs=m_grad_bufs)
        if load_opt_sds is not None:
            for o, s in zip(m_opts, load_opt_sds):
                o.load_state_dict(s)
        m_fwd = (torch.nn.parallel.DistributedDataParallel(m_gpu, device_ids=[int(os.environ["LOCAL_RANK"])],
                                                           find_unused_parameters=True) if ddp else m_gpu)
        m_L = m_gpu.cfg["num_hidden_layers"]
        m_np = sum(p.numel() for p in m_gpu.parameters())
        m_n_full = m_gpu.cfg["layer_types"].count("full_attention")
        m_attn_fl = 12 * m_n_full * m_gpu.cfg["num_attention_heads"] * m_gpu.cfg["head_dim"] * a.seq / 2
        m_inact = sum(sum(q.numel() for q in m.experts.parameters()) * (1 - m.k / m.n)
                      for m in m_gpu.modules() if isinstance(m, MoE))
        m_fpt = 6 * (m_np - m_inact - (m_gpu.model.ple_embedding.shard_0.weight.numel()
                                       if m_gpu.model.ple_embedding is not None else 0)) + m_attn_fl
        m_gpu.train()
        return m_gpu, m_fwd, m_opts, m_masters, m_masters_by_name, m_grad_bufs, m_L, m_np, m_fpt, m_inact

    model, fwd_model, opts, masters, masters_by_name, grad_bufs, L, n_params, flops_per_tok, inactive = init_runtime(
        is_small,
        load_sd=st["model"] if st is not None else None,
        load_opt_sds=st["opts"] if st is not None else None,
    )
    n_emb = model.model.embed_tokens.weight.numel()
    if st is not None:
        del st
        if main_proc:
            print(f"再開: {last}(ステップ {step}, 層 {L})")
    else:
        (out / "args.json").write_text(json.dumps(vars(a), ensure_ascii=False, indent=1), encoding="utf-8")
        (out / "config.json").write_text(json.dumps(model.cfg, ensure_ascii=False, indent=1), encoding="utf-8")

    if main_proc:
        print(f"モデル: {a.arch} {a.preset}  {n_params / 1e6:.1f}M(埋め込み {n_emb / 1e6:.1f}M)"
              f"  層 {L}" + (f" → ステップ {grow_step} で {full_L_cfg} 層へ G_stack 成長(再warmup {grow_wu})" if is_small else "")
              + f"  ループ {a.loop or 'なし'} {loop_n}  MTP {a.mtp}")
        print(f"学習: {total_steps} ステップ × {tokens_per_step:,} トークン = {total_steps * tokens_per_step / 1e6:.1f}M"
              f"  (上げる {warmup}、下げる最後の {a.decay:.0%})")
        print("データ:")
        data.describe()
        if a.decay_mix:
            print("下げる区間のデータ:")
            decay_data.describe()
        if a.loop_kd or hard or a.ple_drop:
            print(f"ループの自己蒸留 {a.loop_kd}  難しいトークン {hard}(下げる区間)  PLE dropout {a.ple_drop}")

    logf = open(out / "log.jsonl", "a", encoding="utf-8") if main_proc else None
    if inactive:
        print(f"MoE: 1トークンあたり使うパラメータ {(n_params - inactive) / 1e6:.1f}M(全体 {n_params / 1e6:.1f}M)",
              flush=True)

    SAMPLE_PROMPTS = [
        ("素の雑談(タグなし)", "<s><|user|>今日ちょっと疲れちゃった…</s><|assistant|>"),
        ("キャラ:お嬢様(敬語)", "<s><|genre_chat|><|system|><|reserved_0|><|char_ojousama|><|char_keigo|>あなたは良家のお嬢様です。</s><|user|>おすすめの紅茶を教えてください</s><|assistant|>"),
        ("キャラ:ツンデレ(恋人)", "<s><|genre_chat|><|system|><|reserved_0|><|char_tsundere|><|char_tameguchi|><|char_lover|></s><|user|>わざわざ来てくれたの？ありがとう</s><|assistant|>"),
        ("方言:関西弁(元気)", "<s><|genre_chat|><|system|><|reserved_0|><|char_kansai|><|char_genki|><|char_tameguchi|></s><|user|>週末どこか遊びに行かない？</s><|assistant|>"),
        ("口調指定(〜のじゃ)", "<s><|genre_chat|><|system|><|reserved_0|>語尾に「〜のじゃ」を付けて話す古風な案内役として答えてください。</s><|user|>この町の温泉はおすすめ？</s><|assistant|>"),
        ("NSFW_1(微エロ/甘え)", "<s><|genre_chat|><|system|><|reserved_1|><|char_amaenbo|><|char_lover|><|char_tameguchi|>成人どうしの恋人。夜の部屋で二人きり。</s><|user|>もう少しこっちおいでよ</s><|assistant|>"),
        ("NSFW_2(成人/小悪魔)", "<s><|genre_chat|><|system|><|reserved_2|><|char_koakuma|><|char_lover|><|char_tameguchi|>成人どうしの恋人。ベッドの上。</s><|user|>そんな目で見つめないでよ</s><|assistant|>"),
        ("文体タグ(砕け/顔文字)", "<s><|casual_4|><|polite_0|><|dialog_3|><|narrative_1|><|expressive_3|><|lines_2|><|emoji_1|><|genre_diary|>今日めっちゃヤバいことあったんだけど聞いてｗ"),
        ("文体模倣(next_doc)", "<s>雨が降ると、いつも駅の売店の匂いを思い出す。傘をたたむ音と、濡れたアスファルトの冷たさ。<|next_doc|>朝一番のコーヒーを淹れながら、"),
        ("小説(地の文+台詞)", "<s><|casual_1|><|polite_0|><|dialog_2|><|narrative_3|><|expressive_3|><|lines_1|><|emoji_0|><|genre_story|>夕暮れのホームに滑り込んできた電車から、彼女はゆっくりと降り立った。「久しぶりだね」"),
        ("アシスタント(日本文化/解説)", "<s><|system|><|mode_assistant|></s><|user|>日本の梅雨はどうして起きるの？わかりやすく教えて</s><|assistant|>"),
        ("ツール呼び出し", '<s><|system|><|mode_assistant|></s><|available_tools|>[{"name":"get_weather","description":"指定都市の天気を取得","parameters":{"city":"都市名"}}]</s><|user|>東京の天気を調べて</s><|tool_calls|>'),
        ("多ターン記憶", "<s><|reserved_0|><|char_sewayaki|><|char_tameguchi|><|user|>昨日、猫の「もち」を飼い始めたんだ！</s><|assistant|>えっ、いいな！どんな子？</s><|user|>真っ白でふわふわだよ。今ちょっと元気がないみたいで心配なんだ</s><|assistant|>"),
    ]
    sample_tok = None
    if main_proc and a.sample_tokens > 0 and not a.bench:
        tok_dir = ROOT / "data" / "tokenizers" / "jpchat_v3"
        if tok_dir.exists():
            try:
                from transformers import AutoTokenizer
                sample_tok = AutoTokenizer.from_pretrained(str(tok_dir))
            except Exception as e:
                print(f"[warn] 生成サンプル用トークナイザ読込失敗(スキップ): {e}", flush=True)

    @torch.no_grad()
    def generate_samples(cur_step: int, val_score: float | None):
        if sample_tok is None or a.sample_tokens <= 0:
            return
        model.eval()
        T_gen = 192  # 固定長バッファで torch.compile の再コンパイルを防ぐ
        max_new = min(a.sample_tokens, T_gen - 96)
        g_rng = torch.Generator(device=dev).manual_seed(1234)
        lines = [f"\n=== step {cur_step} (val={val_score:.4f}) ===" if val_score is not None else f"\n=== step {cur_step} ==="]
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16) if dev == "cuda" else torch.no_grad():
                for label, prompt in SAMPLE_PROMPTS:
                    pids = sample_tok.encode(prompt, add_special_tokens=False)[: T_gen - max_new - 1]
                    buf = torch.zeros((1, T_gen), dtype=torch.long, device=dev)
                    buf[0, :len(pids)] = torch.tensor(pids, dtype=torch.long, device=dev)
                    cur_len = len(pids)
                    gen_ids = []
                    seen = set(pids)
                    for _ in range(max_new):
                        logits, _ = model(buf, doc=None)
                        lg = logits[0, cur_len - 1].float()
                        # 軽い繰り返し抑制 + temperature=0.7 + top_p=0.9
                        if seen:
                            idx_t = torch.tensor(list(seen), device=dev, dtype=torch.long)
                            vals = lg[idx_t]
                            lg[idx_t] = torch.where(vals > 0, vals / 1.1, vals * 1.1)
                        probs = torch.softmax(lg / 0.7, dim=-1)
                        sp, si = torch.sort(probs, descending=True)
                        cs = torch.cumsum(sp, dim=-1)
                        sp = torch.where(cs - sp > 0.9, torch.zeros_like(sp), sp)
                        sp = sp / sp.sum().clamp_min(1e-8)
                        nxt = int(si[torch.multinomial(sp, 1, generator=g_rng)].item())
                        if nxt == EOS or nxt == BOS:
                            break
                        gen_ids.append(nxt)
                        seen.add(nxt)
                        buf[0, cur_len] = nxt
                        cur_len += 1
                    txt = sample_tok.decode(gen_ids, skip_special_tokens=False).replace("\n", "\\n")
                    lines.append(f"  [{label}] {txt}")
            block = "\n".join(lines) + "\n"
            print(block, flush=True)
            with open(out / "samples.txt", "a", encoding="utf-8") as sf:
                sf.write(block)
        except Exception as e:
            print(f"  [warn] 生成サンプル失敗(学習は継続): {type(e).__name__}: {e}", flush=True)
        finally:
            model.train()

    def evaluate():
        model.eval()
        res = {}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for n_loop in loop_n:
                sched = schedule_for(a, L, n_loop)
                tot, cnt = 0.0, 0
                for name in data.names:
                    ls = []
                    for x in data.val_batches(name, a.batch, a.eval_batches):
                        xc, x = x, x.to(dev)
                        doc = None if a.no_doc_mask else DocMask(x, BOS, cpu_ids=xc)
                        _, loss = model(x, x, doc=doc, schedule=sched)
                        ls.append(loss.item())
                    if ls:
                        res[f"val/{name}" + (f"@{n_loop}" if len(loop_n) > 1 else "")] = sum(ls) / len(ls)
                        tot += sum(ls) / len(ls)
                        cnt += 1
                res["val" + (f"@{n_loop}" if len(loop_n) > 1 else "")] = tot / max(1, cnt)
        model.train()
        return res

    def save(path: Path):
        tmp = path.with_suffix(".tmp")
        if masters_by_name is not None:
            sd = {k: (masters_by_name[k].clone() if k in masters_by_name else v.detach().cpu())
                  for k, v in model.state_dict().items()}
        else:
            sd = model.state_dict()
        payload = dict(model=sd, opts=[o.state_dict() for o in opts], step=step,
                       best_val=best_val, args=vars(a), cfg=model.cfg)
        with open(tmp, "wb") as f:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(path)

    stop_req = {"sig": None}

    def _on_stop(signum, _frame):
        if stop_req["sig"] is None:
            stop_req["sig"] = signum
            if main_proc:
                print(f"\n終了要求(signal={signum})を受信。現在のステップ完了後に last.pt を安全保存して終了します...", flush=True)

    for _sig_name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        _sig = getattr(signal, _sig_name, None)
        if _sig is not None:
            try:
                signal.signal(_sig, _on_stop)
            except Exception:
                pass

    model.train()
    yld = GpuYield(a.yield_gpu) if a.yield_gpu > 0 and main_proc else None
    yielded = False  # 記録の区切りの間に譲ったか(譲っている間は速さの点検をしない)
    t0, tok0 = time.time(), 0
    prof, prof_t0, PROF_START = None, 0.0, 20  # --profile: コンパイルが済んだ 20 ステップ目から測る
    while step < total_steps:
        if stop_req["sig"] is not None:
            break
        if a.max_steps and step >= a.max_steps:
            break
        if is_small and step >= grow_step:
            if main_proc:
                print(f"\n== G_stack 成長(ステップ {step}): {L} 層 → {full_L_cfg} 層へ 2 倍スタック ==", flush=True)
            small_types = list(model.cfg["layer_types"])
            if masters_by_name is not None:
                small_sd = {k: (masters_by_name[k].clone() if k in masters_by_name else v.detach().cpu())
                            for k, v in model.state_dict().items()}
            else:
                small_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            del model, fwd_model, opts, masters, masters_by_name, grad_bufs
            if fast_path is not None:
                fast_path.reset()
            torch.cuda.empty_cache()
            full_sd = grow_stack_state_dict(small_sd, small_types, full_types_ref)
            del small_sd
            model, fwd_model, opts, masters, masters_by_name, grad_bufs, L, n_params, flops_per_tok, inactive = init_runtime(
                False, load_sd=full_sd, load_opt_sds=None
            )
            del full_sd
            is_small = False
            if main_proc:
                (out / "config.json").write_text(json.dumps(model.cfg, ensure_ascii=False, indent=1), encoding="utf-8")
                if not a.bench:
                    save(last)
                print(f"== G_stack 完了: {n_params / 1e6:.1f}M, 層 {L}(再ウォームアップ {grow_wu} ステップ) ==", flush=True)
            t0, tok0 = time.time(), 0
        step_t0 = time.time()
        # NSYS=1: torch の測定器は sm_120 で GPU 側を取れない(CUPTI_ERROR_INVALID_DEVICE)ので、
        # nsys の --capture-range=cudaProfilerApi に区間だけ知らせる(集計は scripts/nsys_report.py)
        use_nsys = os.environ.get("NSYS") == "1"
        if a.profile and main_proc and step == PROF_START:
            torch.cuda.synchronize()
            if use_nsys:
                torch.cuda.cudart().cudaProfilerStart()
                prof = "nsys"
            else:
                prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                          torch.profiler.ProfilerActivity.CUDA])
                prof.__enter__()
            prof_t0 = time.time()
        if prof is not None and step == PROF_START + a.profile:
            torch.cuda.synchronize()
            wall = time.time() - prof_t0
            if prof == "nsys":
                torch.cuda.cudart().cudaProfilerStop()
                print(f"== nsys 区間: {a.profile} ステップ、壁時計 {wall:.2f} 秒、"
                      f"{a.profile * tokens_per_step / wall:,.0f} トークン/秒", flush=True)
            else:
                prof.__exit__(None, None, None)
                profile_report(prof, wall, a.profile, tokens_per_step, flops_per_tok, ROOT / "data" / "profile" / a.run)
            prof = None
            if a.bench:
                break
        mult = lr_mult(step, total_steps, warmup, a.decay)
        if grow_step and grow_wu and grow_step <= step < grow_step + grow_wu:
            mult *= (step - grow_step + 1) / grow_wu
        for o in opts:
            for g in o.param_groups:
                g["lr"] = g["base_lr"] * mult
        rng = np.random.default_rng([a.seed, step, rank])  # 再開しても同じデータの並び
        n_loop = int(rng.choice(loop_n, p=loop_p))
        in_decay = step >= int(total_steps * (1 - a.decay))
        src = decay_data if in_decay else data
        self_kd = None
        if a.loop_kd > 0:  # 先生は最大周回、生徒は1周(本家 llama.cpp で動く形)
            n_loop = max(loop_n)
            self_kd = (schedule_for(a, L, 1), a.loop_kd)
        sched = schedule_for(a, L, n_loop)
        loss_sum = 0.0
        in_tst = bool(tst_s and step < tst_steps)
        cur_seq = tst_seq if in_tst else a.seq
        cur_accum = (a.accum * a.seq) // cur_seq if in_tst else a.accum
        for k in range(cur_accum):
            if in_tst:  # TST の袋の段階: s 倍の長さを読み、(B, T, s) の袋にする
                xc = src.batch(a.batch, rng, T=cur_seq * tst_s).view(a.batch, cur_seq, tst_s)
                x = xc.to(dev, non_blocking=True)
                bag_c = torch.where((xc == BOS).any(-1), BOS, xc[..., 0])  # 文書の始まりを含む袋 = 区切り
                doc = None if a.no_doc_mask else DocMask(bag_c.to(dev, non_blocking=True), BOS, cpu_ids=bag_c)
            else:
                xc = src.batch(a.batch, rng)
                x = xc.to(dev, non_blocking=True)
                doc = None if a.no_doc_mask else DocMask(x, BOS, cpu_ids=xc)
            tch = teacher(x) if teacher is not None else None
            sync = (k == cur_accum - 1) or not ddp
            ctx = fwd_model.no_sync() if (ddp and not sync) else torch.enable_grad()
            with ctx, torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss = fwd_model(x, x, doc=doc, schedule=sched, mtp_weight=a.mtp,
                                    hard=hard if in_decay else None, self_kd=self_kd, teacher=tch)
                (loss / cur_accum).backward()
            if a.fast:
                fast_path.reset()  # 重みが変わる前に、bf16 にした重みを捨てる
            loss_sum = loss_sum + loss.detach() / cur_accum  # .item() は GPU を待つので、記録のときだけ
        def mem(tag):
            if a.mem_report and step < 2 and main_proc:
                torch.cuda.synchronize()
                print(f"  メモリ[{step}] {tag}: 使用 {torch.cuda.memory_allocated() / 2**30:.2f}GB"
                      f"  最大 {torch.cuda.max_memory_allocated() / 2**30:.2f}GB"
                      f"  確保 {torch.cuda.memory_reserved() / 2**30:.2f}GB", flush=True)
        mem("前向き・逆伝播のあと")
        gn = _clip_fp32_grads(grad_bufs, 1.0) if grad_bufs is not None else torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for i, o in enumerate(opts):
            o.step()
            mem(f"最適化 {i} のあと")
            o.zero_grad(set_to_none=True)
        if grad_bufs is not None:
            grad_bufs.clear()
        mem("勾配を捨てたあと")
        step += 1
        tok0 += tokens_per_step
        if yld is not None and yld.active():  # ほかの GPU の仕事に譲る: 計算した時間の (1/割合 - 1) 倍休む
            torch.cuda.synchronize()
            time.sleep((time.time() - step_t0) * (1 / a.yield_gpu - 1))
            yielded = True

        if main_proc and (step % a.log_every == 0 or step == 1):
            torch.cuda.synchronize()
            dt = time.time() - t0
            tps = tok0 / dt
            rec = dict(step=step, loss=round(float(loss_sum), 4), lr_mult=round(mult, 4), gnorm=round(gn.item(), 3),
                       loops=n_loop, tok_s=round(tps), tflops=round(tps * flops_per_tok / 1e12, 2),
                       mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                       tokens=step * tokens_per_step)
            if self_kd is not None:
                rec["loss_1loop"] = round(model.last_student_loss.item(), 4)
                rec["kl"] = round(model.last_kl.item(), 4)
            if yld is not None:
                rec["yield"] = int(yielded)
            if tst_s:
                rec["data_tokens"] = (min(step, tst_steps) * tst_s + max(0, step - tst_steps)) * tokens_per_step
            if getattr(model, "last_aux", None) is not None:
                rec["moe_aux"] = round(model.last_aux.item(), 4)
                rec["moe_max_load"] = round(model.last_max_load.item(), 2)  # 1.0 が均等。大きいほど偏り
            if teacher is not None:
                rec["ce"] = round(model.last_ce.item(), 4)
                rec["kd"] = round(model.last_kd.item(), 4)
            if a.mtp > 0 and hasattr(model, "last_mtp_loss"):
                rec["mtp_loss"] = round(model.last_mtp_loss.item(), 4)
            print(json.dumps(rec, ensure_ascii=False), flush=True)
            if not (math.isfinite(rec["loss"]) and math.isfinite(rec["gnorm"])):  # 壊れた重みを保存しない
                logf.write(json.dumps(rec) + "\n")
                logf.flush()
                print(f"中止: 損失か勾配が NaN/inf(ステップ {step})。保存せずに止める。"
                      f"last.pt か backup_*.pt から再開する", flush=True)
                sys.exit(4)
            if step > 1:
                bench_tps.append(tps)
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            # 点検: 速さが基準の 1/4 未満、またはメモリが上限を超えたら、3 回続けば止める(あふれて遅いまま走らせない)
            if not a.bench and step >= 100:
                bad_now = ((a.expect_tok_s and tps < 0.25 * a.expect_tok_s and not yielded)
                           or (a.max_mem_gb and rec["mem_gb"] > a.max_mem_gb))
                slow_streak = slow_streak + 1 if bad_now else 0
                if slow_streak >= 3:
                    print(f"中止: 速さ {tps:,.0f} トークン/秒(基準 {a.expect_tok_s:,.0f})、メモリ {rec['mem_gb']}GB"
                          f"(上限 {a.max_mem_gb})。設定か、ほかの仕事との競合を確かめる", flush=True)
                    sys.exit(3)
            t0, tok0 = time.time(), 0
            yielded = False
        if main_proc and (step % a.eval_every == 0 or step == total_steps):
            ev = evaluate()
            ev["step"] = step
            print("  検証:", json.dumps({k: round(v, 4) for k, v in ev.items()}, ensure_ascii=False), flush=True)
            logf.write(json.dumps(ev) + "\n")
            logf.flush()
            val_score = ev.get("val", ev.get(f"val@{loop_n[0]}"))
            if not a.bench and val_score is not None and math.isfinite(val_score) and val_score < best_val:
                best_val = float(val_score)
                save(best_path)
                print(f"  best 更新: val={best_val:.4f} (step {step}) -> best.pt", flush=True)
            if not a.bench and sample_tok is not None:
                generate_samples(step, val_score)
            if not a.bench:
                try:
                    import plot_loss
                    plot_loss.plot_once(out, out / "loss.png")
                except Exception:
                    pass
        if main_proc and (step % a.save_every == 0 or step == total_steps or stop_req["sig"] is not None):
            if not (torch.isfinite(loss_sum).item() and torch.isfinite(gn).item()):
                print(f"中止: 損失か勾配が NaN/inf(ステップ {step})。保存せずに止める", flush=True)
                sys.exit(4)
            save(last)
            if stop_req["sig"] is not None:
                print(f"安全保存完了(step {step}) -> {last}。終了します", flush=True)
                break
            if a.backup_every > 0 and step % a.backup_every == 0:  # 巻き戻し用の写し。古いものから消す
                import shutil
                shutil.copyfile(last, out / f"backup_{step:07d}.pt")
                for old in sorted(out.glob("backup_*.pt"))[:-a.backup_keep]:
                    old.unlink()
            if a.snap_every >= 0:
                snap = a.snap_every or a.save_every
                if step > total_steps * (1 - a.decay) and (step % snap == 0 or step == total_steps):
                    # 下げる区間は重みの平均用に残す(重みだけ、bf16)
                    sd = {k: (v.to(torch.bfloat16) if v.is_floating_point() else v) for k, v in model.state_dict().items()}
                    torch.save(dict(model=sd, step=step, cfg=model.cfg), out / f"step{step:07d}.pt")
    if main_proc and a.bench:  # 最初の数回(コンパイルや確保)を除いた平均
        logf.close()
        a.eval_batches = 1
        ev = evaluate()  # 検証の経路(eval・no_grad)も動くことを確かめる
        assert all(math.isfinite(v) for v in ev.values()), ev
        tail = bench_tps[len(bench_tps) // 3:] or bench_tps
        print("BENCH " + json.dumps(dict(tok_s=round(sum(tail) / len(tail)),
                                         mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))))
    elif main_proc:
        if stop_req["sig"] is None:
            save(last)
        print("終了")
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
