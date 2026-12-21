"""学習を速くする経路(2026-12-11、MFU 改善)。enable(model) で部品の forward を差し替える。
計算の中身は元と同じ(数値の丸めの差だけ)。重みの名前・形は変えないので、書き出しと llama.cpp には影響しない。

  1. 重みの bf16 化を、1 回の順伝播 + 逆伝播で 1 回だけにする
     (元は autocast が使うたびに変換し、checkpoint の計算し直しでもう一度変換していた)
  2. 同じ入力にかかる線形をつないで 1 回の行列積にする
     GDN の qkv / z / b / a(b と a は出力が 10 列しかなく、遅い部品に回っていた)、注意の q / k / v、MLP の gate / up
     (重みは別々のまま持つので、Muon のかけ方は変わらない)
  3. GDN の畳み込みを fla のカーネル(文書の区切りは cu_seqlens、silu も中で)に、出口の正規化 + ゲートも fla に
     (元は 4 項の足し算と前後の転置・コピー)
  4. 文書を詰めたときの注意(全体・窓)を、(T×T) のマスクではなく文書の区切りで fla の FlashAttention 型の注意に
     (マスクがあると速い注意が使えず、遅い部品に回っていた)

train.py は 1 回の逆伝播ごとに reset() を呼ぶ(重みが変わるので、変換した重みを捨てる)。
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from fla.modules.causal_conv1d import causal_conv1d
from fla.ops.attn import parallel_attn
from fla.modules.norm.fused_norm_gate import rms_norm_gated
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5Attention,
    Qwen3_5GatedDeltaNet,
    Qwen3_5MLP,
    apply_rotary_pos_emb,
)

import os
import weakref

import fla.ops.gated_delta_rule.chunk  # noqa: F401(下の差し替えの前に読み込んでおく)
from fla.ops.utils import index as _fla_index

import qwen4_model as qm

# 6. 文書の区切りの表(chunk_indices)を CPU で 1 回だけ作る(2026-12-15)。
# fla は層ごと・順伝播と逆伝播ごとに GPU 上の区切りから表を作り直し、そのたびに CPU が GPU を待っていた
# (0.78B で 1 回の小分けあたり数十回)。DocMask が持つ CPU 版の区切りから作り、区切りと大きさごとに使い回す。
# 表の中身は元と同じ。
_ORIG_PCI = _fla_index.prepare_chunk_indices
_HOST_CU: list = []  # [(GPU の区切りへの弱参照の組, CPU の区切り, 作った表)]


def _register_doc(doc) -> None:
    if getattr(doc, "cu_cpu", None) is None:
        return
    doc.cu_long = doc.cu_seqlens.long()
    live = [e for e in _HOST_CU if any(r() is not None for r in e[0])]
    _HOST_CU[:] = live[-7:] + [((weakref.ref(doc.cu_seqlens), weakref.ref(doc.cu_long)), doc.cu_cpu.long(), {})]


def _prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=None):
    for refs, cpu, made in reversed(_HOST_CU):
        if any(r() is cu_seqlens for r in refs):
            key = (chunk_size, cu_seqlens.dtype)
            t = made.get(key)
            if t is None:
                t = _ORIG_PCI(cpu, chunk_size, cpu).pin_memory().to(cu_seqlens.device, cu_seqlens.dtype,
                                                                     non_blocking=True)
                made[key] = t
            return t
    return _ORIG_PCI(cu_seqlens, chunk_size, cu_seqlens_cpu)


def _patch_chunk_indices() -> int:
    import sys
    n = 0
    for name, mod in list(sys.modules.items()):
        if name.startswith("fla") and getattr(mod, "prepare_chunk_indices", None) is _ORIG_PCI:
            mod.prepare_chunk_indices = _prepare_chunk_indices
            n += 1
    qm.ON_DOCMASK = _register_doc
    return n

_CACHE: dict = {}
# 4. を使うか。PyTorch の varlen_attn は、Windows 版が FlashAttention 抜きで作られていて動かない
# (USE_FLASH_ATTENTION was not enabled for build、2026-12-11)ので、fla の parallel_attn(Triton)を使う
FLA_ATTN = True
# 5. 大きい線形を FP8 で(torchao の FP8 学習と同じ計算: テンソル単位のスケール、逆伝播の勾配は e5m2)。
# 計算の中身が少し変わるので、train.py の --lowp fp8 と一緒のときだけ(enable(model, fp8=True))
FP8 = False
_F8 = None


def _f8():
    global _F8
    if _F8 is None:
        from torchao.float8 import Float8LinearConfig
        from torchao.float8.float8_linear import matmul_with_hp_or_float8_args
        from torchao.float8.float8_training_tensor import LinearMMConfig, ScaledMMConfig
        cfg = Float8LinearConfig()
        mm = LinearMMConfig(*(ScaledMMConfig(cfg.emulate, g.use_fast_accum, False, cfg.pad_inner_dim)
                              for g in (cfg.gemm_config_output, cfg.gemm_config_grad_input,
                                        cfg.gemm_config_grad_weight)))
        _F8 = (matmul_with_hp_or_float8_args, mm, cfg)
    return _F8


_FP8_MAX = 448.0


@torch.compile(dynamic=True)
def _to_fp8_row(x: torch.Tensor):
    amax = x.abs().amax().float().clamp(min=1e-12)
    inv = _FP8_MAX / amax
    q = (x.float() * inv).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)
    return q.contiguous(), (amax / _FP8_MAX).reshape(1)


@torch.compile(dynamic=True)
def _to_fp8_col(x: torch.Tensor):
    """x: (K, N) -> column-major (K, N) i.e. x.t().contiguous().t()"""
    amax = x.abs().amax().float().clamp(min=1e-12)
    inv = _FP8_MAX / amax
    q = (x.float() * inv).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)
    return q.t().contiguous().t(), (amax / _FP8_MAX).reshape(1)


class _CompiledFP8Linear(torch.autograd.Function):
    """sm_120 向け高速 FP8 線形層(torch._scaled_mm + compiled 動的量子化、大型行列限定)"""

    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor):
        shp = x.shape
        x2 = x.reshape(-1, shp[-1])
        x_q, sx = _to_fp8_row(x2)
        w_q, sw = _to_fp8_row(w)  # (N, K) row-major -> .t() is (K, N) col-major
        out = torch._scaled_mm(x_q, w_q.t(), scale_a=sx, scale_b=sw, out_dtype=torch.bfloat16, use_fast_accum=True)
        ctx.save_for_backward(x2, w)
        ctx.orig_dtype = x.dtype
        ctx.w_dtype = w.dtype
        return out.reshape(*shp[:-1], w.shape[0]).to(x.dtype)

    @staticmethod
    def backward(ctx, go: torch.Tensor):
        x2, w = ctx.saved_tensors
        go2 = go.reshape(-1, w.shape[0])
        dx = dw = None
        if ctx.needs_input_grad[0]:
            go_q, sgo = _to_fp8_row(go2)          # (M, N) row-major
            w_col, sw = _to_fp8_col(w)            # (N, K) col-major
            dx = torch._scaled_mm(go_q, w_col, scale_a=sgo, scale_b=sw, out_dtype=torch.bfloat16, use_fast_accum=True)
            dx = dx.reshape(*go.shape[:-1], x2.shape[1]).to(ctx.orig_dtype)
        if ctx.needs_input_grad[1]:
            got_q, sgot = _to_fp8_row(go2.t())    # (N, M) row-major
            x_col, sx = _to_fp8_col(x2)           # (M, K) col-major
            dw = torch._scaled_mm(got_q, x_col, scale_a=sgot, scale_b=sx, out_dtype=torch.bfloat16, use_fast_accum=True)
            dw = dw.to(ctx.w_dtype)
        return dx, dw


_FP8_MIN_DIM = int(os.environ.get("FP8_MIN_DIM", "1024"))


def _lin(x, w):
    """F.linear。FP8 のときは、大型行列(>=_FP8_MIN_DIM かつ 16 倍数)のみ compiled _scaled_mm を使う"""
    if FP8 and x.is_cuda and w.shape[0] >= _FP8_MIN_DIM and w.shape[1] >= _FP8_MIN_DIM and w.shape[0] % 16 == 0 and w.shape[1] % 16 == 0:
        if (x.numel() // x.shape[-1]) % 16 == 0:
            return _CompiledFP8Linear.apply(x, w)
    return F.linear(x, w)


def reset():
    _CACHE.clear()


def _w(mod, tag: str, *params) -> torch.Tensor:
    """params をつないで bf16 にした重み。勾配を計算しているときは 1 ステップの間使い回す"""
    if len(params) == 1 and params[0].dtype == torch.bfloat16:
        return params[0]
    if torch.is_grad_enabled():
        key = (id(mod), tag)
        w = _CACHE.get(key)
        if w is None:
            w = _CACHE[key] = _cat(params)
        return w
    return _cat(params)


def _cat(params) -> torch.Tensor:
    w = params[0] if len(params) == 1 else torch.cat(params, 0)
    return w if w.dtype == torch.bfloat16 else w.to(torch.bfloat16)


@torch.compile
def _hc_norm(res: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = res.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (xf * (1.0 + w.float())).to(res.dtype).reshape(res.shape[0], res.shape[1], -1)


@torch.compile
def _hc_mix(xn: torch.Tensor, gate: torch.Tensor, hc: int, d: int) -> torch.Tensor:
    return (xn * torch.sigmoid(gate)).reshape(xn.shape[0], xn.shape[1], hc, d).mean(dim=2)


@torch.compile
def _hc_silu_scale(lo: torch.Tensor, inv_hc: float) -> torch.Tensor:
    return F.silu(lo * inv_hc)


def hc_forward(self, res: torch.Tensor):
    """HyperConnection の高速版: down と block_inject を 1 GEMM に結合し norm/gate を共通 compile 関数で実行"""
    hc, d = self.hc, self.d
    inv_hc = 1.0 / hc
    xn = _hc_norm(res, self.hc_norm.weight, self.hc_norm.eps)
    if self.block_inject_weight is not None:
        r = self.input_mix_weight_down.out_features
        di = F.linear(xn, _w(self, "di", self.input_mix_weight_down.weight, self.block_inject_weight.weight))
        lo, inj = di.split([r, hc], dim=-1)
        lo = _hc_silu_scale(lo, inv_hc)
        inject = inj * inv_hc
    else:
        lo = _hc_silu_scale(F.linear(xn, _w(self, "down", self.input_mix_weight_down.weight)), inv_hc)
        inject = None
    gate = F.linear(lo, _w(self, "up", self.input_mix_weight_up.weight))
    mixed = _hc_mix(xn, gate, hc, d)
    return mixed, inject


@torch.compile
def _silu_mul(gu: torch.Tensor) -> torch.Tensor:
    g, u = gu.chunk(2, dim=-1)
    return F.silu(g) * u


def mlp_forward(self, x):
    gu = _lin(x, _w(self, "gu", self.gate_proj.weight, self.up_proj.weight))
    return _lin(_silu_mul(gu), _w(self, "down", self.down_proj.weight))


@torch.compile
def _gdn_gates(b, a, A_log, dt_bias):
    beta = b.sigmoid()
    g = -A_log.float().exp() * F.softplus(a.float() + dt_bias)
    return beta, g


def gdn_forward(self, hidden_states, cache_params=None, attention_mask=None, cu_seq_lens_q=None, **kwargs):
    assert cache_params is None, "速い経路は学習用(推論のキャッシュは元の経路で)"
    x = hidden_states
    B, T, _ = x.shape
    nk, nv, dk, dv = self.num_k_heads, self.num_v_heads, self.head_k_dim, self.head_v_dim
    if FP8:  # b と a は出力が 10 列で FP8 にできないので、別にまとめる
        qkv, z = _lin(x, _w(self, "qkvz", self.in_proj_qkv.weight, self.in_proj_z.weight)).split(
            [self.conv_dim, self.value_dim], dim=-1)
        b, a = F.linear(x, _w(self, "ba", self.in_proj_b.weight, self.in_proj_a.weight)).split([nv, nv], dim=-1)
    else:
        y = F.linear(x, _w(self, "in", self.in_proj_qkv.weight, self.in_proj_z.weight,
                           self.in_proj_b.weight, self.in_proj_a.weight))
        qkv, z, b, a = y.split([self.conv_dim, self.value_dim, nv, nv], dim=-1)
    cu = cu_seq_lens_q
    shp = (1, B * T) if cu is not None else (B, T)
    qkv, _ = causal_conv1d(qkv.reshape(*shp, self.conv_dim).contiguous(),
                           weight=_w(self, "conv", self.conv1d.weight)[:, 0],
                           bias=None, activation="silu", cu_seqlens=cu)
    q, k, v = qkv.split([self.key_dim, self.key_dim, self.value_dim], dim=-1)
    q = q.reshape(*shp, nk, dk)
    k = k.reshape(*shp, nk, dk)
    v = v.reshape(*shp, nv, dv)
    beta, g = _gdn_gates(b, a, self.A_log, self.dt_bias)
    beta, g = beta.reshape(*shp, nv), g.reshape(*shp, nv)
    if nv // nk > 1:
        q = q.repeat_interleave(nv // nk, dim=2)
        k = k.repeat_interleave(nv // nk, dim=2)
    o, _ = self.chunk_gated_delta_rule(q, k, v, g=g, beta=beta, initial_state=None, output_final_state=False,
                                       use_qk_l2norm_in_kernel=True, cu_seqlens=cu)
    o, zz = o.reshape(-1, dv), z.reshape(-1, dv)
    if isinstance(self, qm.GatedDeltaNetSigmoid):  # Qwen4: 出口のゲートが sigmoid
        eps = getattr(self.norm, "variance_epsilon", None) or getattr(self.norm, "eps")
        o = rms_norm_gated(o, zz.contiguous(), self.norm.weight, None, activation="sigmoid", eps=eps)
    else:
        o = self.norm(o, zz)
    return _lin(o.reshape(B, T, -1), _w(self, "out", self.out_proj.weight))


def attn_forward(self, hidden_states, position_embeddings, attention_mask=None, **kwargs):
    x = hidden_states
    B, T, _ = x.shape
    hd = self.head_dim
    nq, nkv = self.q_proj.out_features, self.k_proj.out_features
    y = _lin(x, _w(self, "qkv", self.q_proj.weight, self.k_proj.weight, self.v_proj.weight))
    qg, k, v = y.split([nq, nkv, nkv], dim=-1)
    q, gate = torch.chunk(qg.reshape(B, T, -1, hd * 2), 2, dim=-1)
    gate = gate.reshape(B, T, -1)
    q = self.q_norm(q).transpose(1, 2)
    k = self.k_norm(k.reshape(B, T, -1, hd)).transpose(1, 2)
    v = v.reshape(B, T, -1, hd).transpose(1, 2)
    cos, sin = position_embeddings
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    doc = getattr(self, "_fast_ctx", {}).get("doc")
    w = getattr(self, "_fast_window", None)
    if FLA_ATTN and (doc is not None or w):
        # fla の FlashAttention 型の注意(Triton、Windows でも動く)。GQA・窓・文書の区切りをそのまま渡せる
        dt = torch.bfloat16
        q2, k2, v2 = (t.transpose(1, 2).to(dt) for t in (q, k, v))  # (B, T, 頭, 次元)
        cu = None
        if doc is not None:
            q2, k2, v2 = (t.reshape(1, B * T, *t.shape[2:]) for t in (q2, k2, v2))
            cu = getattr(doc, "cu_long", None)
            if cu is None:
                cu = doc.cu_seqlens.long()
        o = parallel_attn(q2, k2, v2, scale=self.scaling, window_size=w, cu_seqlens=cu)
        o = o.reshape(B, T, -1) * torch.sigmoid(gate)
        return _lin(o, _w(self, "o", self.o_proj.weight)), None
    if attention_mask is None:
        o = F.scaled_dot_product_attention(q, k, v, is_causal=T > 1, scale=self.scaling, enable_gqa=True)
    else:  # マスクがあると速い注意は GQA を受け付けないので、k と v を頭の数に広げる(HF と同じ)
        rep = self.num_key_value_groups
        if rep > 1:
            k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask, scale=self.scaling)
    o = o.transpose(1, 2).reshape(B, T, -1) * torch.sigmoid(gate)
    return _lin(o, _w(self, "o", self.o_proj.weight)), None


def shortconv_forward(self, x):
    """LFM の短い畳み込み(C の層)。文書の区切りは cu_seqlens で fla の畳み込みに"""
    B, T, D = x.shape
    b, c, h = _lin(x, _w(self, "in", self.in_proj.weight)).chunk(3, dim=-1)
    doc = self.ctx.get("doc")
    cu = doc.cu_seqlens if doc is not None else None
    shp = (1, B * T) if cu is not None else (B, T)
    z, _ = causal_conv1d((b * h).reshape(*shp, D).contiguous(), weight=_w(self, "conv", self.conv.weight)[:, 0],
                         bias=None, activation=None, cu_seqlens=cu)
    return _lin(c * z.reshape(B, T, D), _w(self, "out", self.out_proj.weight))


def enable(model, fp8: bool = False) -> dict:
    """部品の forward を差し替える。戻り値は種類ごとの個数"""
    global FP8
    FP8 = fp8
    if os.environ.get("FLA_HOST_CU", "1") == "1":  # 0 で元の作り方に戻す(比べる用)
        _patch_chunk_indices()
    n = {"mlp": 0, "gdn": 0, "attn": 0, "conv": 0, "hc": 0}
    for layer in model.modules():  # 注意の部品に、文書の区切り(層の ctx)と窓の幅を持たせる
        if isinstance(layer, qm.Layer) and hasattr(layer, "self_attn"):
            layer.self_attn._fast_ctx = layer.ctx
            layer.self_attn._fast_window = layer.window if layer.kind == "sliding_attention" else None
            layer.self_attn._fast_attn = FLA_ATTN
    for m in model.modules():
        if isinstance(m, Qwen3_5MLP):
            m.forward = mlp_forward.__get__(m)
            m._fast = True
            n["mlp"] += 1
        elif isinstance(m, Qwen3_5GatedDeltaNet):
            m.forward = gdn_forward.__get__(m)
            n["gdn"] += 1
        elif isinstance(m, qm.ShortConv):
            m.forward = shortconv_forward.__get__(m)
            n["conv"] += 1
        elif isinstance(m, Qwen3_5Attention):
            m.forward = attn_forward.__get__(m)
            n["attn"] += 1
        elif isinstance(m, qm.HyperConnection):
            m.forward = hc_forward.__get__(m)
            m._fast = True
            m.hc_norm._fast = True
            n["hc"] += 1
    return n
