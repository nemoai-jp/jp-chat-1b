"""Qwen4(llama.cpp の qwen4exp, dense)と同じ計算をする学習用モデル。

transformers には Qwen4 の実装が無いので、llama.cpp の src/models/qwen4exp.cpp を読んで書いた。
Qwen3.5 と同じ部品(gated attention / Gated DeltaNet / SwiGLU)は transformers のものを使い、
Qwen4 で増えた部分だけを自前で書く。

  - ハイパーコネクション(HC): 残差を hc 本の流れで持ち、層ごとの RMSNorm の代わりに混ぜる
  - Gated DeltaNet の出力ゲートが silu ではなく sigmoid
  - QSA のインデクサー(通常の注意の層)。文脈が予算以下なら QSA は普通の因果注意と同じなので、
    いまは重みを持つだけ(長い文脈の段階で、注意の分布への KL で学習させる)
  - PLE(n-gram ハッシュ埋め込み): 1つの線形注意の層で、直前の n-gram から引いた埋め込みを足す
  - 最後の RMSNorm は無く、HC の最終ミキサーが兼ねる

重みの名前は llama.cpp の変換スクリプト(conversion/qwen4exp.py)が読む HF の名前に合わせる。
RMSNorm の重みは Gemma 式(実効値 = 1 + w)。変換時に +1 される。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5Attention,
    Qwen3_5GatedDeltaNet,
    Qwen3_5MLP,
    Qwen3_5TextRotaryEmbedding,
)


# ---------------------------------------------------------------- 設定

def qwen4_config(hidden_size: int, num_hidden_layers: int, intermediate_size: int,
                 num_attention_heads: int, num_key_value_heads: int, head_dim: int,
                 linear_num_key_heads: int, linear_num_value_heads: int, linear_head_dim: int,
                 vocab_size: int, *, hc_count: int = 4, hc_lowrank: int = 64,
                 indexer_n_heads: int = 4, indexer_head_dim: int = 64,
                 indexer_budget: int = 2048, indexer_compress_ratio: int = 4,
                 ple_layer: int | None = 1, ngram_size: int = 3, heads_per_ngram: int = 4,
                 ple_head_vocab: int = 4099, ple_conv_kernel_size: int = 4,
                 full_every: int = 4, rope_theta: float = 1_000_000.0,
                 partial_rotary_factor: float = 0.25, max_pos: int = 32768,
                 eos_token_id: int = 2, layer_pattern: str = "", sliding_window: int = 256,
                 short_conv_k: int = 7, sandwich: bool = False, moe: tuple | None = None) -> dict:
    """HF 形式の config.json に書く dict。ple_layer は 0 始まり(None で PLE なし)。
    layer_pattern: 層の並びを文字で(C=短い畳み込み、D=GDN、S=窓の注意、G=全体の注意)。
    空なら full_every ごとに G、ほかは D(Qwen3.5 / Qwen4 と同じ)"""
    if layer_pattern:
        assert len(layer_pattern) == num_hidden_layers, "layer_pattern の長さ = 層の数"
        layer_types = [PATTERN[c] for c in layer_pattern]
    else:
        layer_types = ["full_attention" if (i + 1) % full_every == 0 else "linear_attention"
                       for i in range(num_hidden_layers)]
    n_ple_heads = (ngram_size - 1) * heads_per_ngram
    rot_pairs = int(head_dim * partial_rotary_factor) // 2
    sec = [rot_pairs - 2 * (rot_pairs // 3), rot_pairs // 3, rot_pairs // 3]
    cfg = dict(
        architectures=["Qwen4ForCausalLM"], model_type="qwen4",
        vocab_size=vocab_size, hidden_size=hidden_size, num_hidden_layers=num_hidden_layers,
        intermediate_size=intermediate_size, num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads, head_dim=head_dim,
        linear_num_key_heads=linear_num_key_heads, linear_num_value_heads=linear_num_value_heads,
        linear_key_head_dim=linear_head_dim, linear_value_head_dim=linear_head_dim,
        linear_conv_kernel_dim=4, layer_types=layer_types, full_attention_interval=full_every,
        rms_norm_eps=1e-6, hidden_act="silu", attention_bias=False, tie_word_embeddings=True,
        max_position_embeddings=max_pos, partial_rotary_factor=partial_rotary_factor,
        rope_parameters={"rope_type": "default", "rope_theta": rope_theta,
                         "partial_rotary_factor": partial_rotary_factor,
                         "mrope_section": sec, "mrope_interleaved": True},
        hc_count=hc_count, hc_lowrank=hc_lowrank,
        indexer_n_heads=indexer_n_heads, indexer_head_dim=indexer_head_dim,
        indexer_budget=indexer_budget, indexer_compress_ratio=indexer_compress_ratio,
        bos_token_id=1, eos_token_id=eos_token_id, pad_token_id=0,
        mtp_num_hidden_layers=0,
        sliding_window=sliding_window, short_conv_k=short_conv_k, sandwich=sandwich,
    )
    if moe:  # (専門家の数, 1トークンが使う数, 専門家の中間の幅, 共有の専門家の中間の幅)
        n_exp, top_k, ff_exp, ff_sh = moe
        cfg.update(architectures=["Qwen4MoeForCausalLM"], num_experts=n_exp, num_experts_per_tok=top_k,
                   moe_intermediate_size=ff_exp, shared_expert_intermediate_size=ff_sh, norm_topk_prob=True)
    if ple_layer is not None:
        assert layer_types[ple_layer] == "linear_attention", "PLE は線形注意の層にしか置けない"
        assert hidden_size % n_ple_heads == 0
        cfg.update(ple_layer_ids=[ple_layer + 1], ngram_size=ngram_size,
                   heads_per_ngram=heads_per_ngram, ple_conv_kernel_size=ple_conv_kernel_size,
                   ple_head_vocab=ple_head_vocab, split_ngram_parts=1)
    return cfg


def _hf_text_config(cfg: dict) -> Qwen3_5TextConfig:
    keys = ["vocab_size", "hidden_size", "num_hidden_layers", "intermediate_size",
            "num_attention_heads", "num_key_value_heads", "head_dim", "linear_num_key_heads",
            "linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim",
            "linear_conv_kernel_dim", "layer_types", "rms_norm_eps", "hidden_act",
            "attention_bias", "max_position_embeddings", "partial_rotary_factor", "rope_parameters"]
    kw = {k: cfg[k] for k in keys}
    # transformers の config は Qwen3.5 の2種類しか知らない(部品の大きさを決めるのに使うだけ)
    kw["layer_types"] = ["linear_attention" if t in ("linear_attention", "short_conv") else "full_attention"
                         for t in cfg["layer_types"]]
    c = Qwen3_5TextConfig(**kw)
    c._attn_implementation = "sdpa"
    return c


# ---------------------------------------------------------------- 部品

class ZeroCenteredRMSNorm(nn.Module):
    """実効の重み = 1 + w(Qwen3.5 / Gemma 式)。shape は (..., dim)。"""

    def __init__(self, shape, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(shape))
        self.eps = eps

    def forward(self, x):  # x: (..., dim)、weight は末尾から broadcast
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (xf * (1.0 + self.weight.float())).type_as(x)


class HyperConnection(nn.Module):
    """build_hc_mix。res: (B, T, hc, D) → (混ぜた入力 (B,T,D), 注入ゲート (B,T,hc) か None)"""

    def __init__(self, hc: int, d: int, lowrank: int, eps: float, inject: bool):
        super().__init__()
        self.hc, self.d = hc, d
        self.hc_norm = ZeroCenteredRMSNorm((hc, d), eps)
        self.input_mix_weight_down = nn.Linear(hc * d, lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(lowrank, hc * d, bias=False)
        self.block_inject_weight = nn.Linear(hc * d, hc, bias=False) if inject else None

    def forward(self, res):
        B, T, hc, d = res.shape
        xn = self.hc_norm(res).reshape(B, T, hc * d)
        lo = F.silu(self.input_mix_weight_down(xn) / hc)
        gate = self.input_mix_weight_up(lo)
        mixed = (xn * torch.sigmoid(gate)).reshape(B, T, hc, d).mean(dim=2)
        inject = self.block_inject_weight(xn) / hc if self.block_inject_weight is not None else None
        return mixed, inject


class ShortConv(nn.Module):
    """LFM2/LFM3 のゲート付き短い畳み込み(llama.cpp の build_lfm_shortconv)。
    (B, C, h~) = in_proj(x)、z = causal depthwise conv_k(B * h~)、out = out_proj(C * z)"""

    def __init__(self, d: int, k: int, ctx: dict):
        super().__init__()
        self.in_proj = nn.Linear(d, 3 * d, bias=False)
        self.conv = nn.Conv1d(d, d, k, groups=d, bias=False)  # 重み (d,1,k) は AdamW 側(Muon にしない)
        self.out_proj = nn.Linear(d, d, bias=False)
        self.k, self.ctx = k, ctx

    def forward(self, x):
        B, T, D = x.shape
        b, c, h = self.in_proj(x).chunk(3, dim=-1)
        u = (b * h).transpose(1, 2)  # (B, D, T)
        doc = self.ctx.get("doc")
        if doc is None:
            z = F.conv1d(F.pad(u, (self.k - 1, 0)), self.conv.weight, groups=D)
        else:  # 行をつないだ1本の列で、別の文書の分は 0 にする
            flat = u.transpose(0, 1).reshape(1, D, B * T)
            z = _doc_conv(flat, self.conv.weight[:, 0], None, doc.same[:self.k])[..., :B * T]
            z = z.reshape(D, B, T).transpose(0, 1)
        return self.out_proj(c * z.transpose(1, 2))


class Experts(nn.Module):
    """専門家の SwiGLU をまとめて持つ。重みは [専門家, 出力, 入力](nn.Linear と同じ並び)。
    gate と up は別々に持つ(Muon を密な MLP と同じ単位でかけるため)。書き出すときに HF の
    mlp.experts.gate_up_proj [E, 2*ff, d](gate が先)と down_proj [E, d, ff] にまとめる"""

    def __init__(self, n: int, d: int, ff: int):
        super().__init__()
        self.gate_proj = nn.Parameter(torch.randn(n, ff, d) * d ** -0.5)
        self.up_proj = nn.Parameter(torch.randn(n, ff, d) * d ** -0.5)
        self.down_proj = nn.Parameter(torch.randn(n, d, ff) * ff ** -0.5)

    def forward(self, xs: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
        """xs: 専門家の順に並べたトークン (M, d)。offs: 各専門家の終わりの位置(累積、int32)"""
        dt = torch.bfloat16
        xs = xs.to(dt)
        g = torch._grouped_mm(xs, self.gate_proj.to(dt).transpose(-2, -1), offs=offs)
        u = torch._grouped_mm(xs, self.up_proj.to(dt).transpose(-2, -1), offs=offs)
        return torch._grouped_mm(F.silu(g) * u, self.down_proj.to(dt).transpose(-2, -1), offs=offs)


class MoE(nn.Module):
    """llama.cpp qwen4exp の MoE(Qwen3-Next と同じ): softmax で振り分け、上位 k 個の重みを足して 1 に、
    共有の専門家(1つ、トークンごとの sigmoid ゲート付き)を足す。
    学習では振り分けの偏りを防ぐ補助の損失(Switch 式: 専門家の数 × Σ 振り分けた割合 × 確率の平均)を
    self.aux に置く。推論にない偏り補正(バイアス)は使わない(llama.cpp が読まないため)"""

    def __init__(self, d: int, n_exp: int, top_k: int, ff_exp: int, ff_shared: int, hf_cfg):
        super().__init__()
        self.n, self.k = n_exp, top_k
        self.gate = nn.Linear(d, n_exp, bias=False)
        self.experts = Experts(n_exp, d, ff_exp)
        self.shared_expert = Qwen3_5MLP(hf_cfg, ff_shared) if ff_shared else None
        self.shared_expert_gate = nn.Linear(d, 1, bias=False) if ff_shared else None
        self.aux = None
        self.load = None  # 直近の各専門家に振り分けた割合(見る用)

    def forward(self, x):
        shp = x.shape
        h = x.reshape(-1, shp[-1])
        N = h.shape[0]
        probs = F.softmax(self.gate(h).float(), dim=-1)
        w, idx = probs.topk(self.k, dim=-1)
        w = w / w.sum(-1, keepdim=True)
        flat = idx.flatten()
        counts = torch.bincount(flat, minlength=self.n)
        if self.training:
            frac = counts.float() / (N * self.k)
            self.aux = self.n * (frac * probs.mean(0)).sum()
            self.load = frac.detach()
        order = flat.argsort(stable=True)
        tok = order // self.k
        offs = counts.cumsum(0).to(torch.int32)
        y = self.experts(h[tok], offs)
        y = y * w.flatten()[order, None].to(y.dtype)
        out = torch.zeros(N, shp[-1], device=h.device, dtype=y.dtype).index_add_(0, tok, y)
        if self.shared_expert is not None:
            out = out + torch.sigmoid(self.shared_expert_gate(h)).to(y.dtype) * self.shared_expert(h).to(y.dtype)
        return out.reshape(shp).to(x.dtype)


PATTERN = {"C": "short_conv", "D": "linear_attention", "S": "sliding_attention", "G": "full_attention"}


def hc_combine(res, block_out, inject):
    """build_hc_combine: 各流れに 2*sigmoid(inject) 倍した出力を足す"""
    w = 2.0 * torch.sigmoid(inject)  # (B,T,hc)
    return res + block_out.unsqueeze(2) * w.unsqueeze(-1)


class GatedDeltaNetSigmoid(Qwen3_5GatedDeltaNet):
    """Qwen4 の GDN: 出力ゲートが sigmoid(Qwen3.5 は silu)"""

    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        norm = self.norm
        eps = getattr(norm, "variance_epsilon", None) or getattr(norm, "eps")  # fla 版は eps

        def gated_norm(hidden_states, gate=None):
            return _gated_norm(hidden_states, gate, norm.weight, eps)

        self.norm.forward = gated_norm


def _gated_norm(hidden_states, gate, weight, eps: float):
    dt = hidden_states.dtype
    h = hidden_states.float()
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    h = weight * h.to(dt)
    return (h * torch.sigmoid(gate.float())).to(dt)


class Indexer(nn.Module):
    """QSA のインデクサー(重みだけ。短い文脈では選択が全部になり、出力に影響しない)"""

    def __init__(self, d: int, n_heads: int, head_dim: int, eps: float):
        super().__init__()
        self.index_qk_proj = nn.Linear(d, n_heads * head_dim + head_dim, bias=False)
        self.q_layernorm = ZeroCenteredRMSNorm(head_dim, eps)
        self.k_layernorm = ZeroCenteredRMSNorm(head_dim, eps)


class AttentionQSA(Qwen3_5Attention):
    def __init__(self, config, layer_idx, cfg: dict):
        super().__init__(config, layer_idx)
        self.indexer = Indexer(config.hidden_size, cfg["indexer_n_heads"], cfg["indexer_head_dim"],
                               config.rms_norm_eps)


def ple_rows(input_ids: torch.Tensor, multipliers: list[int], offsets: list[int],
             vocab_sizes: list[int], ngram: int, per_gram: int, eos: int) -> torch.Tensor:
    """llm_graph_input_qwen4exp_ple::set_input と同じハッシュ。(B,T) → (B,T,n_heads)
    文の先頭より前と、EOS より前は EOS として扱う(自分自身の EOS は切らない)。"""
    B, T = input_ids.shape
    ids = input_ids.long()
    ctx = [ids]
    cut = torch.zeros_like(ids, dtype=torch.bool)
    for s in range(1, ngram):
        prev = torch.full_like(ids, -1)
        if s < T:
            prev[:, s:] = ids[:, :-s]
        cut = cut | (prev < 0) | (prev == eos)
        ctx.append(torch.where(cut, torch.full_like(ids, eos), prev))
    out = []
    for n in range(2, ngram + 1):
        mixed = ctx[0] * multipliers[0]
        for j in range(1, n):
            mixed = mixed ^ (ctx[j] * multipliers[j])
        base = (n - 2) * per_gram
        for g in range(per_gram):
            h = base + g
            out.append(torch.remainder(mixed, vocab_sizes[h]) + offsets[h])
    return torch.stack(out, dim=-1)


class PLE(nn.Module):
    """build_ple: n-gram 埋め込みをゲートして足し、膨張畳み込みもかけて足す"""

    def __init__(self, cfg: dict, hc: int, d: int, eps: float):
        super().__init__()
        self.hc, self.d = hc, d
        self.ngram = cfg["ngram_size"]
        self.kern = cfg["ple_conv_kernel_size"]
        self.key_proj = nn.Linear(d, hc * d, bias=False)
        self.value_proj = nn.Linear(d, d, bias=False)
        self.norm_key = ZeroCenteredRMSNorm((hc, d), eps)
        self.norm_query = ZeroCenteredRMSNorm((hc, d), eps)
        self.norm_conv = ZeroCenteredRMSNorm((hc, d), eps)
        self.conv1d = nn.Conv1d(hc * d, hc * d, self.kern, groups=hc * d,
                                dilation=self.ngram, bias=False)

    def forward(self, res, emb, doc=None):  # res (B,T,hc,d), emb (B,T,d)
        B, T, hc, d = res.shape
        key = self.norm_key(self.key_proj(emb).reshape(B, T, hc, d))
        query = self.norm_query(res)
        s = (key.float() * query.float()).sum(-1) / math.sqrt(d)  # (B,T,hc)
        gate = torch.sigmoid(torch.sign(s) * torch.sqrt(s.abs().clamp_min(1e-6))).to(res.dtype)
        gated = self.value_proj(emb).unsqueeze(2) * gate.unsqueeze(-1)  # (B,T,hc,d)
        normalized = self.norm_conv(gated).reshape(B, T, hc * d).transpose(1, 2)
        if doc is not None:  # 学習で文書を詰めたとき: 前の文書を見ないように、たたみ込みを項ごとに書く
            w = self.conv1d.weight[:, 0]  # (C, k)
            conv = None
            for m in range(self.kern):  # m*ngram 個前のトークンに w[:, k-1-m]
                j = m * self.ngram
                xs = F.pad(normalized, (j, 0))[..., :T] * doc.same_rows(j)
                term = xs * w[:, self.kern - 1 - m][None, :, None]
                conv = term if conv is None else conv + term
            conv = F.silu(conv).transpose(1, 2).reshape(B, T, hc, d)
            return res + gated + conv
        pad = (self.kern - 1) * self.ngram
        conv = self.conv1d(F.pad(normalized, (pad, 0)))
        conv = F.silu(conv).transpose(1, 2).reshape(B, T, hc, d)
        return res + gated + conv


class PLEEmbedding(nn.Module):
    """ハッシュ定数と n-gram の表。表の行は全ヘッドで共有(ヘッドごとに範囲を分ける)"""

    def __init__(self, cfg: dict, d: int, seed: int = 1234):
        super().__init__()
        self.ngram = cfg["ngram_size"]
        self.per_gram = cfg["heads_per_ngram"]
        self.n_heads = (self.ngram - 1) * self.per_gram
        self.head_dim = d // self.n_heads
        self.eos = cfg["eos_token_id"]
        g = torch.Generator().manual_seed(seed)
        # 奇数で 2^40 未満(トークン id < 2^20 との積が int64 であふれない)
        mult = (torch.randint(1 << 30, 1 << 40, (self.ngram,), generator=g) * 2 + 1).tolist()
        vocab = [_next_prime(cfg["ple_head_vocab"] + 2 * i) for i in range(self.n_heads)]
        offs = [sum(vocab[:i]) for i in range(self.n_heads)]
        self.register_buffer("layer_multipliers", torch.tensor(mult, dtype=torch.int64))
        self.register_buffer("ngram_heads_offsets", torch.tensor(offs, dtype=torch.int64))
        self.register_buffer("ngram_heads_vocab_sizes", torch.tensor(vocab, dtype=torch.int64))
        self.shard_0 = nn.Embedding(sum(vocab), self.head_dim)
        nn.init.normal_(self.shard_0.weight, std=0.02)

    def forward(self, input_ids):
        rows = ple_rows(input_ids, self.layer_multipliers.tolist(), self.ngram_heads_offsets.tolist(),
                        self.ngram_heads_vocab_sizes.tolist(), self.ngram, self.per_gram, self.eos)
        B, T, H = rows.shape
        return self.shard_0(rows).reshape(B, T, H * self.head_dim)  # ヘッドが遅い軸


def _next_prime(n: int) -> int:
    def ok(x):
        return x > 1 and all(x % p for p in range(2, int(x ** 0.5) + 1))
    while not ok(n):
        n += 1
    return n


# ---------------------------------------------------------------- 文書の境界(学習用)

# DocMask を作ったときに呼ぶ関数(fast_path が区切りの CPU 版を fla に渡すために登録する)
ON_DOCMASK = None


class DocMask:
    """1つの行に複数の文書を詰めたときの境界の情報。文書は <s>(bos)で始まる。

    - attn: 通常の注意のマスク (B,1,T,T)。因果 かつ 同じ文書 (遅延生成)
    - cu_seqlens: GDN の fla カーネルに渡す区切り(行を全部つないだ1本の列での位置)
    - same[j]: GDN の畳み込みで、j 個前のトークンが同じ文書か (1,1,B*T) (遅延生成)
    推論(llama.cpp)では文書は1つなので、これは学習のときだけ使う。
    """

    def __init__(self, input_ids: torch.Tensor, bos: int, conv_k: int = 7, cpu_ids: torch.Tensor | None = None):
        """cpu_ids: 同じ中身の CPU 版(あれば区切りの位置を CPU で数え、GPU を待たずに済む)"""
        B, T = input_ids.shape
        dev = input_ids.device
        self._ids = input_ids
        self._bos = bos
        self._conv_k = conv_k
        self._dev = dev
        self._B, self._T = B, T
        self._doc: torch.Tensor | None = None
        self._attn: torch.Tensor | None = None
        self._same: list[torch.Tensor] | None = None
        self._same_rows: dict[int, torch.Tensor] = {}
        self._swa: dict[int, torch.Tensor] = {}
        if cpu_ids is not None:
            st = cpu_ids == bos
            st[:, 0] = True
            cu = torch.cat([st.flatten().nonzero().flatten(), torch.tensor([B * T])])
            self.max_len = int((cu[1:] - cu[:-1]).max())
            self.cu_seqlens = cu.to(torch.int32).to(dev, non_blocking=True)
            self.cu_cpu = cu  # CPU 版(fla が区切りの表を作るときに GPU を待たずに済む)
        else:
            starts = input_ids == bos
            starts[:, 0] = True
            flat_starts = starts.flatten().nonzero().flatten()
            self.cu_seqlens = torch.cat([flat_starts, torch.tensor([B * T], device=dev)]).to(torch.int32)
            self.max_len = None
            self.cu_cpu = None
        if ON_DOCMASK is not None:
            ON_DOCMASK(self)

    @property
    def doc(self) -> torch.Tensor:
        if self._doc is None:
            starts = self._ids == self._bos
            starts[:, 0] = True
            self._doc = torch.cumsum(starts.long(), dim=1)
        return self._doc

    @property
    def attn(self) -> torch.Tensor:
        if self._attn is None:
            d = self.doc
            causal = torch.ones(self._T, self._T, dtype=torch.bool, device=self._dev).tril()
            self._attn = ((d[:, :, None] == d[:, None, :]) & causal)[:, None]
        return self._attn

    @property
    def same(self) -> list[torch.Tensor]:
        if self._same is None:
            d = self.doc
            gdoc = (d + torch.arange(self._B, device=self._dev)[:, None] * (self._T + 1)).flatten()
            same = []
            for j in range(self._conv_k):
                prev = torch.full_like(gdoc, -1)
                prev[j:] = gdoc[: len(gdoc) - j] if j else gdoc
                same.append((prev == gdoc)[None, None])
            self._same = same
        return self._same

    def swa(self, w: int) -> torch.Tensor:
        """窓の注意のマスク: 同じ文書 かつ 直前 w トークン以内"""
        if w not in self._swa:
            T = self._T
            i = torch.arange(T, device=self._dev)
            self._swa[w] = self.attn & ((i[:, None] - i[None, :]) < w)
        return self._swa[w]

    def same_rows(self, j: int) -> torch.Tensor:
        """(B,1,T): j 個前のトークンが同じ行・同じ文書か(PLE の膨張畳み込み用)"""
        if j not in self._same_rows:
            d = self.doc
            prev = torch.full_like(d, -1)
            prev[:, j:] = d[:, : d.shape[1] - j] if j else d
            self._same_rows[j] = (prev == d)[:, None]
        return self._same_rows[j]


def _doc_aware_conv(conv: nn.Conv1d, ctx: dict):
    """GDN の depthwise 因果畳み込みを、文書をまたがないようにする(ctx["doc"] があるときだけ)"""
    orig = conv.forward
    k = conv.kernel_size[0]

    def fwd(x):  # x: (1, C, L)。呼び出し側は出力の [:L] を使う
        doc = ctx.get("doc")
        if doc is None:
            return orig(x)
        return _doc_conv(x, conv.weight[:, 0], conv.bias, doc.same[:k])

    conv.forward = fwd


def _doc_conv(x, w, bias, same: list):
    """w: (C, k)。j 個前のトークンには重み w[:, k-1-j] をかけ、別の文書なら 0"""
    L, k = x.shape[-1], w.shape[1]
    out = None
    for j in range(k):
        xs = F.pad(x, (j, 0))[..., :L] * same[j]
        term = xs * w[:, k - 1 - j][None, :, None]
        out = term if out is None else out + term
    if bias is not None:
        out = out + bias[None, :, None]
    return F.pad(out, (0, k - 1))


# ---------------------------------------------------------------- 層

class Layer(nn.Module):
    """hc_count > 0 なら Qwen4(ハイパーコネクション)、0 なら Qwen3.5(普通の残差 + RMSNorm)"""

    def __init__(self, cfg: dict, hf_cfg, i: int, ctx: dict):
        super().__init__()
        hc, d, eps = cfg.get("hc_count", 0), cfg["hidden_size"], cfg["rms_norm_eps"]
        self.hc = hc
        self.ctx = ctx
        self.kind = cfg["layer_types"][i]
        self.is_linear = self.kind == "linear_attention"
        self.window = cfg.get("sliding_window", 256)
        if hc:
            self.attn_hyper_connection = HyperConnection(hc, d, cfg["hc_lowrank"], eps, inject=True)
            self.mlp_hyper_connection = HyperConnection(hc, d, cfg["hc_lowrank"], eps, inject=True)
        else:
            self.input_layernorm = ZeroCenteredRMSNorm(d, eps)
            self.post_attention_layernorm = ZeroCenteredRMSNorm(d, eps)
        if self.kind == "short_conv":
            self.conv = ShortConv(d, cfg.get("short_conv_k", 7), ctx)
        elif self.is_linear:
            self.linear_attn = GatedDeltaNetSigmoid(hf_cfg, i) if hc else Qwen3_5GatedDeltaNet(hf_cfg, i)
            _doc_aware_conv(self.linear_attn.conv1d, ctx)
        elif self.kind == "sliding_attention":
            self.self_attn = Qwen3_5Attention(hf_cfg, i)
        else:
            self.self_attn = AttentionQSA(hf_cfg, i, cfg) if hc else Qwen3_5Attention(hf_cfg, i)
        self.sandwich = bool(cfg.get("sandwich")) and not hc
        if self.sandwich:  # LFM3 のサンドイッチ正規化: 部品の出口にも RMSNorm
            self.attn_post_norm = ZeroCenteredRMSNorm(d, eps)
            self.ffn_post_norm = ZeroCenteredRMSNorm(d, eps)
        if cfg.get("num_experts"):
            self.mlp = MoE(d, cfg["num_experts"], cfg["num_experts_per_tok"], cfg["moe_intermediate_size"],
                           cfg["shared_expert_intermediate_size"], hf_cfg)
        else:
            self.mlp = Qwen3_5MLP(hf_cfg, cfg["intermediate_size"])
        self.ple = PLE(cfg, hc, d, eps) if hc and (i + 1) in cfg.get("ple_layer_ids", []) else None

    def mixer(self, x, pos_emb):
        doc = self.ctx.get("doc")
        if self.kind == "short_conv":
            return self.conv(x)
        if self.kind == "sliding_attention":
            if getattr(self.self_attn, "_fast_attn", False):
                mask = None
            elif doc is not None:
                mask = doc.swa(self.window)
            else:
                T = x.shape[1]
                i = torch.arange(T, device=x.device)
                mask = ((i[:, None] >= i[None, :]) & ((i[:, None] - i[None, :]) < self.window))[None, None]
            y, _ = self.self_attn(hidden_states=x, position_embeddings=pos_emb, attention_mask=mask)
            return y
        if self.is_linear:
            if doc is None:
                return self.linear_attn(hidden_states=x)
            B, T, D = x.shape  # fla は行をつないだ1本の列と区切りで文書ごとに状態を切る
            y = self.linear_attn(hidden_states=x.reshape(1, B * T, D), cu_seq_lens_q=doc.cu_seqlens)
            return y.reshape(B, T, D)
        mask = None if getattr(self.self_attn, "_fast_attn", False) else (doc.attn if doc is not None else None)
        y, _ = self.self_attn(hidden_states=x, position_embeddings=pos_emb, attention_mask=mask)
        return y

    def forward(self, res, pos_emb, ple_emb):
        if not self.hc:  # Qwen3.5(sandwich なら LFM3 式)
            y = self.mixer(self.input_layernorm(res), pos_emb)
            res = res + (self.attn_post_norm(y) if self.sandwich else y)
            y = self.mlp(self.post_attention_layernorm(res))
            return res + (self.ffn_post_norm(y) if self.sandwich else y)
        if self.ple is not None:
            res = self.ple(res, ple_emb, self.ctx.get("doc"))
        x, inj = self.attn_hyper_connection(res)
        res = hc_combine(res, self.mixer(x, pos_emb), inj)
        x, inj = self.mlp_hyper_connection(res)
        res = hc_combine(res, self.mlp(x), inj)
        return res


class Qwen4Model(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        self.ctx: dict = {}  # 学習中の文書の境界(DocMask)を層に渡す
        hf = _hf_text_config(cfg)
        d, hc = cfg["hidden_size"], cfg.get("hc_count", 0)
        self.hc = hc
        self.embed_tokens = nn.Embedding(cfg["vocab_size"], d)
        self.layers = nn.ModuleList(Layer(cfg, hf, i, self.ctx) for i in range(cfg["num_hidden_layers"]))
        if hc:
            self.hyper_connection_mixer = HyperConnection(hc, d, cfg["hc_lowrank"], cfg["rms_norm_eps"],
                                                          inject=False)
        else:
            self.norm = ZeroCenteredRMSNorm(d, cfg["rms_norm_eps"])
        self.rotary_emb = Qwen3_5TextRotaryEmbedding(hf)
        self.ple_embedding = PLEEmbedding(cfg, d) if hc and cfg.get("ple_layer_ids") else None
        self.checkpoint = False  # 活性化を保存せず逆伝播で計算し直す(メモリ節約)。層の番号の集合なら、その層だけ
        self.ple_drop = 0.0      # 学習中に n-gram の表を落とす確率

    def _run_layer(self, layer, res, pos_emb, ple_emb, doc):
        prev = self.ctx.get("doc")
        self.ctx["doc"] = doc
        try:
            return layer(res, pos_emb, ple_emb)
        finally:
            self.ctx["doc"] = prev

    def forward(self, input_ids, schedule: list[int] | None = None):
        """schedule: 通る層の番号の並び(ループ用)。None なら 0..L-1 を1回ずつ。
        input_ids が (B, T, s) なら TST の袋: s 個のトークンの埋め込みを平均して 1 位置にする"""
        bags = input_ids.dim() == 3
        B, T = input_ids.shape[:2]
        x = self.embed_tokens(input_ids)
        if bags:
            x = x.mean(dim=2)
            assert self.ple_embedding is None, "TST と PLE は一緒に使えない"
        pos = torch.arange(T, device=input_ids.device)[None, None].expand(3, B, T)
        pos_emb = self.rotary_emb(x, pos)
        ple_emb = self.ple_embedding(input_ids) if self.ple_embedding is not None else None
        if ple_emb is not None and self.training and self.ple_drop > 0:
            # Engram dropout: トークンごとに n-gram の表を引かなかったことにする(表に頼り切らないように)
            keep = torch.rand(B, T, 1, device=ple_emb.device) >= self.ple_drop
            ple_emb = ple_emb * keep.to(ple_emb.dtype)
        res = x.unsqueeze(2).expand(B, T, self.hc, x.shape[-1]).contiguous() if self.hc else x
        for i in (schedule if schedule is not None else range(len(self.layers))):
            layer = self.layers[i]
            ck = self.checkpoint if isinstance(self.checkpoint, bool) else (i in self.checkpoint)
            if ck and self.training:
                # 計算し直すときも同じ文書マスクを使う(ctx は forward の後で空になるので、引数で渡す)
                res = torch.utils.checkpoint.checkpoint(self._run_layer, layer, res, pos_emb, ple_emb,
                                                        self.ctx.get("doc"), use_reentrant=False)
            else:
                res = layer(res, pos_emb, ple_emb)
        if self.hc:
            h, _ = self.hyper_connection_mixer(res)
            return h
        return self.norm(res)


class MTP(nn.Module):
    """1つ先の予測(DeepSeek-V3 / Qwen3-Next 式)。h_t と次のトークンの埋め込みから t+2 を当てる。
    学習の補助の損失。推論で使うなら先読み(スペキュレーティブデコーディング)に使える。"""

    def __init__(self, cfg: dict):
        super().__init__()
        d, eps = cfg["hidden_size"], cfg["rms_norm_eps"]
        c = dict(cfg, hc_count=0, layer_types=["full_attention"], num_hidden_layers=1)
        self.pre_fc_norm_embedding = ZeroCenteredRMSNorm(d, eps)
        self.pre_fc_norm_hidden = ZeroCenteredRMSNorm(d, eps)
        self.fc = nn.Linear(2 * d, d, bias=False)
        self.ctx: dict = {}
        self.layers = nn.ModuleList([Layer(c, _hf_text_config(c), 0, self.ctx)])
        self.norm = ZeroCenteredRMSNorm(d, eps)

    def forward(self, h, next_emb, pos_emb):
        x = self.fc(torch.cat([self.pre_fc_norm_embedding(next_emb), self.pre_fc_norm_hidden(h)], -1))
        return self.norm(self.layers[0](x, pos_emb, None))


def _ce_sum(hc, weight, tc):
    return F.cross_entropy(F.linear(hc, weight).float(), tc, ignore_index=-100, reduction="sum")


def _kl_sum(hs, ht, weight, m):
    """KL(先生 || 生徒)の和。先生の側(ht と重み)には勾配を流さない"""
    ls = F.log_softmax(F.linear(hs, weight).float(), -1)
    lt = F.log_softmax(F.linear(ht.detach(), weight.detach()).float(), -1)
    return ((lt.exp() * (lt - ls)).sum(-1) * m).sum()


def _kd_sum(hs, weight, ht, wt, m):
    """外の先生(別のモデル)からの蒸留: KL(先生 || 生徒) の和。先生の語彙は生徒の先頭 wt.shape[0] 語
    (Sarashina2.2 の 102,400 語。生徒の特殊トークンは先生の確率 0 として扱う)"""
    ls = F.log_softmax(F.linear(hs, weight).float(), -1)[:, :wt.shape[0]]
    lt = F.log_softmax(F.linear(ht, wt).float(), -1)
    return ((lt.exp() * (lt - ls)).sum(-1) * m).sum()


def chunked_kd(h_s, weight, h_t, w_t, mask, chunk: int = 1024):
    h_s, h_t, mask = h_s.flatten(0, -2), h_t.flatten(0, -2), mask.flatten().float()
    total = h_s.new_zeros((), dtype=torch.float32)
    for s in range(0, h_s.shape[0], chunk):
        total = total + torch.utils.checkpoint.checkpoint(_kd_sum, h_s[s:s + chunk], weight, h_t[s:s + chunk],
                                                          w_t, mask[s:s + chunk], use_reentrant=False)
    return total, mask.sum()


def _bag_ce_sum(hc, weight, tc, wts):
    """TST の損失: ロジットは1回だけ作り、袋の s 個のターゲットそれぞれの CE を重み付きで足す。
    hc: (N, d)、tc: (N, s)、wts: (s,) 合計 1"""
    logits = F.linear(hc, weight).float()
    lse = torch.logsumexp(logits, -1, keepdim=True)
    return ((lse - logits.gather(1, tc)) * wts).sum()


def _bag_ce_grad(hc, weight, tc, wts):
    """TST 塊の損失とロジット勾配 (softmax - Σ w_j * one_hot(t_j))"""
    logits = F.linear(hc, weight).float()
    lse = torch.logsumexp(logits, -1, keepdim=True)
    loss = ((lse - logits.gather(1, tc)) * wts).sum()
    p = torch.exp(logits - lse)
    p.scatter_add_(1, tc, (-wts).expand_as(tc))
    return loss, p.to(hc.dtype)


class FusedBagLinearCE(torch.autograd.Function):
    """TST 用 FusedLinearCE: 順伝播で袋 CE の勾配まで計算し逆伝播の巨大出力層 GEMM 再計算を省く"""

    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(ctx, h, weight, targets, wts, chunk):
        ctx.h_dtype = h.dtype
        ctx.w_dtype = weight.dtype
        h_bf = h.to(torch.bfloat16)
        w_bf = weight.to(torch.bfloat16)
        gh = torch.empty_like(h_bf)
        gw = torch.zeros(weight.shape, dtype=torch.float32, device=h.device)
        total = torch.zeros((), dtype=torch.float32, device=h.device)
        for s in range(0, h_bf.shape[0], chunk):
            hc = h_bf[s:s + chunk]
            loss, g = _bag_ce_grad(hc, w_bf, targets[s:s + chunk], wts)
            total += loss
            gh[s:s + chunk] = g @ w_bf
            gw += (g.t() @ hc).float()
        ctx.save_for_backward(gh, gw)
        return total

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, go):
        gh, gw = ctx.saved_tensors
        return (gh * go.to(gh.dtype)).to(ctx.h_dtype), (gw * go.float()).to(ctx.w_dtype), None, None, None


def chunked_bag_ce(h, weight, targets, wts=None, chunk: int = 1024):
    """戻り値は (損失の和, 位置の数)。袋の中の平均なので、損失 / 位置の数 が袋あたりの平均 CE"""
    s = targets.shape[-1]
    h, targets = h.flatten(0, -2), targets.reshape(-1, s)
    if wts is None:
        wts = torch.full((s,), 1.0 / s, device=h.device)
    if FUSED_CE and h.is_cuda:
        return FusedBagLinearCE.apply(h.contiguous(), weight, targets, wts, chunk), torch.tensor(h.shape[0], device=h.device)
    total = h.new_zeros((), dtype=torch.float32)
    for i in range(0, h.shape[0], chunk):
        total = total + torch.utils.checkpoint.checkpoint(_bag_ce_sum, h[i:i + chunk], weight, targets[i:i + chunk],
                                                          wts, use_reentrant=False)
    return total, torch.tensor(h.shape[0], device=h.device)


def compile_parts(model: nn.Module):
    """細かい要素ごとの計算が多い部品だけを torch.compile でまとめる(small で約1.3倍)。
    層全体は文書の境界(毎ステップ作り直す)を読むので、まとめると毎回コンパイルし直しになるため避ける"""
    g = globals()
    for name in ("hc_combine", "_gated_norm", "_doc_conv", "_ce_sum", "_ce_grad", "_bag_ce_sum", "_bag_ce_grad", "_kl_sum", "_kd_sum"):
        if not hasattr(g[name], "_torchdynamo_orig_callable"):
            g[name] = torch.compile(g[name])
    for mod in model.modules():
        if isinstance(mod, (HyperConnection, Qwen3_5MLP, ZeroCenteredRMSNorm)) and not getattr(mod, "_fast", False):
            mod.compile()  # fast_path で差し替えた部品は、中の要素ごとの計算だけ別にコンパイル済み


def _ce_grad(hc, weight, tc):
    """塊の CE の和と、ロジットについての勾配(softmax - onehot)。torch.compile で1つにまとめる"""
    logits = F.linear(hc, weight).float()
    valid = tc != -100
    t = tc.clamp_min(0)
    lse = torch.logsumexp(logits, -1)
    loss = ((lse - logits.gather(1, t[:, None])[:, 0]) * valid).sum()
    p = torch.exp(logits - lse[:, None])
    p = p - F.one_hot(t, logits.shape[1]).float()
    return loss, (p * valid[:, None]).to(hc.dtype)


class FusedLinearCE(torch.autograd.Function):
    """出力層の掛け算と CE を塊ごとに一度にこなす(Liger の FusedLinearCrossEntropy と同じ考え)。
    順伝播の中で勾配まで出してしまうので、ロジットを全部持たず、逆伝播でロジットを作り直さない
    (checkpoint 版より出力層の掛け算が 4 回 → 3 回)。重みの勾配は fp32 で足し合わせる"""

    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(ctx, h, weight, targets, chunk):
        ctx.h_dtype = h.dtype
        ctx.w_dtype = weight.dtype
        h_bf = h.to(torch.bfloat16)
        w_bf = weight.to(torch.bfloat16)
        gh = torch.empty_like(h_bf)
        gw = torch.zeros(weight.shape, dtype=torch.float32, device=h.device)
        total = torch.zeros((), dtype=torch.float32, device=h.device)
        for s in range(0, h_bf.shape[0], chunk):
            hc = h_bf[s:s + chunk]
            loss, g = _ce_grad(hc, w_bf, targets[s:s + chunk])
            total += loss
            gh[s:s + chunk] = g @ w_bf
            gw += (g.t() @ hc).float()
        ctx.save_for_backward(gh, gw)
        return total

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, go):
        gh, gw = ctx.saved_tensors
        return (gh * go.to(gh.dtype)).to(ctx.h_dtype), (gw * go.float()).to(ctx.w_dtype), None, None


FUSED_CE = False  # train.py の --fused-ce で True(速さの比較が済むまでは従来の checkpoint 版)


def chunked_ce(h: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor, chunk: int = 1024,
               hard: tuple[float, float] | None = None):
    """語彙が大きいので、ロジットを一度に作らず塊ごとに損失を出す(塊は逆伝播で計算し直す)。
    targets < 0 は無視。戻り値は (損失の和, 数えたトークン数)。
    hard=(alpha, cap): 難しいトークンを重く学習する(Rho-1 の自己版)。重みは塊の中で
    (損失 / 平均損失)^alpha を cap で頭打ちにし、平均 1 に揃える(勾配の大きさは変わらない)"""
    h, targets = h.flatten(0, -2), targets.flatten()
    if hard is None and FUSED_CE and h.is_cuda:
        return FusedLinearCE.apply(h.contiguous(), weight, targets, chunk), (targets != -100).sum()

    def part(hc, tc):
        if hard is None:
            return _ce_sum(hc, weight, tc)
        ce = F.cross_entropy(F.linear(hc, weight).float(), tc, ignore_index=-100, reduction="none")
        valid = (tc != -100).float()
        n = valid.sum().clamp_min(1)
        c = ce.detach()
        w = ((c / (c.sum() / n).clamp_min(1e-6)).clamp_min(1e-6) ** hard[0]).clamp(max=hard[1]) * valid
        w = w * (n / w.sum().clamp_min(1e-6))
        return (ce * w).sum()

    total = h.new_zeros((), dtype=torch.float32)
    for s in range(0, h.shape[0], chunk):
        total = total + torch.utils.checkpoint.checkpoint(part, h[s:s + chunk], targets[s:s + chunk],
                                                          use_reentrant=False)
    return total, (targets != -100).sum()


def chunked_kl(h_s: torch.Tensor, h_t: torch.Tensor, weight: torch.Tensor, mask: torch.Tensor, chunk: int = 1024):
    """先生(h_t、勾配なし)の分布に生徒(h_s)を寄せる KL(先生 || 生徒) の和。ロジットは塊ごとに作って捨てる"""
    h_s, h_t, mask = h_s.flatten(0, -2), h_t.flatten(0, -2).detach(), mask.flatten().float()

    def part(hs, ht, m):
        return _kl_sum(hs, ht, weight, m)

    total = h_s.new_zeros((), dtype=torch.float32)
    for s in range(0, h_s.shape[0], chunk):
        total = total + torch.utils.checkpoint.checkpoint(part, h_s[s:s + chunk], h_t[s:s + chunk],
                                                          mask[s:s + chunk], use_reentrant=False)
    return total, mask.sum()


class Qwen4ForCausalLM(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        self.model = Qwen4Model(cfg)
        self.mtp = MTP(cfg) if cfg.get("mtp_num_hidden_layers", 0) else None
        self.tst_weights = None  # TST の袋の中の重み(None で一様。s>=8 なら 1/i が良いと論文)
        self.moe_aux = 0.01  # 振り分けの偏りを防ぐ補助の損失の重み(train.py の --moe-aux)
        nn.init.normal_(self.model.embed_tokens.weight, std=0.02)

    def forward(self, input_ids, labels=None, *, doc: DocMask | None = None,
                schedule: list[int] | None = None, mtp_weight: float = 0.0,
                hard: tuple[float, float] | None = None,
                self_kd: tuple[list[int] | None, float] | None = None,
                teacher: tuple | None = None):
        """labels を渡すと (None, 損失) を返す(ロジットは塊ごとに作って捨てる)。
        teacher=(h_t, w_t, mask, alpha): 外の先生の隠れ状態(生徒の位置 0..T-2 にそろえたもの)と出力の重み。
        損失は (1 - alpha) × CE + alpha × KL(先生 || 生徒)(mask の位置だけ)。
        渡さないと (ロジット, None)。
        self_kd=(生徒の schedule, 重み): schedule(例: 2周)の出力を先生にして、生徒の schedule(1周)を
        KL で寄せる。損失は (先生の CE + 生徒の CE) / 2 + 重み × KL"""
        self.model.ctx["doc"] = doc
        if self.mtp is not None:
            self.mtp.ctx["doc"] = doc
        try:
            h = self.model(input_ids, schedule)
            W = self.model.embed_tokens.weight  # tied
            if labels is None:
                return F.linear(h, W), None
            if labels.dim() == 3:  # TST: 位置 t は次の袋(t+1)の s 個のトークンを当てる
                s, n = chunked_bag_ce(h[:, :-1], W, labels[:, 1:], self.tst_weights)
                loss = s / n.clamp_min(1)
                moes = [m for m in self.model.modules() if isinstance(m, MoE) and m.aux is not None]
                if moes and self.training:
                    aux = torch.stack([m.aux for m in moes]).mean()
                    self.last_aux = aux.detach()
                    self.last_max_load = torch.stack([m.load.max() for m in moes]).max() * moes[0].n
                    loss = loss + self.moe_aux * aux
                    for m in moes:
                        m.aux = None
                return None, loss
            tgt = labels[:, 1:].masked_fill(labels[:, 1:] < 0, -100)
            s, n = chunked_ce(h[:, :-1], W, tgt, hard=hard)
            loss = s / n.clamp_min(1)
            if teacher is not None:
                h_t, w_t, kmask, alpha = teacher
                kd, nk = chunked_kd(h[:, :-1], W, h_t, w_t, kmask)
                self.last_ce = loss.detach()
                self.last_kd = (kd / nk.clamp_min(1)).detach()
                loss = (1 - alpha) * loss + alpha * kd / nk.clamp_min(1)
            if self_kd is not None:
                h_s = self.model(input_ids, self_kd[0])
                s_s, _ = chunked_ce(h_s[:, :-1], W, tgt, hard=hard)
                kl, nk = chunked_kl(h_s[:, :-1], h[:, :-1], W, tgt != -100)
                self.last_student_loss = (s_s / n.clamp_min(1)).detach()
                self.last_kl = (kl / nk.clamp_min(1)).detach()
                loss = (loss + s_s / n.clamp_min(1)) / 2 + self_kd[1] * kl / nk.clamp_min(1)
            if self.mtp is not None and mtp_weight > 0:
                B, T = input_ids.shape
                pos = torch.arange(T, device=input_ids.device)[None, None].expand(3, B, T)
                pos_emb = self.model.rotary_emb(h, pos)
                nxt = torch.roll(input_ids, -1, dims=1)  # 位置 t には t+1 のトークン(最後は捨てる)
                hm = self.mtp(h, self.model.embed_tokens(nxt), pos_emb)
                tgt2 = labels[:, 2:].masked_fill(labels[:, 2:] < 0, -100)
                s2, n2 = chunked_ce(hm[:, :-2], W, tgt2)
                self.last_mtp_loss = (s2 / n2.clamp_min(1)).detach()
                loss = loss + mtp_weight * s2 / n2.clamp_min(1)
            moes = [m for m in self.model.modules() if isinstance(m, MoE) and m.aux is not None]
            if moes and self.training:
                aux = torch.stack([m.aux for m in moes]).mean()
                self.last_aux = aux.detach()
                self.last_max_load = torch.stack([m.load.max() for m in moes]).max() * moes[0].n
                loss = loss + self.moe_aux * aux
                for m in moes:
                    m.aux = None
            return None, loss
        finally:
            self.model.ctx["doc"] = None
            if self.mtp is not None:
                self.mtp.ctx["doc"] = None

    def hf_state_dict(self) -> dict[str, torch.Tensor]:
        """変換スクリプト向けの名前にした state_dict"""
        out = {}
        for k, v in self.state_dict().items():
            if k.startswith("model.rotary_emb"):
                continue
            if k.startswith("model.ple_embedding."):
                # ngram 表は ".ngram_embedding.shard_N"、定数は "ple_embedding.<名前>" で探される
                name = k.split(".")[-1] if not k.endswith("weight") else None
                if name is None:
                    k = "model.ngram_embedding.shard_0.weight"
                else:
                    k = f"model.ple_embedding.{name}"
            out[k] = v.contiguous()
        return out
