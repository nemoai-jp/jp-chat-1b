"""(train_dev: train.py の写し。scripts/make_train_dev.py で作る。直接直さない)
jp-chat-1b の学習ループ。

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
            sizes = np.array([len(a) - self.T for a in arrs], dtype=np.float64)
            a = arrs[rng.choice(len(arrs), p=sizes / sizes.sum())]
            o = rng.integers(0, len(a) - self.T)
            out[i] = a[o: o + self.T]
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

    def __init__(self, params, lr=0.02, momentum=0.95, weight_decay=0.0, buf_dtype=None, chunk=0):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay))
        self.buf_dtype, self.chunk = buf_dtype, chunk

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
                if bufs[0].dtype != grads[0].dtype:  # bf16 の勢い: 足し込みは fp32 で計算して bf16 に戻す
                    g32 = torch.stack(grads)
                    b32 = torch.stack(bufs).float().lerp_(g32, 1 - g["momentum"])
                    torch._foreach_copy_(bufs, list(b32.unbind(0)))
                    upd = g32.lerp_(b32, g["momentum"])
                    del b32
                else:
                    torch._foreach_lerp_(bufs, grads, 1 - g["momentum"])
                    upd = torch.stack(grads).lerp_(torch.stack(bufs), g["momentum"])  # Nesterov
                if len(shape) == 3:  # MoE の専門家: [E, 出力, 入力] を E 個の行列として
                    upd = newton_schulz(upd.reshape(len(ps) * shape[0], shape[1], shape[2])).reshape(len(ps), *shape)
                    scale = max(1.0, shape[1] / shape[2]) ** 0.5
                else:
                    upd = newton_schulz(upd.reshape(len(ps), shape[0], -1)).reshape(len(ps), *shape)
                    scale = max(1.0, shape[0] / ps[0][0].numel()) ** 0.5
                torch._foreach_mul_(ps, 1 - g["lr"] * g["weight_decay"])
                torch._foreach_add_(ps, list(upd.to(ps[0].dtype).unbind(0)), alpha=-g["lr"] * scale)


def make_optimizers(model, a):
    muon, adam_decay, adam_plain = [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if (p.ndim == 2 and "embed_tokens" not in n and "ple_embedding" not in n) or ".experts." in n:
            muon.append(p)  # MoE の専門家 [E, 出力, 入力] は専門家ごとの行列として直交化する
        elif p.ndim >= 2:  # 埋め込み・PLE の表・畳み込み
            adam_decay.append(p)
        else:  # ノルム・スカラー
            adam_plain.append(p)
    m = Muon(muon, lr=a.lr, weight_decay=a.wd, buf_dtype=torch.bfloat16 if a.muon_bf16 else None,
             chunk=a.muon_chunk)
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

def build_model(a) -> Qwen4ForCausalLM:
    d, L, ffn, h, kv, hd, lk, lv, lhd = PRESETS[a.preset]
    if a.layers:
        L = a.layers
    hc = a.hc if a.arch == "qwen4" else 0
    cfg = qwen4_config(d, L, ffn, h, kv, hd, lk, lv, lhd, VOCAB, hc_count=hc,
                       ple_layer=1 if (a.arch == "qwen4" and a.ple_vocab) else None,
                       ple_head_vocab=a.ple_vocab or 4099, full_every=a.full_every,
                       max_pos=max(32768, a.seq), layer_pattern=a.pattern, sandwich=a.sandwich,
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
    """行列は N(0, 1/入力次元)、残差に足す出力の射影は 0 から(最初は恒等写像に近い)"""
    zero = ("o_proj", "out_proj", "down_proj")
    for n, p in m.named_parameters():
        if p.ndim == 2 and "embed_tokens" not in n and "ple_embedding" not in n:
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
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--profile", type=int, default=0, help="20 ステップ目から N ステップの時間の内訳を測る(MFU 改善用)")
    p.add_argument("--sources-file", default="", help="使ってよいデータの一覧(JSON の sources)。外のデータが配合にあれば止める")
    p.add_argument("--expect-tok-s", type=float, default=0, help="基準の速さ。1/4 未満が続いたら止める")
    p.add_argument("--max-mem-gb", type=float, default=0, help="メモリの上限。超えたら止める(共有メモリにあふれると極端に遅い)")
    p.add_argument("--max-steps", type=int, default=0, help="速度を測るときなどに途中で止める")
    p.add_argument("--muon-bf16", action="store_true", help="Muon の勢いを bf16 で持つ")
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
    model = build_model(a).to(dev)
    if a.lowp != "bf16" and not (a.fast and a.lowp == "fp8"):  # --fast では FP8 を速い経路の中でやる
        n_low = to_low_precision(model, a.lowp)
        if main_proc:
            print(f"精度 {a.lowp}: 線形層 {n_low} 個")
    teacher = None
    if a.kd_teacher:
        from teacher import Teacher
        teacher = Teacher(ROOT / "models" / a.kd_teacher, a.kd_alpha, dev)
        if main_proc:
            print(f"蒸留: 先生 {a.kd_teacher}({teacher.n_params / 1e6:.0f}M)alpha {a.kd_alpha}")
    if a.fast:
        import fast_path
        n_fast = fast_path.enable(model, fp8=a.lowp == "fp8")
        if main_proc:
            print(f"速い経路: {n_fast}")
    if not a.no_compile:
        compile_parts(model)  # small で約2倍(Muon のまとめ計算とあわせて)
    model.moe_aux = a.moe_aux
    if a.fused_ce:
        import qwen4_model
        qwen4_model.FUSED_CE = True
    model.model.ple_drop = a.ple_drop
    L = model.cfg["num_hidden_layers"]
    n_params = sum(p.numel() for p in model.parameters())
    n_emb = model.model.embed_tokens.weight.numel()
    opts = make_optimizers(model, a)

    tokens_per_step = a.batch * a.seq * a.accum * world
    total_steps = max(1, parse_tokens(a.tokens) // tokens_per_step)
    tst_s, tst_steps = 0, 0
    if a.tst:
        tst_s, r = int(a.tst.split(":")[0]), float(a.tst.split(":")[1])
        tst_steps = int(total_steps * r)
        if a.tst_pow:
            w = 1.0 / torch.arange(1, tst_s + 1, dtype=torch.float32)
            model.tst_weights = (w / w.sum()).to(dev)
        print(f"TST: 袋 {tst_s} トークン、最初の {tst_steps} ステップ({r:.0%})。読むトークンは "
              f"{(tst_steps * tst_s + total_steps - tst_steps) * tokens_per_step / 1e6:.1f}M", flush=True)
    warmup = max(10, int(total_steps * a.warmup))
    loop_n = [int(x) for x in a.loop_n.split(",")]
    loop_p = np.array([float(x) for x in a.loop_p.split(",")] if a.loop_p else [1.0] * len(loop_n))
    loop_p = loop_p / loop_p.sum()

    step = 0
    last = out / "last.pt"
    if last.exists():
        st = torch.load(last, map_location=dev, weights_only=False)
        model.load_state_dict(st["model"])
        for o, s in zip(opts, st["opts"]):
            o.load_state_dict(s)
        step = st["step"]
        if main_proc:
            print(f"再開: {last}(ステップ {step})")
    else:
        (out / "args.json").write_text(json.dumps(vars(a), ensure_ascii=False, indent=1), encoding="utf-8")
        (out / "config.json").write_text(json.dumps(model.cfg, ensure_ascii=False, indent=1), encoding="utf-8")

    fwd_model = model
    if ddp:
        # インデクサー(長い文脈でだけ使う)やループしない層の周回など、使われない重みがある
        fwd_model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[int(os.environ["LOCAL_RANK"])],
                                                              find_unused_parameters=True)

    if main_proc:
        print(f"モデル: {a.arch} {a.preset}  {n_params / 1e6:.1f}M(埋め込み {n_emb / 1e6:.1f}M)"
              f"  層 {L}  ループ {a.loop or 'なし'} {loop_n}  MTP {a.mtp}")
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
    # 1トークンあたりの計算量(前向き+逆伝播)。行列 6N + 注意の分
    n_full = model.cfg["layer_types"].count("full_attention")
    attn_flops = 12 * n_full * model.cfg["num_attention_heads"] * model.cfg["head_dim"] * a.seq / 2
    from qwen4_model import MoE
    inactive = sum(sum(q.numel() for q in m.experts.parameters()) * (1 - m.k / m.n)
                   for m in model.modules() if isinstance(m, MoE))  # MoE で使わない専門家の分
    flops_per_tok = 6 * (n_params - inactive - (model.model.ple_embedding.shard_0.weight.numel()
                                                if model.model.ple_embedding is not None else 0)) + attn_flops
    if inactive:
        print(f"MoE: 1トークンあたり使うパラメータ {(n_params - inactive) / 1e6:.1f}M(全体 {n_params / 1e6:.1f}M)",
              flush=True)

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
        torch.save(dict(model=model.state_dict(), opts=[o.state_dict() for o in opts], step=step,
                        args=vars(a), cfg=model.cfg), tmp)
        tmp.replace(path)

    model.train()
    t0, tok0 = time.time(), 0
    prof, prof_t0, PROF_START = None, 0.0, 20  # --profile: コンパイルが済んだ 20 ステップ目から測る
    while step < total_steps:
        if a.max_steps and step >= a.max_steps:
            break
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
        for k in range(a.accum):
            if tst_s and step < tst_steps:  # TST の袋の段階: s 倍の長さを読み、(B, T, s) の袋にする
                xc = src.batch(a.batch, rng, T=a.seq * tst_s).view(a.batch, a.seq, tst_s)
                x = xc.to(dev, non_blocking=True)
                bag_c = torch.where((xc == BOS).any(-1), BOS, xc[..., 0])  # 文書の始まりを含む袋 = 区切り
                doc = None if a.no_doc_mask else DocMask(bag_c.to(dev, non_blocking=True), BOS, cpu_ids=bag_c)
            else:
                xc = src.batch(a.batch, rng)
                x = xc.to(dev, non_blocking=True)
                doc = None if a.no_doc_mask else DocMask(x, BOS, cpu_ids=xc)
            tch = teacher(x) if teacher is not None else None
            sync = (k == a.accum - 1) or not ddp
            ctx = fwd_model.no_sync() if (ddp and not sync) else torch.enable_grad()
            with ctx, torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss = fwd_model(x, x, doc=doc, schedule=sched, mtp_weight=a.mtp,
                                    hard=hard if in_decay else None, self_kd=self_kd, teacher=tch)
                (loss / a.accum).backward()
            if a.fast:
                fast_path.reset()  # 重みが変わる前に、bf16 にした重みを捨てる
            loss_sum = loss_sum + loss.detach() / a.accum  # .item() は GPU を待つので、記録のときだけ
        def mem(tag):
            if a.mem_report and step < 2 and main_proc:
                torch.cuda.synchronize()
                print(f"  メモリ[{step}] {tag}: 使用 {torch.cuda.memory_allocated() / 2**30:.2f}GB"
                      f"  最大 {torch.cuda.max_memory_allocated() / 2**30:.2f}GB"
                      f"  確保 {torch.cuda.memory_reserved() / 2**30:.2f}GB", flush=True)
        mem("前向き・逆伝播のあと")
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for i, o in enumerate(opts):
            o.step()
            mem(f"最適化 {i} のあと")
            o.zero_grad(set_to_none=True)
        mem("勾配を捨てたあと")
        step += 1
        tok0 += tokens_per_step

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
            if step > 1:
                bench_tps.append(tps)
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            # 点検: 速さが基準の 1/4 未満、またはメモリが上限を超えたら、3 回続けば止める(あふれて遅いまま走らせない)
            if not a.bench and step >= 100:
                bad_now = ((a.expect_tok_s and tps < 0.25 * a.expect_tok_s)
                           or (a.max_mem_gb and rec["mem_gb"] > a.max_mem_gb))
                slow_streak = slow_streak + 1 if bad_now else 0
                if slow_streak >= 3:
                    print(f"中止: 速さ {tps:,.0f} トークン/秒(基準 {a.expect_tok_s:,.0f})、メモリ {rec['mem_gb']}GB"
                          f"(上限 {a.max_mem_gb})。設定か、ほかの仕事との競合を確かめる", flush=True)
                    sys.exit(3)
            t0, tok0 = time.time(), 0
        if main_proc and (step % a.eval_every == 0 or step == total_steps):
            ev = evaluate()
            ev["step"] = step
            print("  検証:", json.dumps({k: round(v, 4) for k, v in ev.items()}, ensure_ascii=False), flush=True)
            logf.write(json.dumps(ev) + "\n")
            logf.flush()
        if main_proc and (step % a.save_every == 0 or step == total_steps):
            save(last)
            if step > total_steps * (1 - a.decay):  # 下げる区間は重みの平均用に残す(重みだけ)
                torch.save(dict(model=model.state_dict(), step=step, cfg=model.cfg), out / f"step{step:07d}.pt")
    if main_proc and a.bench:  # 最初の数回(コンパイルや確保)を除いた平均
        logf.close()
        a.eval_batches = 1
        ev = evaluate()  # 検証の経路(eval・no_grad)も動くことを確かめる
        assert all(math.isfinite(v) for v in ev.values()), ev
        tail = bench_tps[len(bench_tps) // 3:] or bench_tps
        print("BENCH " + json.dumps(dict(tok_s=round(sum(tail) / len(tail)),
                                         mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))))
    elif main_proc:
        save(last)
        print("終了")
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
