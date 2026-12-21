"""fast_path(速い経路)が元の経路と同じ計算をするか確かめる(GPU、数十秒)。
同じ重みの2つのモデルに、文書を詰めた同じ入力を通し、損失と全部の勾配を比べる。
速い経路は checkpoint あり(計算し直しで、bf16 にした重みを使い回すところも試す)。
  python scripts/test_fast_path.py
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import fast_path  # noqa: E402
from qwen4_model import DocMask, Qwen4ForCausalLM, qwen4_config  # noqa: E402

torch.manual_seed(0)
dev = "cuda"


def build(pattern: str, hc: int):
    cfg = qwen4_config(256, len(pattern), 768, 4, 2, 64, 4, 4, 64, 4096, hc_count=hc,
                       ple_layer=1 if hc else None, layer_pattern=pattern, sliding_window=32)
    if not hc:
        cfg.update(architectures=["Qwen3_5ForCausalLM"], model_type="qwen3_5_text")
    m = Qwen4ForCausalLM(cfg).to(dev)
    for p in m.parameters():  # 0 で始まる重み(正規化など)も動かして、違いが出るようにする
        if p.dim() == 1:
            p.data.normal_(0, 0.1)
    return m


def run(m, x, xc, steps: int, fast: bool, bf16: bool = True):
    m.train()
    losses = []
    opt = torch.optim.SGD(m.parameters(), lr=1e-2)
    for _ in range(steps):
        doc = DocMask(x, 1, cpu_ids=xc) if fast else DocMask(x, 1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            _, loss = m(x, x, doc=doc)
        loss.backward()
        if fast:
            fast_path.reset()
        losses.append(loss.item())
        grads = {n: p.grad.detach().float().clone() for n, p in m.named_parameters() if p.grad is not None}
        opt.step()
        opt.zero_grad()
    return losses, grads


def main():
    ok = True
    for pattern, hc in [("DDDGDDDG", 4), ("DDSGCDDG", 4), ("DDDG", 0)]:
        ref = build(pattern, hc)
        new = copy.deepcopy(ref)
        print(f"== 並び {pattern}  HC {hc}  差し替え {fast_path.enable(new)}")
        new.model.checkpoint = True
        xc = torch.randint(3, 4096, (2, 256))
        xc[0, 50] = xc[0, 130] = xc[1, 200] = 1  # 文書の区切り
        x = xc.to(dev)
        ref32 = copy.deepcopy(ref)
        l0, g0 = run(ref, x, xc, 3, False)
        l1, g1 = run(new, x, xc, 3, True)
        lr, gr = run(ref32, x, xc, 3, False, bf16=False)  # float32 の「正解」

        def err(g):
            return {n: ((g[n] - gr[n]).norm() / gr[n].norm().clamp_min(1e-12)).item() for n in gr}
        e0, e1 = err(g0), err(g1)
        # 速い経路のずれが、元の経路(同じ bf16)のずれより目立って大きい部品
        bad = sorted(((e1[n] - e0[n], n) for n in gr if e1[n] > 1.5 * e0[n] + 0.02), reverse=True)
        missing = set(g0) ^ set(g1)
        print("  損失 float32:", [round(v, 5) for v in lr])
        print("  損失 元(bf16):", [round(v, 5) for v in l0])
        print("  損失 速(bf16):", [round(v, 5) for v in l1])
        print(f"  float32 とのずれ(勾配、最大) 元 {max(e0.values()):.4f}  速 {max(e1.values()):.4f}")
        print("  速い経路だけ大きくずれる部品:", [(n, round(e0[n], 4), round(e1[n], 4)) for _, n in bad[:5]] or "なし")
        if max(abs(a - b) for a, b in zip(l0, l1)) > 0.01 or bad or missing:
            ok = False
            print("  ** 合わない **")
    # FP8(計算が少し変わる): 走ることと、損失が bf16 と大きく違わないことだけ見る
    ref = build("DDDGDDDG", 4)
    new = copy.deepcopy(ref)
    fast_path.enable(new, fp8=True)
    new.model.checkpoint = True
    xc = torch.randint(3, 4096, (2, 256))
    xc[0, 50] = 1
    x = xc.to(dev)
    l0, _ = run(ref, x, xc, 3, False)
    l1, _ = run(new, x, xc, 3, True)
    fast_path.FP8 = False
    print("== FP8  損失 bf16:", [round(v, 4) for v in l0], " FP8:", [round(v, 4) for v in l1])
    if max(abs(a - b) for a, b in zip(l0, l1)) > 0.05:
        ok = False
        print("  ** FP8 の損失が離れすぎ **")
    print("結果:", "合格" if ok else "不合格")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
