"""低い精度(FP8 / NVFP4)の行列計算が 5060 Ti で動くか、どれだけ速いかを測る。

  python scripts/lowprec_bench.py check    # 動くかと誤差だけ(GPU をほとんど使わない)
  python scripts/lowprec_bench.py bench    # m1 の形で順伝播+逆伝播の時間(GPU を空けてから)

m1 の線形層の形(hidden 1280, FFN 3584)で、1回 8 行 × 2048 トークン = 16,384 トークン分を流す。
"""
from __future__ import annotations

import copy
import sys
import time

import torch
import torch.nn as nn

D, FFN = 1280, 3584
SHAPES = [("qkv/out 1280→1280", D, D), ("FFN 上 1280→3584", D, FFN), ("FFN 下 3584→1280", FFN, D)]


def load_nvfp4():
    """torchao の moe_training/__init__ は MoE 用の FP8 カーネルを読み込み、新しい triton(3.9)で
    落ちる。NVFP4 の学習用の線形層だけを使うので、親パッケージの __init__ を飛ばして読む"""
    import importlib
    import types
    from pathlib import Path

    import torchao.prototype as tp
    name = "torchao.prototype.moe_training"
    if name not in sys.modules:
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(Path(tp.__file__).parent / "moe_training")]
        sys.modules[name] = pkg
    return importlib.import_module(name + ".nvfp4_training.nvfp4_training").NVFP4Linear


def variants():
    out = {"bf16": lambda m: m}
    try:
        from torchao.float8 import Float8LinearConfig, convert_to_float8_training
        out["fp8 tensorwise"] = lambda m: convert_to_float8_training(m)
        out["fp8 rowwise"] = lambda m: convert_to_float8_training(
            m, config=Float8LinearConfig.from_recipe_name("rowwise"))
    except Exception as e:  # noqa: BLE001
        print("fp8 なし:", e)
    try:
        NVFP4Linear = load_nvfp4()

        def nvfp4(m):
            for n, c in list(m.named_children()):
                if isinstance(c, nn.Linear):
                    setattr(m, n, NVFP4Linear.from_linear(c))
            return m
        out["nvfp4"] = nvfp4
    except Exception as e:  # noqa: BLE001
        print("nvfp4 なし:", e)
    return out


def make(i, o):
    m = nn.Sequential(nn.Linear(i, o, bias=False)).cuda().to(torch.bfloat16)
    nn.init.normal_(m[0].weight, 0, i ** -0.5)
    return m


def run(m, x, g, n):
    for _ in range(3):
        y = m(x)
        y.backward(g)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        y = m(x)
        y.backward(g)
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / n


def main(mode):
    torch.manual_seed(0)
    tok = 16384 if mode == "bench" else 2048
    vs = variants()
    for name, i, o in SHAPES:
        base = make(i, o)
        x = torch.randn(tok, i, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        g = torch.randn(tok, o, device="cuda", dtype=torch.bfloat16)
        ref = base(x).float()
        print(f"■ {name}")
        t_bf16 = None
        for vn, fn in vs.items():
            try:
                m = fn(copy.deepcopy(base))
                y = m(x).float()
                err = ((y - ref).norm() / ref.norm()).item()
                msg = f"  {vn:15s} 誤差 {err:.4f}"
                if mode == "bench":
                    mc = torch.compile(m)
                    dt = run(mc, x, g, 50)
                    flops = 6 * tok * i * o
                    t_bf16 = t_bf16 or dt
                    msg += f"  {dt*1e3:7.2f} ms  {flops/dt/1e12:6.1f} TFLOPS  bf16 比 {t_bf16/dt:4.2f} 倍"
                print(msg, flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"  {vn:15s} 失敗: {type(e).__name__}: {str(e)[:200]}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "check")
