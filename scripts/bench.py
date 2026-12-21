"""学習1ステップのメモリと速さを、構成を変えながら測る。

  python scripts/bench.py --preset tiny --batch 8 --seq 2048
"""
import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from qwen4_model import DocMask  # noqa: E402
from train import PRESETS, build_model, make_optimizers, schedule_for  # noqa: E402

VARIANTS = {
    "qwen35": dict(arch="qwen35"),
    "qwen35+doc": dict(arch="qwen35", doc=True),
    "qwen4": dict(arch="qwen4"),
    "qwen4+doc": dict(arch="qwen4", doc=True),
    "qwen4+doc+ple": dict(arch="qwen4", doc=True, ple_vocab=4099),
    "qwen4+doc+ple+mtp": dict(arch="qwen4", doc=True, ple_vocab=4099, mtp=0.3),
    "qwen4+doc+ple+loop2": dict(arch="qwen4", doc=True, ple_vocab=4099, loop="2:6", n_loop=2),
}


def run(name, v, a):
    ns = argparse.Namespace(preset=a.preset, layers=0, hc=4, arch=v["arch"], ple_vocab=v.get("ple_vocab", 0),
                            full_every=4, mtp=v.get("mtp", 0.0), seq=a.seq, ckpt_act=a.ckpt_act,
                            lr=0.02, adam_lr=3e-3, wd=0.1, loop=v.get("loop", ""))
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    m = build_model(ns).cuda().train()
    opts = make_optimizers(m, ns)
    sched = schedule_for(ns, m.cfg["num_hidden_layers"], v.get("n_loop", 1))
    x = torch.randint(3, 102528, (a.batch, a.seq), device="cuda")
    for i in range(0, a.seq, 300):
        x[:, i] = 1
    times = []
    for it in range(a.steps):
        torch.cuda.synchronize()
        t = time.time()
        doc = DocMask(x, 1) if v.get("doc") else None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss = m(x, x, doc=doc, schedule=sched, mtp_weight=ns.mtp)
        loss.backward()
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        times.append(time.time() - t)
    dt = sum(times[2:]) / max(1, len(times) - 2)
    print(f"{name:24s} {a.batch * a.seq / dt:9,.0f} トークン/秒  最大メモリ {torch.cuda.max_memory_allocated() / 2**30:5.2f}GB",
          flush=True)
    del m, opts


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--preset", default="tiny", choices=list(PRESETS))
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seq", type=int, default=2048)
    p.add_argument("--steps", type=int, default=6)
    p.add_argument("--ckpt-act", action="store_true")
    p.add_argument("--only", default="")
    a = p.parse_args()
    for k, v in VARIANTS.items():
        if not a.only or any(o == k for o in a.only.split(",")):
            run(k, v, a)
