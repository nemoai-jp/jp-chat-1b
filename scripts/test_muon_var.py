"""Muon の改良版の計算を、論文の式をそのまま書いたものと比べる"""
import sys
import torch
sys.path.insert(0, "scripts")
from train import Muon, newton_schulz

dev, b, lr = "cuda", 0.95, 0.02
for shape in ((64, 256), (256, 64)):
    for var in ("", "plus", "vs"):
        for bf in (None, torch.bfloat16):
            torch.manual_seed(0)
            W = torch.randn(shape, device=dev)
            p = torch.nn.Parameter(W.clone()); o = Muon([p], lr=lr, momentum=b, variant=var, buf_dtype=bf)
            M = torch.zeros(shape, device=dev); G = torch.zeros(shape, device=dev)
            for t in range(6):
                g = torch.randn(shape, device=dev) * 1e-4 * (1 + 5 * (torch.arange(shape[1], device=dev) % 3))
                p.grad = g.clone(); o.step()
                G = b * G + b * (1 - b) * (M - g) ** 2
                M = b * M + (1 - b) * g
                u = (1 - b) * g + b * M
                if var == "vs":
                    u = u / (G.sqrt() + 1e-8)
                u = newton_schulz(u[None])[0].float()
                s = max(1.0, shape[0] / shape[1]) ** 0.5
                if var == "plus":
                    u = u / (u.square().sum(-2, keepdim=True) + 1e-8).sqrt(); s = (shape[0] / shape[1]) ** 0.5
                W = W - lr * s * u
            err = ((p - W).norm() / W.norm()).item()
            print("TEST", shape, var or "base", "bf16" if bf else "fp32", f"差 {err:.1e}", "更新の大きさ", round((lr * s * u).norm().item(), 4))
