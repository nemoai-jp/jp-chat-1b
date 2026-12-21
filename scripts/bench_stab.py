"""0.78B の立ち上がりの損失を、束の設定と種を変えて比べる(2026-12-15)"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for name, b, f, seed in (("new_s1", 1, "0.75", 1), ("old_s1", 2, "1.0", 1), ("new_s0", 1, "0.75", 0)):
    print("== RUN", name, flush=True)
    subprocess.run([sys.executable, "scripts/train.py", "--run", f"stab_{name}", "--bench", "45", "--arch", "qwen4",
                    "--preset", "m1", "--pattern", "DDG" * 9 + "G", "--fused-ce", "--fast", "--muon-bf16",
                    "--muon-chunk", "4", "--batch", str(b), "--accum", str(32 // b), "--ckpt-act", "--ckpt-frac", f,
                    "--seed", str(seed)], cwd=ROOT)
