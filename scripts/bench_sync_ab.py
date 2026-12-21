"""区切りの表を CPU で作る直し(fast_path の 6.)のあり・なしを交互に測る(2026-12-15)"""
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for i, on in enumerate("0110"):
    cmd = [sys.executable, "scripts/train.py", "--run", f"sync_ab{i}_{on}", "--bench", "20", "--arch", "qwen4",
           "--preset", "m1", "--pattern", "DDG" * 9 + "G", "--fused-ce", "--fast", "--muon-bf16", "--muon-chunk", "4",
           "--batch", "1", "--accum", "8", "--ckpt-act", "--ckpt-frac", "0.75"]
    r = subprocess.run(cmd, cwd=ROOT, env=dict(os.environ, FLA_HOST_CU=on), capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    m = re.search(r"BENCH (\{.*\})", r.stdout)
    loss = re.findall(r'"step": 20, "loss": ([0-9.]+)', r.stdout)
    print("RESULT", on, m.group(1) if m else r.stderr[-300:], loss, flush=True)
