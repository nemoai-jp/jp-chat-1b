"""0.78B で、束の大きさと計算し直す層の割合を変えて速さとメモリを測る(2026-12-15)。jobboard の --gpu --quiet で包む。
1 回の更新のトークン数はどれも 16,384(本番より小さいので、最適化の割合は全部同じだけ大きめに出る)"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = ["--bench", "14", "--arch", "qwen4", "--preset", "m1", "--pattern", "DDG" * 9 + "G", "--fused-ce", "--fast",
        "--muon-bf16", "--muon-chunk", "4"]
RUNS = [(2, 1.0), (1, 1.0), (1, 0.75), (1, 0.5), (1, 0.25), (1, 0.0), (2, 0.75)]
res = []
for b, f in RUNS:
    ck = ["--ckpt-act", "--ckpt-frac", str(f)] if f > 0 else []
    cmd = [sys.executable, "scripts/train.py", "--run", f"ckb_b{b}_f{int(f * 100)}", "--batch", str(b),
           "--accum", str(8 // b), *BASE, *ck]
    try:
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=400)
        m = re.search(r"BENCH (\{.*\})", r.stdout)
        res.append((b, f, m.group(1) if m else "失敗: " + (r.stderr.strip().splitlines() or ["?"])[-1][:160]))
    except subprocess.TimeoutExpired:
        res.append((b, f, "時間切れ(メモリがあふれて遅い)"))
    print("RESULT", *res[-1], flush=True)
