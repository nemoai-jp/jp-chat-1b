"""nsys で small と m1 の GPU 時間の内訳を測る(2026-12-11)。jobboard の --gpu で包んで動かす。
  python scripts/nsys_prof.py [名前...]   (省略時は全部)
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = str(ROOT / "tools" / "venv" / "Scripts" / "python.exe")
sys.path.insert(0, str(Path(__file__).parent))
from nsys_report import NSYS  # noqa: E402

BASE = ["scripts/train.py", "--bench", "40", "--profile", "10", "--arch", "qwen4", "--ckpt-act", "--fused-ce"]
RUNS = {
    "nsys_small": ["--preset", "small", "--batch", "8"],
    "nsys_m1": ["--preset", "m1", "--batch", "2"],
    # v1 の今の設定(2026-12-15)。本番は accum 16 なので、最適化の割合は 1/4 に読み替える
    "nsys_m1_fast": ["--preset", "m1", "--pattern", "DDG" * 9 + "G", "--fast", "--batch", "2", "--accum", "4",
                     "--muon-bf16", "--muon-chunk", "4", "--bench", "26", "--profile", "4"],
}


def main():
    names = sys.argv[1:] or list(RUNS)
    env = dict(os.environ, NSYS="1")
    for n in names:
        out = ROOT / "data" / "profile" / n
        out.mkdir(parents=True, exist_ok=True)
        rep = out / "nsys"
        cmd = [NSYS, "profile", "-t", "cuda,nvtx", "--capture-range=cudaProfilerApi", "--capture-range-end=stop",
               "-f", "true", "-o", str(rep), PY, *BASE, "--run", n, *RUNS[n]]
        print("====", n, flush=True)
        r = subprocess.run(cmd, cwd=ROOT, env=env)
        print("終了コード", r.returncode, flush=True)
        f = rep.with_suffix(".nsys-rep")
        if f.exists():
            subprocess.run([PY, str(ROOT / "scripts" / "nsys_report.py"), str(f)], cwd=ROOT)


if __name__ == "__main__":
    main()
