"""nsys で取った記録(.nsys-rep)から、GPU の時間の内訳を種類ごとにまとめる(MFU 改善用、2026-12-11)。

  NSYS=1 nsys profile -t cuda,nvtx --capture-range=cudaProfilerApi -o data/profile/<run>/nsys \
      python scripts/train.py --bench 40 --profile 10 ...
  python scripts/nsys_report.py data/profile/<run>/nsys.nsys-rep [壁時計の秒]

種類分けは train.py の PROF_GROUPS と同じ。上位 40 の関数も出す。
"""
from __future__ import annotations

import csv
import io
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
NSYS = r"C:\Program Files\NVIDIA Corporation\Nsight Systems 2025.6.3\target-windows-x64\nsys.exe"


def groups():
    src = (Path(__file__).parent / "train.py").read_text(encoding="utf-8")
    i = src.index("PROF_GROUPS = [")
    j = src.index("\n]\n", i)
    ns: dict = {}
    exec(src[i:j + 2], ns)
    return ns["PROF_GROUPS"]


def main():
    rep = Path(sys.argv[1])
    wall = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    out = subprocess.run([NSYS, "stats", "-q", "-r", "cuda_gpu_kern_sum,cuda_gpu_mem_time_sum", "-f", "csv",
                          "-o", "-", str(rep)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    text = out.stdout
    rows = []
    for block in re.split(r"\n\s*\n", text):
        lines = [l for l in block.splitlines() if l.strip()]
        if not lines or "Total Time" not in lines[0]:
            continue
        for r in csv.DictReader(io.StringIO("\n".join(lines))):
            name = r.get("Name") or r.get("Operation") or "?"
            rows.append((name, float(r["Total Time (ns)"]) / 1e9, int(r.get("Instances") or r.get("Count") or 0)))
    if not rows:
        print("集計できなかった:", out.stderr[-2000:])
        return
    total = sum(t for _, t, _ in rows)
    by: dict[str, float] = {}
    pats = groups()
    for name, t, _ in rows:
        g = next((n for n, pat in pats if re.search(pat, name, re.I)), "その他(要素ごとの演算など)")
        by[g] = by.get(g, 0.0) + t
    print(f"GPU が動いていた時間 {total:.2f} 秒" + (f"(壁時計 {wall:.2f} 秒の {total / wall * 100:.0f}%)" if wall else ""))
    for g, t in sorted(by.items(), key=lambda x: -x[1]):
        print(f"  {g:24s} {t:7.3f} 秒  {t / total * 100:5.1f}%")
    print("上位の関数:")
    for name, t, n in sorted(rows, key=lambda x: -x[1])[:40]:
        print(f"  {t / total * 100:5.1f}%  {n:6d} 回  {name[:150]}")


if __name__ == "__main__":
    main()
