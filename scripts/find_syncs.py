"""学習中に CPU が GPU の終わりを待つ場所(同期)を数える。

使い方: python scripts/find_syncs.py <train.py の引数...>
train.py をそのまま動かし、同期のたびに呼び出し元を記録して、多い順に出す。
"""
import collections
import runpy
import sys
import traceback
import warnings
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
counts: collections.Counter = collections.Counter()
_orig = warnings.showwarning


def _hook(message, category, filename, lineno, file=None, line=None):
    if "synchronizing" not in str(message):
        return _orig(message, category, filename, lineno, file, line)
    st = [f for f in traceback.extract_stack()[:-1] if "warnings" not in f.filename]
    key = " <- ".join(f"{Path(f.filename).name}:{f.lineno}({f.name})" for f in st[-4:][::-1])
    counts[key] += 1


warnings.showwarning = _hook
warnings.simplefilter("always")
torch.cuda.set_sync_debug_mode("warn")
sys.argv = [str(ROOT / "train.py")] + sys.argv[1:]
try:
    runpy.run_path(str(ROOT / "train.py"), run_name="__main__")
finally:
    torch.cuda.set_sync_debug_mode(0)
    tot = sum(counts.values())
    print(f"\n== 同期の回数 合計 {tot}", flush=True)
    for k, n in counts.most_common(25):
        print(f"{n:7d}  {k}", flush=True)
