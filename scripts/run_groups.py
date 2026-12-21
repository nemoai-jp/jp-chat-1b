"""run_exp.py の比較の組を順に回す(jobboard の run --gpu で包んで使う)。

  python scripts/run_groups.py moe tst      # data/<組>.log に書く
"""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = str(ROOT / "tools" / "venv" / "Scripts" / "python.exe")
for g in sys.argv[1:]:
    with open(ROOT / "data" / f"{g}.log", "a", encoding="utf-8") as f:
        f.write(f"==== {g} 開始 {time.ctime()}\n")
        f.flush()
        subprocess.run([PY, str(ROOT / "scripts" / "run_exp.py"), g], stdout=f, stderr=subprocess.STDOUT,
                       env={**os.environ, "PYTHONIOENCODING": "utf-8"}, cwd=ROOT)
