"""いくつかのコマンドを順に実行する(jobboard の run で1つの仕事として包むため)。
  python scripts/run_seq.py "python a.py x" "python b.py y"
1つが失敗しても次へ進み、最後に失敗の数を返す。
Windows の CreateProcess は相対パスのプログラムを見つけられないことがあるので、
先頭のプログラムが今のフォルダにあれば絶対パスに直す。"""
import os
import shlex
import subprocess
import sys

bad = 0
for c in sys.argv[1:]:
    print(f"==== {c}", flush=True)
    args = shlex.split(c)
    if os.path.exists(args[0]):
        args[0] = os.path.abspath(args[0])
    try:
        bad += subprocess.run(args).returncode != 0
    except OSError as e:
        print(f"起動できなかった: {e}", flush=True)
        bad += 1
sys.exit(bad)
