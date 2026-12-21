"""検証データを固定する(2026-12-11)。

これまで検証データは「各データの最後の .bin の末尾」(train.py の Mixture)だったので、
書き出し直すと検証データまで変わっていた。いまの末尾を data/val/<名前>.bin に写して固定し、
train.py はそれがあればそちらを使う(学習からは今までどおり末尾を外す)。

切り出し方は Mixture と同じ(最後のファイルの末尾 min(262,144, 長さ/10) トークン)なので、
いままでの実験の検証の値と、そのまま比べられる。

  python scripts/make_val.py                 # まだ固定していないものを全部
  python scripts/make_val.py 2ch wiki-full   # 名前の一部で絞る
  python scripts/make_val.py --skip novels-  # トークン化の途中のものを外す
すでにあるものは上書きしない(固定なので)。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TOK = ROOT / "data" / "tokenized"
VAL = ROOT / "data" / "val"
VAL_TOKENS = 262_144
REF = ROOT / "ckpt" / "arch_B_qwen4" / "args.json"  # 比べる相手の実験。これより新しい末尾は注意を出す


def main():
    args = sys.argv[1:]
    skip = []
    if "--skip" in args:
        i = args.index("--skip")
        skip = args[i + 1:]
        args = args[:i]
    VAL.mkdir(parents=True, exist_ok=True)
    ref_t = REF.stat().st_mtime if REF.exists() else None
    for d in sorted(TOK.iterdir()):
        bins = sorted(d.glob("*.bin")) if d.is_dir() else []
        if not bins or (args and not any(a in d.name for a in args)) or any(s in d.name for s in skip):
            continue
        dst = VAL / f"{d.name}.bin"
        if dst.exists():
            print(f"  {d.name:22s} 固定済み")
            continue
        last = np.memmap(bins[-1], dtype=np.uint32, mode="r")
        v = min(VAL_TOKENS, len(last) // 10)
        np.asarray(last[len(last) - v:]).tofile(dst)
        note = ""
        if ref_t and bins[-1].stat().st_mtime > ref_t:
            note = "  (B の実験より後に書き換わっている。B の検証とは別物)"
        print(f"  {d.name:22s} {v:,} トークン{note}")


if __name__ == "__main__":
    main()
