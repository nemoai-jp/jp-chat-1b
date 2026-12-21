"""データ間の重複を、段落(行)の指紋で見つける。

  python scripts/dedup_lines.py build [名前 …]   # data/text/<名前> の行から指紋を作る → E:/jp-chat-1b-data/linehash/<名前>.npy
  python scripts/dedup_lines.py check 名前 …     # 作った指紋どうしの重なりを表示

使い方(ほかのスクリプトから):
  from dedup_lines import LineIndex
  idx = LineIndex(["nsfw-syosetsu", "web-nsfw"])
  idx.overlap(text)   # → 行(正規化して 20 文字以上)のうち、既存データにもある割合。0.5 以上なら重複として外す

行の正規化: 空白・句読点・記号・草(w)を除く。20 文字未満の行(「はい」「……」など)は数えない。
区切り方が違うデータどうし(章ごと / 1,800 文字ずつの断片 / 書き手ごとにまとめたもの)でも、段落が同じなら見つかる。
"""
from __future__ import annotations

import re
import sys
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TEXT = ROOT / "data" / "text"
OUT = Path("E:/jp-chat-1b-data/linehash")
NORM_RE = re.compile(r"[\s　、。,.!?！？・…‥ー〜~「」『』()（）\[\]【】wWｗ笑]+")
TAG_RE = re.compile(r"<\|[a-z_0-9]+\|>|</?s>")
MIN_LEN = 20


def line_hashes(text: str) -> np.ndarray:
    hs = []
    for l in TAG_RE.sub("\n", text).split("\n"):
        n = NORM_RE.sub("", l)
        if len(n) >= MIN_LEN:
            b = n.encode("utf-8")
            hs.append((zlib.crc32(b) << 32) | zlib.adler32(b))
    return np.array(hs, dtype=np.uint64)


def build(names: list[str]):
    OUT.mkdir(parents=True, exist_ok=True)
    for name in names:
        dst = OUT / f"{name}.npy"
        if dst.exists():
            print(name, "済み")
            continue
        parts = []
        for f in sorted((TEXT / name).glob("part-*.txt")):
            parts.append(np.unique(line_hashes(f.read_text(encoding="utf-8"))))
        h = np.unique(np.concatenate(parts)) if parts else np.array([], dtype=np.uint64)
        np.save(dst, h)
        print(f"{name}: 行の指紋 {len(h):,}", flush=True)


class LineIndex:
    def __init__(self, names: list[str]):
        arrs = [np.load(OUT / f"{n}.npy") for n in names]
        self.h = np.unique(np.concatenate(arrs)) if arrs else np.array([], dtype=np.uint64)

    def overlap(self, text: str) -> float:
        q = line_hashes(text)
        if len(q) == 0 or len(self.h) == 0:
            return 0.0
        i = np.searchsorted(self.h, q).clip(max=len(self.h) - 1)
        return float((self.h[i] == q).mean())


def check(names: list[str]):
    arrs = {n: np.load(OUT / f"{n}.npy") for n in names}
    for a in names:
        for b in names:
            if a < b:
                common = len(np.intersect1d(arrs[a], arrs[b], assume_unique=True))
                print(f"{a} × {b}: 共通の行 {common:,}({common / max(1, len(arrs[a])):.1%} / {common / max(1, len(arrs[b])):.1%})")


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "build":
        build(args)
    elif cmd == "check":
        check(args)
