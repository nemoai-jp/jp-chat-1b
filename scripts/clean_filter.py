"""質の点検(scripts/quality_check.py)の結果で、文書を外す(2026-12-11、ユーザー了承)。

  wiki-full    羅列(ひらがな 15% 未満・200 字以上: 一覧・表・年表)の記事を外す。その場で書き換える(実験に使っていないため)
  jp-roleplay  文字化け(U+FFFD など)のある文書を外す → jp-roleplay-clean(元は比較実験で使うので残す)
  rp-10turns   繰り返し(圧縮率 0.2 未満か、同じ行が 3 割超)の文書を外す → rp-10turns-clean

外した文書は消さずに E:/jp-chat-1b-data/removed/<名前>/ に残す。
書き換えたものは、元の文章・トークン化の結果・固定した検証データも同じ場所に移す(あとで作り直す)。
  python scripts/clean_filter.py
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from prep_text import PART_BYTES  # noqa: E402
from quality_check import metrics  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TEXT = ROOT / "data" / "text"
TOK = ROOT / "data" / "tokenized"
VAL = ROOT / "data" / "val"
REMOVED = Path("E:/jp-chat-1b-data/removed")  # 大きいので E に置く

RULES = {  # 元の名前: (書き出す名前, 外す条件)
    "wiki-full": ("wiki-full", lambda m: "羅列" in m["flags"]),
    "jp-roleplay": ("jp-roleplay-clean", lambda m: m["moji"] > 0),
    "rp-10turns": ("rp-10turns-clean", lambda m: "繰り返し" in m["flags"]),
}


def docs_of(d: Path):
    for p in sorted(d.glob("part-*.txt")):
        for chunk in p.read_text(encoding="utf-8").split("<s>"):
            if chunk.strip():
                yield "<s>" + chunk


class PartWriter:
    """少しずつ書く(Wikipedia 全文は大きく、全部をメモリに持たない)"""

    def __init__(self, out: Path):
        self.out, self.part, self.buf, self.size, self.n, self.chars = out, 0, [], 0, 0, 0
        out.mkdir(parents=True, exist_ok=True)

    def add(self, s: str):
        self.buf.append(s)
        self.size += len(s.encode("utf-8"))
        self.n += 1
        self.chars += len(s)
        if self.size >= PART_BYTES:
            self.flush()

    def flush(self):
        if self.buf:
            (self.out / f"part-{self.part:04d}.txt").write_text("".join(self.buf), encoding="utf-8", newline="\n")
            self.part, self.buf, self.size = self.part + 1, [], 0


def move_aside(src: Path, dst: Path):
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            dst = dst.with_name(dst.name + "_old")
        shutil.move(str(src), str(dst))


def main():
    for name, (out_name, drop) in RULES.items():
        src = TEXT / name
        if out_name == name:  # その場で書き換え: 古い part・トークン化・検証データを退避してから、退避先から読む
            for p in sorted((TEXT / name).glob("part-*.txt")):
                move_aside(p, REMOVED / name / "orig_text" / p.name)
            for b in sorted((TOK / name).glob("*.bin")):  # フォルダは E へのリンクなので、中身だけ移す
                move_aside(b, REMOVED / name / "orig_tokenized" / b.name)
            move_aside(VAL / f"{name}.bin", REMOVED / name / "orig_val.bin")
            src = REMOVED / name / "orig_text"
        keep, gone = PartWriter(TEXT / out_name), PartWriter(REMOVED / name / "text")
        for doc in docs_of(src):
            (gone if drop(metrics(doc.replace("<s>", "").replace("</s>", "\n"), False)) else keep).add(doc)
        keep.flush()
        gone.flush()
        print(f"{name:14s} → {out_name:18s} 残す {keep.n:,} 文書({keep.chars / 1e6:.1f}M 字、{keep.part} ファイル)  "
              f"外す {gone.n:,} 文書({gone.chars / 1e6:.1f}M 字、"
              f"{gone.chars / max(1, keep.chars + gone.chars) * 100:.1f}%)", flush=True)


if __name__ == "__main__":
    main()
