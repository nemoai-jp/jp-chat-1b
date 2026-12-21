"""Web の本文に残ったブログの枠の行(テーマ・ジャンル、コメント数、ランキングの誘導など)を落とす(2026-12-11)。

  python scripts/web_boilerplate.py <data/text の下の名前> [並列数]     # 例: web-v2

生成例に「テーマ：保健室 / 作者名 / 番号つき台詞」の形が出たので入れた。web-v2 の 8 ファイルで数えた頻度(1 万行あたり):
テーマ/ジャンル 1.4、コメント・トラックバック数 2.4、「この記事へのコメント」など 2.2、posted by/at 0.2、
ランキングの誘導 11.3。日付だけの行(11.5)は日記の見出しとして自然なので残す。
1 行の中に文書の区切りや文体タグ(<|…|>)があるので、タグで区切った本文の部分ごとに判定し、タグは残す。
ファイルは .tmp に書いてから置き換える(途中で止めても元のファイルは壊れない)。
"""
from __future__ import annotations

import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TAG = re.compile(r"(<\|[^|<>]{1,40}\|>|</?s>)")
DROP = [
    re.compile(r"^\s*(テーマ|ジャンル|カテゴリー?)\s*[:：]"),
    re.compile(r"(コメント|トラックバック|TB|ｺﾒﾝﾄ)\s*[\(（:：]\s*\d+\s*[\)）]?\s*$"),
    re.compile(r"^\s*\|?\s*(コメント|トラックバック)\s*[:：(（]\s*\d+"),
    re.compile(r"^\s*(この記事へのコメント|この記事へのトラックバック|コメントを書く|コメントする|トラックバックURL|コメントの投稿)"),
    re.compile(r"(?i)^\s*posted (by|at)\b"),
]
RANK = re.compile(r"(ブログランキング|にほんブログ村|ブログ村|ランキングに参加|応援クリック|クリックお願い|(ポチ|ぽち)(ッ|っ)と|ポチお願い)")


def drop(seg: str) -> bool:
    s = seg.strip()
    if not s:
        return False
    if any(p.search(s) for p in DROP):
        return True
    return len(s) <= 80 and bool(RANK.search(s))


def clean_file(path: str) -> tuple[int, int]:
    p = Path(path)
    tmp = p.with_suffix(".tmp")
    removed = total = 0
    with open(p, encoding="utf-8") as fi, open(tmp, "w", encoding="utf-8", newline="\n") as fo:
        for line in fi:
            total += 1
            parts = TAG.split(line.rstrip("\n"))
            out = []
            for i, seg in enumerate(parts):
                if i % 2 == 0 and drop(seg):  # 偶数番目が本文、奇数番目がタグ
                    removed += 1
                    continue
                out.append(seg)
            new = "".join(out)
            if new.strip() or not line.strip():
                fo.write(new + "\n")
            else:
                removed += 0  # 本文が全部落ちた行は書かない
    tmp.replace(p)
    return removed, total


def main():
    name = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    files = sorted(str(f) for f in (ROOT / "data" / "text" / name).glob("part-*.txt"))
    print(f"{name}: {len(files)} ファイル", flush=True)
    rem = tot = 0
    with ProcessPoolExecutor(n) as ex:
        for i, (r, t) in enumerate(ex.map(clean_file, files, chunksize=4)):
            rem += r
            tot += t
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(files)}  落とした部分 {rem:,}  行 {tot:,}", flush=True)
    print(f"済み: 落とした部分 {rem:,} / 行 {tot:,}", flush=True)


if __name__ == "__main__":
    main()
