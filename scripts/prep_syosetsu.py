"""成人向けの Web 小説(Elizezen/japanese-nsfw-syosetsu-dataset)を学習用テキストにする。

  python scripts/prep_syosetsu.py     # → data/text/nsfw-syosetsu(文体タグは scripts/tag_curated.py で付ける)

- 人が書いた小説。作者の許諾のない転載なので、著作権法30条の4の範囲(情報解析)で学習にだけ使う(2026-12-09 ユーザー判断)
- 未成年の判定は厳しい方(nsfw_filter.is_blocked_strict)。書き出しでも prep_text.write が基本の判定をもう一度かける
- 本文の先頭 1,000 文字が同じ作品は1つにする(同じ作品の重複を減らし、そのまま覚えるのを防ぐ)
- 配合ではくり返しを1〜2回までにする(PLAN の「NSFW と未成年」)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from nsfw_filter import is_blocked_strict  # noqa: E402
from prep_text import clean, write  # noqa: E402

SRC = Path(__file__).resolve().parent.parent / "data" / "raw" / "nsfw-syosetsu" / "nsfw_0.json"


def docs(stat):
    seen = set()
    for r in json.loads(SRC.read_text(encoding="utf-8")):
        t = clean(r.get("text") or "").strip()
        if len(t) < 300:
            stat["short"] += 1
            continue
        key = hash(t[:1000])
        if key in seen:
            stat["dup"] += 1
            continue
        seen.add(key)
        if is_blocked_strict(t):
            stat["blocked"] += 1
            continue
        yield t


if __name__ == "__main__":
    stat = {"short": 0, "dup": 0, "blocked": 0}
    write("nsfw-syosetsu", docs(stat))
    print(stat)
