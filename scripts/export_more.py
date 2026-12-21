"""fetch_more.py で取ったデータを学習用のテキストにする(2026-12-10)。

  python scripts/export_more.py wiki     # 日本語 Wikipedia 2025-06 → data/text/wiki-full
  python scripts/export_more.py kokkai   # 国会会議録 → data/text/kokkai
  python scripts/export_more.py edu      # 英語 FineWeb-Edu → data/text/en-edu

日本語(wiki / kokkai)には Web と同じ文体タグを付ける(Web の分類器 data/label/clf.npz の点から。15% は省く)。
英語には付けない(分類器は日本語で学習したもの)。出力の実体は E:/jp-chat-1b-data/text/ に置く。
- wiki: 300 文字未満と曖昧さ回避のページは外す。既存の wiki-*(2023-11 版の一部)とは重なるので、
  配合では wiki-full を使い、古い wiki-* は検証用に残す
- kokkai: 1件 = 1つの発言。実在の政治家の発言だが性的な内容ではないので、そのまま使う
"""
from __future__ import annotations

import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

ROOT = Path(__file__).resolve().parent.parent
CLF = ROOT / "data" / "label" / "clf.npz"
SRC = {
    "wiki": Path(r"E:\jp-chat-1b-wiki\raw\202506\data"),
    "kokkai": Path(r"E:\jp-chat-1b-data\raw_more\kokkai_v2"),
    "edu": Path(r"E:\jp-chat-1b-data\raw_more\fineweb-edu\sample\10BT"),
}
OUT_NAME = {"wiki": "wiki-full", "kokkai": "kokkai", "edu": "en-edu"}
DROP_TAGS = 0.15
BATCH = 2000


def tag_docs(texts: list[str], seed: int) -> list[str]:
    """日本語の文書に文体タグを付ける"""
    from web_select import MAX_CHARS, LinearClf, emoji_bin, lines_bin, tags, vectorizer
    clf, vec = LinearClf(CLF), vectorizer()
    rng = random.Random(seed)
    out = []
    for i in range(0, len(texts), BATCH):
        part = texts[i:i + BATCH]
        p, g = clf.predict(vec.transform([t[:MAX_CHARS] for t in part]))
        for j, t in enumerate(part):
            if rng.random() < DROP_TAGS:
                out.append(t)
                continue

            class R:  # web_select.tags が読む形
                pass
            r = R()
            for k in ("casual", "polite", "dialog", "narrative", "expressive"):
                setattr(r, k, float(p[k][j]))
            r.lines, r.emoji, r.genre = lines_bin(t), emoji_bin(t), int(g[j])
            out.append(tags(r) + t)
    return out


def wiki_one(f: Path) -> list[str]:
    import pyarrow.parquet as pq
    from prep_text import clean
    docs = []
    for r in pq.read_table(f, columns=["title", "text"]).to_pylist():
        t = clean(r["text"] or "")
        if len(t) < 300 or "曖昧さ回避" in t[:200]:
            continue
        docs.append(f"【{clean(r['title'])}】\n\n{t}")
    return tag_docs(docs, hash(f.name) & 0xFFFF)


def kokkai_one(args) -> list[str]:
    f, start, n = args
    from prep_text import clean
    docs = []
    with f.open(encoding="utf-8") as fi:
        for i, l in enumerate(fi):
            if i < start:
                continue
            if i >= start + n:
                break
            t = clean(json.loads(l)["text"])
            if len(t) >= 100:
                docs.append(t)
    return tag_docs(docs, start)


def edu_one(args) -> list[str]:
    """1ファイルが大きい(約 2GB)ので、行のまとまり(row group)ごとに"""
    import pyarrow.parquet as pq
    from prep_text import clean
    f, rg = args
    t = pq.ParquetFile(f).read_row_group(rg, columns=["text"])["text"].to_pylist()
    return [clean(x) for x in t if x and len(x) >= 200]


def main():
    what = sys.argv[1]
    from prep_text import write
    if what == "wiki":
        jobs, fn = sorted(SRC["wiki"].glob("*.parquet")), wiki_one
    elif what == "kokkai":
        jobs = [(f, s, 20000) for f in sorted(SRC["kokkai"].glob("*.jsonl")) for s in range(0, 260000, 20000)]
        fn = kokkai_one
    else:
        import pyarrow.parquet as pq
        jobs = [(f, rg) for f in sorted(SRC["edu"].glob("*.parquet")) for rg in range(pq.ParquetFile(f).num_row_groups)]
        fn = edu_one
    print(f"{what}: {len(jobs)} 個に分けて処理", flush=True)

    def gen():
        with ProcessPoolExecutor(4) as ex:
            for docs in ex.map(fn, jobs):
                yield from docs
    write(OUT_NAME[what], gen())


if __name__ == "__main__":
    main()
