"""FineWeb の選別候補(E:\\jp-chat-1b-web\\cand)から、成人どうしの性的な文章を抜き出す。

  python scripts/web_nsfw.py scan     # → E:\\jp-chat-1b-web\\nsfw\\<シャード>.jsonl
  python scripts/web_nsfw.py show     # 例を見る
  python scripts/web_nsfw.py export   # → data/text/web-nsfw(文体タグは scripts/tag_curated.py で付ける)

条件: 性的な語が5回以上、かつ 1,000 文字に1回以上。品質 3.0 以上(出会い系・アフィリエイトのスパムを減らす)。
未成年を示す語が近くにある文書は scripts/nsfw_filter.py の is_blocked で必ず外す(書き出しでも prep_text.write がもう一度外す)。
体験談、風俗・AV のレビュー、BL のレビュー、性や体の悩みの Q&A などが入る。
"""
from __future__ import annotations

import collections
import json
import random
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).parent))
from nsfw_filter import SEX_RE, is_blocked_strict as is_blocked  # noqa: E402  厳しい判定を使う

CAND = Path(r"E:\jp-chat-1b-web\cand")
OUT = Path(r"E:\jp-chat-1b-web\nsfw")
MIN_QUALITY = 3.0
MIN_HITS, MIN_DENSITY = 5, 1.0  # 回数、1,000 文字あたり
# 実在のアイドル・芸能人を性的に書いた二次創作は使わない(AV 作品のレビューは商業作品の紹介なので残す)
REAL_PERSON_RE = re.compile(r"欅坂|櫻坂|乃木坂|日向坂|AKB|SKE48|NMB48|HKT48|NGT48|STU48|モーニング娘|ハロプロ|ジャニーズ|"
                            r"アイドル(?:の)?(?:エロ|官能)小説|芸能人(?:の)?(?:エロ|官能)|女子アナ(?:の)?(?:エロ|官能)|(?:エロ|官能)小説.{0,10}(?:アイドル|芸能人)")


def scan_one(f: Path):
    out = OUT / (f.stem + ".jsonl")
    if out.exists():
        return f.stem, -1, 0
    n = blocked = 0
    tmp = out.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as w:
        for b in pq.ParquetFile(f).iter_batches(batch_size=8192, columns=["id", "url", "author", "text", "quality"]):
            for r in b.to_pylist():
                if r["quality"] < MIN_QUALITY:
                    continue
                t = r["text"]
                k = len(SEX_RE.findall(t))
                if k < MIN_HITS or k * 1000 / len(t) < MIN_DENSITY:
                    continue
                if is_blocked(t):
                    blocked += 1
                    continue
                w.write(json.dumps(dict(id=r["id"], url=r["url"], author=r["author"], quality=r["quality"], text=t),
                                   ensure_ascii=False) + "\n")
                n += 1
    tmp.replace(out)
    return f.stem, n, blocked


def scan():
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(6) as ex:
        for stem, n, bl in ex.map(scan_one, sorted(CAND.glob("*.parquet"))):
            print(f"{stem}: {n:,} 件(未成年で外す {bl:,})" if n >= 0 else f"{stem}: 済み", flush=True)


def rows():
    for f in sorted(OUT.glob("*.jsonl")):
        for l in f.open(encoding="utf-8"):
            yield json.loads(l)


def show(k: int = 10):
    rs = list(rows())
    hosts = collections.Counter(r["url"].split("/")[2] for r in rs)
    print(f"合計 {len(rs):,} 件、{sum(len(r['text']) for r in rs) / 1e6:.0f}M 文字。多いサイト: {hosts.most_common(10)}")
    for r in random.Random(0).sample(rs, min(k, len(rs))):
        print(f"\n■ {r['url']}(品質 {r['quality']:.2f})\n  {r['text'][:200]}")


def export(per_host: int = 300):
    """同じサイトは 300 件まで(1つのサイトの書き方に偏らないように)。本文が同じものは1つに"""
    from prep_text import clean, write
    seen, per = set(), collections.Counter()

    def docs():
        for r in rows():
            h = r["url"].split("/")[2]
            key = hash(r["text"][:500])
            if key in seen or per[h] >= per_host or REAL_PERSON_RE.search(r["text"][:3000]) or is_blocked(r["text"]):
                continue
            seen.add(key)
            per[h] += 1
            yield clean(r["text"])

    write("web-nsfw", docs())


if __name__ == "__main__":
    {"scan": scan, "show": show, "export": export}[sys.argv[1]]()
