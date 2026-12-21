"""プールが集めた候補(E:\\jp-chat-1b-web\\cand、100シャード)から、学習に使う Web の文章を最終的に選ぶ。

  python scripts/web_final.py meta              # 点数だけを集める(本文は読まない)→ E:\\jp-chat-1b-web\\meta.npz
  python scripts/web_final.py stats             # 点数の分布を見る
  python scripts/web_final.py select [目標文字数] # 足切り・書き手ごとの上限・文体の枠 → selected.npz
  python scripts/web_final.py spill             # 選んだ本文を書き手のハッシュで64個に振り分ける(並列)
  python scripts/web_final.py group             # 振り分けごとに重複を除き、書き手ごとにまとめて data/text/web へ

選び方:
  1. 足切り: 品質と「会話・語り・表現」の点、広告・一覧のジャンルは除く
  2. 1人の書き手(サイト)から取る量に上限を設ける(大きなサイトが埋め尽くさないように)
  3. (くだけ具合 × ジャンル)の枠ごとに、目標の量を水位のように配る。
     小さい枠(珍しい文体)は全部残り、大きい枠だけが点の高い順に削られる
重複: FineWeb-2 は言語ごとに MinHash で重複除去済み。ここでは本文の完全一致と、同じ行の繰り返しが多い文章を除く。
"""
from __future__ import annotations

import hashlib
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).parent))
from web_select import GENRE_JA, tags  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
BASE = Path(r"E:\jp-chat-1b-web")
CAND = BASE / "cand"
META = BASE / "meta.npz"
SEL = BASE / "selected.npz"
SPILL = BASE / "spill"
N_BUCKETS = 64
NUM = ["quality", "dialog", "narrative", "expressive", "casual", "polite"]
BAD_GENRES = [GENRE_JA.index("広告・商品"), GENRE_JA.index("一覧・定型")]

MIN_QUALITY = 3.4
MIN_STYLE = 2.3
AUTHOR_CAP = 400_000      # 1人の書き手から取る文字数の上限
TARGET_CHARS = 30e9       # 約135億トークン(2.2文字/トークン)。2026-12-11 に 175 シャードで選び直し(前は 11e9)


def shards():
    return sorted(CAND.glob("*.parquet"))


def author_hash(a) -> np.ndarray:
    import pandas as pd
    return pd.util.hash_array(np.asarray(a, dtype=object)).astype(np.uint64)


# ---------------------------------------------------------------- 1. 点数を集める

def meta():
    cols = {k: [] for k in NUM + ["chars", "lines", "emoji", "genre", "shard", "row", "author"]}
    for si, p in enumerate(shards()):
        t = pq.read_table(p, columns=NUM + ["chars", "lines", "emoji", "genre", "author"])
        n = t.num_rows
        for k in NUM:
            cols[k].append(t[k].to_numpy().astype(np.float16))
        cols["chars"].append(t["chars"].to_numpy().astype(np.int32))
        for k in ("lines", "emoji", "genre"):
            cols[k].append(t[k].to_numpy().astype(np.int8))
        cols["shard"].append(np.full(n, si, np.int16))
        cols["row"].append(np.arange(n, dtype=np.int32))
        cols["author"].append(author_hash(t["author"].to_pylist()))
        print(f"\r{si + 1}/100 {p.stem}", end="", flush=True)
    np.savez(META, **{k: np.concatenate(v) for k, v in cols.items()})
    print(f"\n→ {META}")


def load():
    return dict(np.load(META))


def style_of(m):
    return (m["dialog"].astype(np.float32) + m["narrative"] + m["expressive"]) / 3


# ---------------------------------------------------------------- 2. 分布

def stats():
    m = load()
    n, chars = len(m["chars"]), m["chars"].astype(np.int64)
    q, s = m["quality"].astype(np.float32), style_of(m)
    print(f"候補 {n:,} 文書、{chars.sum() / 1e9:.1f}G 文字")
    print("品質の足切り × 文体の足切り → 残る文字数(G)")
    print("        " + "".join(f"s≥{x:<5}" for x in (2.0, 2.3, 2.6, 2.9)))
    for qq in (2.8, 3.0, 3.2, 3.4, 3.6):
        row = [chars[(q >= qq) & (s >= ss)].sum() / 1e9 for ss in (2.0, 2.3, 2.6, 2.9)]
        print(f"q≥{qq:<4} " + "".join(f"{x:7.1f}" for x in row))
    ok = (q >= MIN_QUALITY) & (s >= MIN_STYLE) & ~np.isin(m["genre"], BAD_GENRES)
    print(f"\n足切り後(q≥{MIN_QUALITY}, s≥{MIN_STYLE}, 広告・一覧を除く): {chars[ok].sum() / 1e9:.1f}G 文字")
    for g in range(len(GENRE_JA)):
        k = ok & (m["genre"] == g)
        print(f"  {GENRE_JA[g]:10s} {k.sum():>11,} 文書 {chars[k].sum() / 1e9:6.2f}G")
    a, inv, cnt = np.unique(m["author"][ok], return_inverse=True, return_counts=True)
    per = np.bincount(inv, weights=chars[ok])
    top = np.sort(per)[::-1]
    print(f"  書き手 {len(a):,}、上位100の書き手で {top[:100].sum() / per.sum():.1%}、"
          f"上限 {AUTHOR_CAP:,} 文字を超える書き手 {int((per > AUTHOR_CAP).sum()):,}")


# ---------------------------------------------------------------- 3. 選ぶ

def bin_(x, n, top):
    return np.clip(np.rint(x.astype(np.float32) / top * (n - 1)), 0, n - 1).astype(np.int64)


def bucket_of(m, idx):
    """文体タグと同じ区切り方: くだけ具合 5段 × 丁寧さ 3段 × 会話の多さ 4段 = 60 枠"""
    return (bin_(m["casual"][idx], 5, 4) * 3 + bin_(m["polite"][idx], 3, 2)) * 4 + bin_(m["dialog"][idx], 4, 5)


def waterfill(sizes: np.ndarray, target: float) -> float:
    """各枠に min(大きさ, 水位) を配り、合計が target になる水位を求める"""
    lo, hi = 0.0, float(sizes.max())
    if sizes.sum() <= target:
        return hi
    for _ in range(60):
        mid = (lo + hi) / 2
        if np.minimum(sizes, mid).sum() < target:
            lo = mid
        else:
            hi = mid
    return hi


def select(target: float = TARGET_CHARS, seed: int = 0):
    m = load()
    chars = m["chars"].astype(np.int64)
    q, s = m["quality"].astype(np.float32), style_of(m)
    score = q + s  # 枠の中で残す順
    ok = (q >= MIN_QUALITY) & (s >= MIN_STYLE) & ~np.isin(m["genre"], BAD_GENRES) & (chars >= 200)
    idx = np.nonzero(ok)[0]
    print(f"足切り後 {len(idx):,} 文書、{chars[idx].sum() / 1e9:.2f}G 文字")

    # 書き手ごとの上限: 点の高い順に、上限の文字数まで
    order = idx[np.lexsort((-score[idx], m["author"][idx]))]
    a = m["author"][order]
    start = np.r_[0, np.nonzero(a[1:] != a[:-1])[0] + 1]
    cum = np.cumsum(chars[order])
    base = np.repeat(cum[start] - chars[order][start], np.diff(np.r_[start, len(order)]))
    idx = order[(cum - base) <= AUTHOR_CAP]
    print(f"書き手ごとの上限後 {len(idx):,} 文書、{chars[idx].sum() / 1e9:.2f}G 文字")

    # 文体の枠(くだけ具合 5 × 丁寧さ 3 × 会話の多さ 4)に水位で配る。
    # ジャンルの分類器はほとんどを「日記・ブログ」と判定するので、枠には使わない
    bucket = bucket_of(m, idx)
    sizes = np.bincount(bucket, weights=chars[idx], minlength=60)
    level = waterfill(sizes, target)
    keep = np.zeros(len(idx), bool)
    for b in np.nonzero(sizes)[0]:
        k = np.nonzero(bucket == b)[0]
        k = k[np.argsort(-score[idx][k])]
        keep[k[np.cumsum(chars[idx][k]) <= level]] = True
    sel = idx[keep]
    print(f"文体の枠の後 {len(sel):,} 文書、{chars[sel].sum() / 1e9:.2f}G 文字"
          f"(約{chars[sel].sum() / 2.2 / 1e9:.1f}B トークン)、水位 {level / 1e6:.0f}M 文字")
    got = np.bincount(bucket[keep], weights=chars[sel], minlength=60)
    print("枠ごと(行: くだけ具合 0〜4 / 丁寧さ 0〜2、列: 会話の多さ 0〜3。選んだ G 文字 / 足切り後)")
    for c in range(5):
        for pl in range(3):
            cells = [f"{got[(c * 3 + pl) * 4 + d] / 1e9:5.2f}/{sizes[(c * 3 + pl) * 4 + d] / 1e9:5.2f}" for d in range(4)]
            print(f"  くだけ{c} 丁寧{pl}  " + "  ".join(cells))
    np.savez(SEL, shard=m["shard"][sel], row=m["row"][sel])
    print(f"→ {SEL}")


# ---------------------------------------------------------------- 4. 本文を振り分ける

def dup_lines_ratio(text: str) -> float:
    ls = [x.strip() for x in text.split("\n") if x.strip()]
    if len(ls) < 4:
        return 0.0
    return 1 - len(set(ls)) / len(ls)


def spill_one(args):
    si, rows = args
    from prep_text import clean
    p = shards()[si]
    pf = pq.ParquetFile(p)
    out = {b: [] for b in range(N_BUCKETS)}
    drop = 0

    def selected_rows():  # 1シャードは行グループが1つなので、少しずつ読む(丸ごとだとメモリと 2GB 制限にかかる)
        off = 0
        for batch in pf.iter_batches(batch_size=8192, columns=["author", "text"] + NUM + ["lines", "emoji", "genre"]):
            n = batch.num_rows
            k = rows[(rows >= off) & (rows < off + n)] - off
            if len(k):
                yield from batch.take(pa.array(k)).to_pylist()
            off += n

    for r in selected_rows():
        body = clean(r["text"])
        if len(body) < 200 or dup_lines_ratio(body) > 0.3:
            drop += 1
            continue
        h = int(hashlib.blake2b(r["author"].encode(), digest_size=8).hexdigest(), 16)
        out[h % N_BUCKETS].append({"author": r["author"], "text": body,
                                   "tags": tags(type("R", (), r)),
                                   "hash": hashlib.blake2b(body.encode(), digest_size=12).hexdigest()})
    for b, rs in out.items():
        if rs:
            d = SPILL / f"b{b:02d}"
            d.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.Table.from_pylist(rs), d / f"{p.stem}.parquet")
    return p.stem, len(rows), drop


def spill(procs: int = 10):
    sel = np.load(SEL)
    jobs = []
    for si in np.unique(sel["shard"]):
        done = SPILL / ".done" / f"{shards()[si].stem}"
        if not done.exists():
            jobs.append((int(si), np.sort(sel["row"][sel["shard"] == si])))
    (SPILL / ".done").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(procs) as ex:
        for i, (stem, n, drop) in enumerate(ex.map(spill_one, jobs), 1):
            (SPILL / ".done" / stem).touch()
            print(f"[{i}/{len(jobs)}] {stem}: {n:,} 文書、繰り返しの多い {drop:,} を除外", flush=True)


# ---------------------------------------------------------------- 5. 書き手ごとにまとめる

def group(group_chars: int = 6000, drop_tags: float = 0.15, seed: int = 0):
    from prep_text import write
    rng = random.Random(seed)
    seen: set[str] = set()
    stat = {"docs": 0, "dup": 0}

    def docs():
        for b in range(N_BUCKETS):
            d = SPILL / f"b{b:02d}"
            if not d.exists():
                continue
            t = pa.concat_tables([pq.read_table(p) for p in sorted(d.glob("*.parquet"))]).to_pylist()
            by_author: dict[str, list] = {}
            for r in t:
                if r["hash"] in seen:
                    stat["dup"] += 1
                    continue
                seen.add(r["hash"])
                by_author.setdefault(r["author"], []).append(r)
            groups = list(by_author.values())
            rng.shuffle(groups)
            for g in groups:
                rng.shuffle(g)
                buf, size = [], 0
                for r in g:
                    buf.append(("" if rng.random() < drop_tags else r["tags"]) + r["text"])
                    size += len(r["text"])
                    stat["docs"] += 1
                    if size >= group_chars:
                        yield "<|next_doc|>".join(buf)
                        buf, size = [], 0
                if buf:
                    yield "<|next_doc|>".join(buf)
            print(f"  振り分け {b + 1}/{N_BUCKETS}: 文章 {stat['docs']:,}、完全一致の重複 {stat['dup']:,}", flush=True)

    write("web-v2", docs())  # 前の web(100 シャードから 11e9 文字)は残す


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "meta":
        meta()
    elif cmd == "stats":
        stats()
    elif cmd == "select":
        select(float(sys.argv[2]) if len(sys.argv) > 2 else TARGET_CHARS)
    elif cmd == "spill":
        spill()
    elif cmd == "group":
        group()
