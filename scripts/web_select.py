"""FineWeb-2 から、会話・語り口・表現の豊かな文章を選び、書き手ごとにまとめて文体タグを付ける。

  python scripts/web_select.py train              # Gemma の採点(data/label/fw_labels.jsonl)で分類器を作る
  python scripts/web_select.py score [シャード…]  # 全文書に点数を付ける → data/web/scores/<シャード名>.parquet
  python scripts/web_select.py select             # 文体ごとに枠を設けて選ぶ → data/web/selected.parquet
  python scripts/web_select.py export             # 書き手ごとにまとめて data/text/web/part-*.txt へ

書き出しの形(1つの <s>…</s> に同じ書き手の文章を最大数本):
  <s><|casual_3|><|polite_1|>…<|genre_diary|>本文1<|next_doc|><|casual_2|>…本文2</s>
  タグは 15% の文章で省く(タグなしでも書けるように)。
"""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path
from urllib.parse import urlparse

import joblib
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).parent))
from tokenizer_jpchat import STYLE_GENRES  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SHARD_DIR = ROOT / "data" / "raw" / "fineweb2-jpn" / "data" / "jpn_Jpan" / "train"
LABELS = ROOT / "data" / "label" / "fw_labels.jsonl"
CLF = ROOT / "data" / "label" / "clf.joblib"
WEB = ROOT / "data" / "web"
OUT_TEXT = ROOT / "data" / "text" / "web"

NUM = ["quality", "dialog", "narrative", "expressive", "casual", "polite"]
GENRE_JA = ["日記・ブログ", "会話・掲示板", "小説・物語", "解説・ハウツー", "ニュース・報道", "広告・商品", "一覧・定型", "その他"]
GENRE_EN = dict(zip(GENRE_JA, STYLE_GENRES))
MAX_CHARS = 3000  # 分類器に見せる長さ

# ---------------------------------------------------------------- 規則で数える特徴

EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF☀-➿]")
KAOMOJI_RE = re.compile(r"[（(][^（）()\n]{0,10}[ω´｀∀▽ﾟ◕‿＾\^≧≦ಠ][^（）()\n]{0,10}[)）]")
PATH_AUTHOR_HOSTS = {"ameblo.jp", "note.com", "blog.goo.ne.jp", "blog.livedoor.jp", "plaza.rakuten.co.jp",
                     "d.hatena.ne.jp", "yaplog.jp", "blogs.yahoo.co.jp", "ncode.syosetu.com", "estar.jp"}


def author_key(url: str) -> str:
    """同じ書き手とみなす単位。ブログは多くがサブドメインで書き手が分かれる"""
    u = urlparse(url)
    host = u.netloc.lower().split(":")[0]
    if host.startswith("www."):
        host = host[4:]
    path = [p for p in u.path.split("/") if p]
    if host in PATH_AUTHOR_HOSTS and path:
        return f"{host}/{path[0]}"
    return host


def lines_bin(text: str) -> int:
    per100 = text.count("\n") / max(1, len(text)) * 100
    return 0 if per100 < 1.5 else 1 if per100 < 4 else 2


def emoji_bin(text: str) -> int:
    return int(bool(EMOJI_RE.search(text) or KAOMOJI_RE.search(text)))


# ---------------------------------------------------------------- 分類器

def vectorizer():
    from sklearn.feature_extraction.text import HashingVectorizer
    return HashingVectorizer(analyzer="char", ngram_range=(1, 3), n_features=2 ** 21,
                             alternate_sign=False, norm="l2")


class LinearClf:
    """係数(npz)だけで予測する。scikit-learn のバージョンに左右されない(ワーカーはこちらを使う)"""

    def __init__(self, path):
        d = np.load(path)
        self.W, self.b, self.G, self.gb, self.classes = d["W"], d["b"], d["G"], d["gb"], d["classes"]

    def predict(self, X) -> tuple[dict, np.ndarray]:
        P = np.asarray(X @ self.W) + self.b
        g = self.classes[np.asarray(X @ self.G + self.gb).argmax(1)]
        return {k: P[:, i] for i, k in enumerate(NUM)}, g


def export_npz(models, path):
    np.savez(path, W=np.stack([models[k].coef_.astype(np.float32) for k in NUM], axis=1),
             b=np.array([models[k].intercept_ for k in NUM], dtype=np.float32),
             G=models["genre"].coef_.astype(np.float32).T, gb=models["genre"].intercept_.astype(np.float32),
             classes=models["genre"].classes_.astype(np.int64))


def label_texts() -> tuple[list[dict], list[str]]:
    labels = [json.loads(l) for l in LABELS.open(encoding="utf-8")]
    want = {r["id"]: i for i, r in enumerate(labels)}
    texts: list[str | None] = [None] * len(labels)
    for s in sorted(SHARD_DIR.glob("*.parquet")):
        pf = pq.ParquetFile(s)
        for rg in range(pf.num_row_groups):
            ids = pf.read_row_group(rg, columns=["id"]).column(0).to_pylist()
            hit = [k for k, x in enumerate(ids) if x in want]
            if hit:
                t = pf.read_row_group(rg, columns=["id", "text"]).to_pylist()
                for k in hit:
                    texts[want[t[k]["id"]]] = t[k]["text"]
    keep = [i for i, t in enumerate(texts) if t is not None]
    return [labels[i] for i in keep], [texts[i][:MAX_CHARS] for i in keep]


def train():
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.model_selection import cross_val_predict
    labels, texts = label_texts()
    print(f"採点済みの文書 {len(labels)}")
    X = vectorizer().transform(texts)
    models = {}
    for k in NUM:
        y = np.array([r[k] for r in labels], dtype=np.float32)
        m = Ridge(alpha=1.0)
        pred = cross_val_predict(m, X, y, cv=5)
        r = np.corrcoef(pred, y)[0, 1]
        print(f"  {k:11s} 平均 {y.mean():.2f}  分類器と Gemma の相関 {r:.3f}")
        models[k] = m.fit(X, y)
    yg = np.array([GENRE_JA.index(r["genre"]) for r in labels])
    mg = LogisticRegression(max_iter=3000, C=4.0)
    pg = cross_val_predict(mg, X, yg, cv=5)
    print(f"  genre       正解率 {(pg == yg).mean():.3f}  分布 " +
          " ".join(f"{GENRE_JA[g]}:{(yg == g).mean():.0%}" for g in range(len(GENRE_JA))))
    models["genre"] = mg.fit(X, yg)
    joblib.dump(models, CLF)
    export_npz(models, CLF.with_suffix(".npz"))
    print(f"保存: {CLF}(係数だけの版 {CLF.with_suffix('.npz')} も)")


# ---------------------------------------------------------------- 点数付け

def score(shards: list[Path]):
    models = joblib.load(CLF)
    vec = vectorizer()
    (WEB / "scores").mkdir(parents=True, exist_ok=True)
    for s in shards:
        out = WEB / "scores" / (s.stem + ".parquet")
        if out.exists():
            print(f"済み: {out.name}")
            continue
        pf = pq.ParquetFile(s)
        cols = {k: [] for k in ["id", "url", "author", "chars", "rg", "row", "lines", "emoji", "genre", *NUM]}
        for rg in range(pf.num_row_groups):
            rows = pf.read_row_group(rg, columns=["id", "url", "text"]).to_pylist()
            X = vec.transform([r["text"][:MAX_CHARS] for r in rows])
            preds = {k: models[k].predict(X) for k in NUM}
            g = models["genre"].predict(X)
            for i, r in enumerate(rows):
                cols["id"].append(r["id"])
                cols["url"].append(r["url"])
                cols["author"].append(author_key(r["url"]))
                cols["chars"].append(len(r["text"]))
                cols["rg"].append(rg)
                cols["row"].append(i)
                cols["lines"].append(lines_bin(r["text"]))
                cols["emoji"].append(emoji_bin(r["text"]))
                cols["genre"].append(int(g[i]))
                for k in NUM:
                    cols[k].append(float(preds[k][i]))
            print(f"\r{s.name}: 行グループ {rg + 1}/{pf.num_row_groups}", end="", flush=True)
        pq.write_table(pa.table(cols), out.with_suffix(".tmp"))
        out.with_suffix(".tmp").replace(out)
        print(f"\n保存: {out}")


# ---------------------------------------------------------------- 選ぶ

def select(min_quality: float = 3.0, min_style: float = 2.2, cap: float = 0.08):
    """品質と「会話・語り・表現」の点で足切りし、(くだけ具合 × ジャンル)の枠ごとに上限 cap を設ける。
    上限を超えた枠は点の高い順に残す。珍しい文体の枠は全部残る。"""
    import pyarrow.compute as pc  # noqa: F401
    t = pa.concat_tables([pq.read_table(p) for p in sorted((WEB / "scores").glob("*.parquet"))]).to_pandas()
    t["shard"] = t["id"].map(lambda _: None)
    style = (t["dialog"] + t["narrative"] + t["expressive"]) / 3
    t["style"] = style
    bad = t["genre"].isin([GENRE_JA.index("広告・商品"), GENRE_JA.index("一覧・定型")])
    cand = t[(t["quality"] >= min_quality) & (style >= min_style) & ~bad & (t["chars"] >= 200)].copy()
    cand["bucket"] = cand["casual"].round().clip(0, 4).astype(int).astype(str) + "/" + cand["genre"].astype(str)
    total = len(cand)
    limit = int(cap * total)
    cand["rank"] = cand.groupby("bucket")["style"].rank(ascending=False, method="first")
    sel = cand[cand["rank"] <= limit]
    print(f"全文書 {len(t):,} → 足切り後 {total:,} → 枠の上限後 {len(sel):,}  "
          f"(文字 {sel['chars'].sum() / 1e6:,.0f}M、全体の {sel['chars'].sum() / t['chars'].sum():.1%})")
    for b, n in sel["bucket"].value_counts().head(20).items():
        c, g = b.split("/")
        print(f"  くだけ{c} {GENRE_JA[int(g)]:8s} {n:7,d}")
    sel.drop(columns=["shard"]).to_parquet(WEB / "selected.parquet")


# ---------------------------------------------------------------- 書き出し

def tags(r) -> str:
    def b(x, n, top):  # 0..top の予測値を n 段階に
        return int(np.clip(round(x / top * (n - 1)), 0, n - 1))
    return (f"<|casual_{b(r.casual, 5, 4)}|><|polite_{b(r.polite, 3, 2)}|><|dialog_{b(r.dialog, 4, 5)}|>"
            f"<|narrative_{b(r.narrative, 4, 5)}|><|expressive_{b(r.expressive, 4, 5)}|>"
            f"<|lines_{r.lines}|><|emoji_{r.emoji}|><|genre_{STYLE_GENRES[r.genre]}|>")


def export(group_chars: int = 6000, drop_tags: float = 0.15, seed: int = 0):
    import pandas as pd
    sys.path.insert(0, str(Path(__file__).parent))
    from prep_text import clean, write
    sel = pd.read_parquet(WEB / "selected.parquet")
    rng = random.Random(seed)
    # 本文を読む(シャードごと、行グループごと)
    by_id = {}
    for s in sorted(SHARD_DIR.glob("*.parquet")):
        sc = WEB / "scores" / (s.stem + ".parquet")
        if not sc.exists():
            continue
        ids = set(pq.read_table(sc, columns=["id"]).column(0).to_pylist()) & set(sel["id"])
        pf = pq.ParquetFile(s)
        for rg in range(pf.num_row_groups):
            for r in pf.read_row_group(rg, columns=["id", "text"]).to_pylist():
                if r["id"] in ids:
                    by_id[r["id"]] = clean(r["text"])

    def docs():
        groups = list(sel.groupby("author"))
        rng.shuffle(groups)
        for _, g in groups:
            g = g.sample(frac=1.0, random_state=rng.randrange(1 << 30))
            buf, size = [], 0
            for r in g.itertuples():
                body = by_id.get(r.id)
                if not body:
                    continue
                piece = ("" if rng.random() < drop_tags else tags(r)) + body
                buf.append(piece)
                size += len(body)
                if size >= group_chars:
                    yield "<|next_doc|>".join(buf)
                    buf, size = [], 0
            if buf:
                yield "<|next_doc|>".join(buf)

    write("web", docs())


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "train":
        train()
    elif cmd == "score":
        names = sys.argv[2:]
        shards = sorted(SHARD_DIR.glob("*.parquet"))
        score([s for s in shards if not names or s.stem in names])
    elif cmd == "select":
        select()
    elif cmd == "export":
        export()
