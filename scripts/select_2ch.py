"""2ch.sc のやりとり(scripts/forum_2ch.py の出力)に点を付けて、質の高いものを選ぶ。

  python scripts/select_2ch.py score     # 全ファイルに点 → E:/jp-chat-1b-data/2ch_scores/<ファイル>.parquet(済みは飛ばす)
  python scripts/select_2ch.py stats     # 点の分布と、選び方ごとの量
  python scripts/select_2ch.py show [条件]  # 例を見る(例: "n_turns==2 and quality>=3")

点: Web の選別に使った分類器(data/label/clf.npz。Gemma の採点を真似るよう学習した文字 n-gram の線形モデル)を
やりとり全体(発言を改行でつないだもの)にかける。quality / dialog / expressive / casual / polite と、ジャンル。
ほかに、発言数・文字数・一番短い発言の長さ・悪口の印・重複を見るための指紋(正規化した本文のハッシュ)を持つ。
GPU が空いたら、2ch 用に Gemma で採点したデータで分類器を作り直す(今の分類器は Web の文章で学習したもの)。
"""
from __future__ import annotations

import io
import json
import re
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).parent))

ROOT = Path(__file__).resolve().parent.parent
DIALOG = Path("E:/jp-chat-1b-data/2ch_dialog")
SCORES = Path("E:/jp-chat-1b-data/2ch_scores")
CLF = ROOT / "data" / "label" / "clf.npz"
NORM_RE = re.compile(r"[\s　、。!?！？・…ー〜wWｗ笑]+")
BATCH = 20000


def fingerprint(turns: list[str]) -> int:
    """重複を見るための指紋。空白・句読点・草(w)などを除いた本文のハッシュ"""
    return zlib.crc32(NORM_RE.sub("", "".join(turns)).encode("utf-8")) | (len(turns) << 32)


def score_one(path: Path):
    import zstandard
    from web_select import NUM, LinearClf, vectorizer
    dst = SCORES / path.name.replace(".jsonl.zst", ".parquet")
    if dst.exists():
        return path.name, -1
    clf, vec = LinearClf(CLF), vectorizer()
    cols: dict[str, list] = {k: [] for k in ["line", "board", "n_turns", "chars", "min_turn", "rude", "fp"]}
    preds: dict[str, list] = {k: [] for k in [*NUM, "genre"]}
    texts: list[str] = []

    def flush():
        if not texts:
            return
        p, g = clf.predict(vec.transform(texts))
        for k in NUM:
            preds[k].append(p[k].astype(np.float16))
        preds["genre"].append(g.astype(np.int8))
        texts.clear()

    with path.open("rb") as fi:
        for i, l in enumerate(io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fi), encoding="utf-8")):
            r = json.loads(l)
            t = r["turns"]
            cols["line"].append(i)
            cols["board"].append(r["board"])
            cols["n_turns"].append(len(t))
            cols["chars"].append(sum(map(len, t)))
            cols["min_turn"].append(min(map(len, t)))
            cols["rude"].append(bool(r.get("rude")))
            cols["fp"].append(fingerprint(t))
            texts.append("\n".join(t)[:3000])
            if len(texts) >= BATCH:
                flush()
    flush()
    tab = pa.table({**cols, **{k: np.concatenate(v) if v else np.array([]) for k, v in preds.items()}})
    tmp = dst.with_suffix(".tmp")
    pq.write_table(tab, tmp)
    tmp.replace(dst)
    return path.name, len(tab)


def _low():
    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)


def score():
    SCORES.mkdir(parents=True, exist_ok=True)
    paths = sorted(DIALOG.glob("*.jsonl.zst"))
    with ProcessPoolExecutor(4, initializer=_low) as ex:
        for name, n in ex.map(score_one, paths):
            if n >= 0:
                print(f"{name}: {n:,} 件", flush=True)


def load(cols=None):
    """cols を指定すると、その列だけを読む(全部で1億件を超えるので、集計は必要な列だけで)"""
    import pandas as pd
    fs = sorted(SCORES.glob("*.parquet"))
    parts = []
    for f in fs:
        t = pq.read_table(f, columns=cols).to_pandas()
        for c in t.columns:
            if t[c].dtype == np.float16:
                t[c] = t[c].astype(np.float32)
        parts.append(t.assign(file=f.stem) if cols is None else t)
    return pd.concat(parts, ignore_index=True)


def stats():
    d = load(["n_turns", "chars", "rude", "fp", "quality"])
    _, first = np.unique(d["fp"].to_numpy(), return_index=True)
    keep = np.zeros(len(d), bool)
    keep[first] = True
    d = d.drop(columns="fp")
    tok = lambda x: x["chars"].sum() / 2.28 / 1e9  # noqa: E731 (Sarashina のトークナイザーで約2.28文字/トークン)
    print(f"全部 {len(d):,} 件 {tok(d):.2f}B トークン / 重複 {1 - keep.mean():.1%} / 悪口あり {d['rude'].mean():.1%}")
    for name, q in [("3発言以上", d.n_turns.to_numpy() >= 3), ("1往復", d.n_turns.to_numpy() == 2)]:
        x = d[q & keep]
        print()
        print(f"■ {name}: {len(x):,} 件 {tok(x):.2f}B トークン")
        print("  quality の分位(10/25/50/75/90%):", np.round(np.percentile(x.quality, [10, 25, 50, 75, 90]), 2))
        for th in (2.0, 2.5, 3.0):
            y = x[x.quality >= th]
            print(f"  quality >= {th}: {len(y):,} 件 {tok(y):.2f}B トークン")


def show(cond: str = "n_turns >= 2"):
    import random
    import zstandard
    d = load().query(cond)
    for _, r in d.sample(min(6, len(d)), random_state=0).iterrows():
        with (DIALOG / (r["file"] + ".jsonl.zst")).open("rb") as fi:
            for i, l in enumerate(io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fi), encoding="utf-8")):
                if i == r["line"]:
                    rec = json.loads(l)
                    break
        print(f"\n■ {r['board']} q={float(r['quality']):.2f} exp={float(r['expressive']):.2f} "
              f"casual={float(r['casual']):.2f} / {rec['title'][:30]}")
        for k, t in enumerate(rec["turns"]):
            print(f"  {'AB'[k % 2]}: {t[:140]}".replace("\n", " / "))


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "score":
        score()
    elif cmd == "stats":
        stats()
    elif cmd == "show":
        show(*args)
