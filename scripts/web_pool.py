"""FineWeb-2 日本語のシャードを、ワーカーのプールでダウンロード → 点付け → 候補の抜き出しまで流す。

  python scripts/web_pool.py --shards 40 --workers 8              # 元のシャードは残す
  python scripts/web_pool.py --shards 40 --workers 8 --delete-raw # 候補を書いたら元のシャードを消す
                                                                   # (採点に使った最初の3つは消さない)

出力: data/web/cand/<シャード名>.parquet
  id, url, author, text, chars, lines, emoji, genre, quality, dialog, narrative, expressive, casual, polite
  足切りはゆるめ(最後に web_select.py select_cand で全体を見て選ぶ)。
途中で止めても、候補ができているシャードは飛ばす。
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).parent))

REPO = "HuggingFaceFW/fineweb-2"
PREFIX = "data/jpn_Jpan/train/"
RAW = ROOT / "data" / "raw" / "fineweb2-jpn"
CAND = Path(r"E:\jp-chat-1b-web\cand")
KEEP_RAW = {"000_00000", "000_00001", "000_00002"}  # 採点に使ったシャード

# ゆるめの足切り
MIN_QUALITY = 2.8
MIN_STYLE = 2.0
MIN_CHARS = 200

_models = None


def _init():
    global _models
    import joblib
    from web_select import CLF
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    _models = joblib.load(CLF)


def process(fname: str, delete_raw: bool) -> str:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from web_select import GENRE_JA, MAX_CHARS, NUM, author_key, emoji_bin, lines_bin, vectorizer

    stem = Path(fname).stem
    out = CAND / f"{stem}.parquet"
    if out.exists():
        return f"{stem}: 済み"
    t0 = time.time()
    path = Path(hf_hub_download(REPO, fname, repo_type="dataset", local_dir=RAW))
    t1 = time.time()
    vec = vectorizer()
    bad = {GENRE_JA.index("広告・商品"), GENRE_JA.index("一覧・定型")}
    cols = {k: [] for k in ["id", "url", "author", "text", "chars", "lines", "emoji", "genre", *NUM]}
    pf = pq.ParquetFile(path)
    n_all = 0
    for rg in range(pf.num_row_groups):
        rows = pf.read_row_group(rg, columns=["id", "url", "text"]).to_pylist()
        n_all += len(rows)
        X = vec.transform([r["text"][:MAX_CHARS] for r in rows])
        pred = {k: _models[k].predict(X) for k in NUM}
        g = _models["genre"].predict(X)
        for i, r in enumerate(rows):
            style = (pred["dialog"][i] + pred["narrative"][i] + pred["expressive"][i]) / 3
            if (pred["quality"][i] < MIN_QUALITY or style < MIN_STYLE or int(g[i]) in bad
                    or len(r["text"]) < MIN_CHARS):
                continue
            cols["id"].append(r["id"])
            cols["url"].append(r["url"])
            cols["author"].append(author_key(r["url"]))
            cols["text"].append(r["text"])
            cols["chars"].append(len(r["text"]))
            cols["lines"].append(lines_bin(r["text"]))
            cols["emoji"].append(emoji_bin(r["text"]))
            cols["genre"].append(int(g[i]))
            for k in NUM:
                cols[k].append(float(pred[k][i]))
    CAND.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    pq.write_table(pa.table(cols), tmp, compression="zstd")
    tmp.replace(out)
    kept = len(cols["id"])
    chars = sum(cols["chars"])
    if delete_raw and stem not in KEEP_RAW:
        path.unlink()
    return (f"{stem}: {n_all:,} 文書 → 候補 {kept:,}({kept / max(1, n_all):.1%}、{chars / 1e6:,.0f}M 文字)"
            f"  ダウンロード {t1 - t0:.0f}秒 / 点付け {time.time() - t1:.0f}秒")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shards", type=int, default=40, help="先頭から何シャード処理するか")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--delete-raw", action="store_true")
    a = p.parse_args()
    from huggingface_hub import HfApi
    files = sorted(s.rfilename for s in HfApi().dataset_info(REPO, files_metadata=False).siblings
                   if s.rfilename.startswith(PREFIX) and s.rfilename.endswith(".parquet"))[: a.shards]
    todo = [f for f in files if not (CAND / f"{Path(f).stem}.parquet").exists()]
    print(f"対象 {len(files)} シャード、残り {len(todo)}、ワーカー {a.workers}、元を消す: {a.delete_raw}", flush=True)
    with ProcessPoolExecutor(a.workers, initializer=_init) as ex:
        futs = {ex.submit(process, f, a.delete_raw): f for f in todo}
        for fu in as_completed(futs):
            try:
                print(fu.result(), flush=True)
            except Exception as e:  # 1シャードの失敗で全体を止めない(次に起動したとき再挑戦)
                print(f"{Path(futs[fu]).stem}: 失敗 {type(e).__name__} {str(e)[:200]}", flush=True)
    n = len(list(CAND.glob("*.parquet")))
    print(f"候補のあるシャード: {n}", flush=True)


if __name__ == "__main__":
    main()
