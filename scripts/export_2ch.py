"""2ch.sc のやりとり(forum_2ch.py の出力と select_2ch.py の点)から、学習用のテキストを書き出す(2026-12-10)。

  python scripts/export_2ch.py stats    # 選ぶ量だけ見る
  python scripts/export_2ch.py export   # data/text/2ch へ(実体は E:/jp-chat-1b-data/text/2ch)

選び方
  - 3発言以上: quality 2.0 以上 / 1往復(2発言): quality 2.5 以上
  - 指紋(fp)が同じものは最初の1つだけ
  - 悪口の印(rude)は残して、文書の先頭に <|char_dokuzetsu|>(毒舌)を付ける
書き方
  - 1つのやりとりは「【スレタイ】」のあと、発言を A: / B: で交互に(発言のあいだは空行)
  - 先頭に文体タグ(Web と同じ。genre は chat)。15% はタグを省く
  - 同じ板で続くやりとりを <|next_doc|> でつないで1文書に(最大 4,000 文字)。短い1往復が多いので
  - 「Rock54: Caution(BBR-MD5…」のような板のシステムの行は消す
"""
from __future__ import annotations

import io
import json
import random
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

DIALOG = Path("E:/jp-chat-1b-data/2ch_dialog")
SCORES = Path("E:/jp-chat-1b-data/2ch_scores")
Q_MULTI, Q_PAIR = 2.0, 2.5
GROUP_CHARS = 4000
DROP_TAGS = 0.15
SYSTEM_LINE = re.compile(r"^.*(Rock54: Caution|BBR-MD5).*$\n?", re.M)
COLS = ["casual", "polite", "dialog", "narrative", "expressive"]


def select():
    """板のファイルごとに、選んだ行番号を返す {ファイル名: 行番号の配列}。
    メモリを食わないように、ファイルごとに必要な列だけを読み、重複は指紋の配列だけで調べる"""
    import pyarrow.parquet as pq
    fs = sorted(SCORES.glob("*.parquet"))
    lines, fps, fidx, multi = [], [], [], 0
    for i, f in enumerate(fs):
        t = pq.read_table(f, columns=["line", "n_turns", "quality", "fp"])
        n = t["n_turns"].to_numpy()
        q = t["quality"].to_numpy().astype(np.float32)
        keep = ((n >= 3) & (q >= Q_MULTI)) | ((n == 2) & (q >= Q_PAIR))
        lines.append(t["line"].to_numpy()[keep].astype(np.int32))
        fps.append(t["fp"].to_numpy()[keep].astype(np.uint64))
        fidx.append(np.full(int(keep.sum()), i, np.int16))
        multi += int((n[keep] >= 3).sum())
    lines, fps, fidx = np.concatenate(lines), np.concatenate(fps), np.concatenate(fidx)
    _, first = np.unique(fps, return_index=True)  # 同じ指紋は最初(ファイル順・行順で先)の1つだけ
    first.sort()
    print(f"選んだやりとり {len(first):,}(重複を除く前 {len(fps):,}、3発言以上 {multi:,})", flush=True)
    lines, fidx = lines[first], fidx[first]
    return {fs[i].stem: lines[fidx == i] for i in range(len(fs)) if (fidx == i).any()}


def tags(r, rude, rng) -> str:
    """r: COLS の順の点"""
    if rng.random() < DROP_TAGS:
        return ""
    r = dict(zip(COLS, r))

    def b(x, n, top):
        return int(np.clip(round(float(x) / top * (n - 1)), 0, n - 1))
    t = (f"<|casual_{b(r['casual'], 5, 4)}|><|polite_{b(r['polite'], 3, 2)}|><|dialog_{b(r['dialog'], 4, 5)}|>"
         f"<|narrative_{b(r['narrative'], 4, 5)}|><|expressive_{b(r['expressive'], 4, 5)}|><|genre_chat|>")
    return t + ("<|char_dokuzetsu|>" if rude else "")


def one_file(args):
    """1つの板のファイルから、選んだ行を文書にする(文書の文字列のリスト)"""
    import zstandard
    from prep_text import clean
    import pyarrow.parquet as pq
    name, lines = args
    t = pq.read_table(SCORES / f"{name}.parquet", columns=["line", "rude"] + COLS)
    pos = np.searchsorted(t["line"].to_numpy(), lines)  # 点のファイルは行番号の順
    vals = np.stack([t[c].to_numpy()[pos].astype(np.float32) for c in COLS], 1)
    rude = t["rude"].to_numpy()[pos]
    rows = {int(ln): k for k, ln in enumerate(lines)}
    rng = random.Random(name)
    docs, buf, size, last_title = [], [], 0, None
    with (DIALOG / f"{name}.jsonl.zst").open("rb") as fi:
        for i, l in enumerate(io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fi), encoding="utf-8")):
            k = rows.get(i)
            if k is None:
                continue
            rec = json.loads(l)
            turns = [clean(SYSTEM_LINE.sub("", t)).strip() for t in rec["turns"]]
            turns = [t for t in turns if t]
            if len(turns) < 2:
                continue
            title = clean(rec.get("title") or "")
            if buf and size > GROUP_CHARS:
                docs.append("<|next_doc|>".join(buf))
                buf, size = [], 0
            head = [f"【{title}】"] if title and (not buf or title != last_title) else []
            last_title = title
            body = "\n\n".join(head + [f"{'AB'[j % 2]}: {t}" for j, t in enumerate(turns)])
            s = tags(vals[k], bool(rude[k]), rng) + body
            buf.append(s)
            size += len(s)
    if buf:
        docs.append("<|next_doc|>".join(buf))
    return docs


def main():
    cmd = sys.argv[1]
    jobs = sorted(select().items())
    if cmd == "stats":
        return
    from prep_text import write

    def gen():
        with ProcessPoolExecutor(6) as ex:
            for k, docs in enumerate(ex.map(one_file, jobs, chunksize=1)):
                yield from docs
                if k % 50 == 0:
                    print(f"  {k + 1}/{len(jobs)} 板", flush=True)
    write("2ch", gen())


if __name__ == "__main__":
    main()
