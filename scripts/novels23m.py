"""Web 小説の大きなまとめ(OmniAICreator/Japanese-Novels-23M、承認制)から、評価の高い作品を選んで学習用にする。

  python scripts/novels23m.py meta [部分 …]     # 本文を除いた項目だけ読む → data/novels_work/meta/<部分>.parquet
  python scripts/novels23m.py plan              # 作品ごとの点と、選んだときの文字数を見る
  python scripts/novels23m.py fetch [部分 …]    # 選んだ作品の本文だけ取り出す → E:/jp-chat-1b-data/novels_sel/<部分>/*.jsonl.zst
  python scripts/novels23m.py dedup             # 部分どうし・既存データとの重複を調べる → 外す章の一覧(drop.parquet)
  python scripts/novels23m.py export [部分 …]   # 重複を外して1作品 = 1文書で data/text/novels-<部分> へ

部分: Narou_SFW(なろう)、Narou_NSFW(ノクターン/ムーンライト)、Hameln(ハーメルン、二次創作が主)、
      Kakuyomu(カクヨム、2026-12-10 ユーザー判断で使う)、pixiv(評価の項目なし。全部を候補にしてフィルターだけかける)
- 人が書いた小説で、作者の許諾のない転載。著作権法30条の4の範囲(情報解析)で学習にだけ使う
- 未成年の判定は厳しい方(nsfw_filter.is_blocked_strict)。書き出しでも prep_text.write がもう一度かける
- 実在の人物を扱う作品(アイドル・芸能人・ナマモノ・実況者など)は外す
- 1行が1つの章。作品の ID と章の番号を残すので、あとで章をつないで長い文書(長文脈の学習)にできる
"""
from __future__ import annotations

import io
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).parent))

REPO = "OmniAICreator/Japanese-Novels-23M"
WORK = Path(__file__).resolve().parent.parent / "data" / "novels_work"
SEL = Path("E:/jp-chat-1b-data/novels_sel")  # 選んだ本文(zstd)。大きいので E に置く
SUBS = ["Narou_SFW", "Narou_NSFW", "Hameln", "Kakuyomu", "pixiv"]

# 部分ごとの: 作品の ID、評価に使う項目、残す項目(本文以外)、本文
META = {
    "Narou_SFW": dict(id="ncode", cols=["ncode", "title", "global_point", "fav_novel_cnt", "all_hyoka_cnt", "length",
                                         "gensaku", "keyword", "genre", "isr15", "chapter_index"], text="main_text"),
    "Narou_NSFW": dict(id="ncode", cols=["ncode", "title", "global_point", "fav_novel_cnt", "all_hyoka_cnt", "length",
                                          "gensaku", "keyword", "nocgenre", "chapter_index"], text="main_text"),
    "Hameln": dict(id="novel_id", cols=["novel_id", "title", "original_work", "tags", "UA", "number_of_favorites",
                                         "total_lengths", "weighted_average_rating", "total_points", "chapter"],
                   text="text"),
    "Kakuyomu": dict(id="novel_url", cols=["novel_url", "title", "stars", "tags", "status_block", "chapter_index"],
                     text="text"),
    "pixiv": dict(id="url", cols=["url", "title", "is_success"], text="text"),
}

# 実在の人物を扱う作品(原作名・タグ・キーワードで見る)
REAL_RE = re.compile(r"ナマモノ|なまもの|実在の?人物|実在人物|nmmn|NMMN|実況者|歌い手|ゲーム実況|VTuber二次|"
                     r"乃木坂|欅坂|櫻坂|日向坂|AKB|SKE48|NMB48|HKT48|ジャニーズ|嵐|SixTONES|Snow ?Man|King ?& ?Prince|"
                     r"BTS|防弾少年団|K-?POP|芸能人|声優さん|アイドル本人|プロ野球選手|力士|"
                     r"ホロライブ|hololive|にじさんじ|ぶいすぽ")  # 中の人が実在する VTuber も実在人物として扱う


def files(sub: str) -> list[str]:
    from huggingface_hub import HfFileSystem
    return sorted(HfFileSystem().glob(f"datasets/{REPO}/{sub}/*.parquet"))


def read_meta_one(path: str, cols: list[str]) -> pa.Table:
    from huggingface_hub import HfFileSystem
    for attempt in range(5):
        try:
            # 本文を読まないよう小さい単位で、必要な列だけまとめて読む
            with HfFileSystem().open(path, block_size=256 << 10) as f:
                t = pq.ParquetFile(f, pre_buffer=True).read(columns=cols)
            return t.append_column("file", pa.array([path.rsplit("/", 1)[1]] * len(t)))
        except Exception as e:  # 通信の失敗はやり直す
            err = e
    raise err


def meta(subs: list[str]):
    """ファイルごとに meta/<部分>/<ファイル>.parquet に書く(途中で止まっても続きから)。最後に1つにまとめる"""
    for sub in subs or SUBS:
        dst = WORK / "meta" / f"{sub}.parquet"
        if dst.exists():
            print(sub, "済み")
            continue
        part = WORK / "meta" / sub
        part.mkdir(parents=True, exist_ok=True)
        fl = files(sub)
        cols = META[sub]["cols"]

        def one(path):
            out = part / path.rsplit("/", 1)[1]
            if not out.exists():
                pq.write_table(read_meta_one(path, cols), out)
            return out

        with ThreadPoolExecutor(8) as ex:
            for i, _ in enumerate(ex.map(one, fl), 1):
                if i % 20 == 0 or i == len(fl):
                    print(f"  {sub} {i}/{len(fl)}", flush=True)
        tabs = [pq.read_table(part / f.rsplit("/", 1)[1]) for f in fl]
        t = pa.concat_tables([x.cast(tabs[0].schema) for x in tabs])
        pq.write_table(t, dst)
        print(f"{sub}: {len(fl)} ファイル、{len(t):,} 章", flush=True)


KEEP_FRAC = 0.45          # 各部分で、点の高い作品から文字数でこの割合までを選ぶ
NOVEL_CAP = 1_500_000     # 1作品から使う文字数の上限(長い連載ばかりにならないよう、先頭の章から)
CHARS_RE = re.compile(r"([\d,]+)文字")


def novel_table(sub: str):
    """作品ごとに 1行: id、点、文字数、実在人物か"""
    import pandas as pd
    m = META[sub]
    df = pq.read_table(WORK / "meta" / f"{sub}.parquet").to_pandas()
    g = df.groupby(m["id"], sort=False)
    first = g.first()
    if sub.startswith("Narou"):
        score = first["global_point"].fillna(0)
        chars = first["length"].fillna(0)
        real = first["keyword"].fillna("").str.contains(REAL_RE) | first["gensaku"].fillna("").str.contains(REAL_RE)
    elif sub == "Hameln":
        # お気に入り数に、評価の平均(0〜10)が低い作品の減点を掛ける
        rating = first["weighted_average_rating"].fillna(0)
        score = first["number_of_favorites"].fillna(0) * (rating.clip(3, 8) - 2) / 6
        chars = first["total_lengths"].fillna(0)
        real = (first["original_work"].fillna("").str.contains(REAL_RE)
                | first["original_work"].fillna("").str.contains(r"VTuber|Vtuber|バーチャルYouTuber|YouTuber")
                | first["tags"].astype(str).str.contains(REAL_RE))
    elif sub == "Kakuyomu":
        score = first["stars"].fillna(0)
        chars = first["status_block"].astype(str).map(
            lambda s: int(CHARS_RE.search(s).group(1).replace(",", "")) if CHARS_RE.search(s) else 0)
        real = first["tags"].astype(str).str.contains(REAL_RE)
    else:  # pixiv: 評価がないので全部(1行が1作品)
        score = pd.Series(1.0, index=first.index)
        chars = pd.Series(10_000.0, index=first.index)
        real = first["title"].fillna("").str.contains(REAL_RE)
    return pd.DataFrame(dict(score=score, chars=chars.clip(upper=NOVEL_CAP), real=real, n_ch=g.size()))


def selected(sub: str):
    t = novel_table(sub)
    t = t[~t["real"]].sort_values("score", ascending=False)
    if sub == "pixiv":
        return t
    cum = t["chars"].cumsum()
    return t[cum <= cum.iloc[-1] * KEEP_FRAC]


def plan():
    tot = 0
    for sub in SUBS:
        if not (WORK / "meta" / f"{sub}.parquet").exists():
            print(sub, "項目がまだ")
            continue
        t = novel_table(sub)
        s = selected(sub)
        tot += s["chars"].sum()
        print(f"{sub:11s} 作品 {len(t):>9,}  実在人物で外す {int(t['real'].sum()):>7,}  "
              f"選ぶ {len(s):>8,} 作品 / {s['chars'].sum() / 1e9:5.2f}G 文字(全体 {t['chars'].sum() / 1e9:5.2f}G)  "
              f"点の下限 {s['score'].min():.0f}")
    print(f"合計 {tot / 1e9:.1f}G 文字 ≒ {tot / 2.28 / 1e9:.1f}B トークン")


RUBY_RE = re.compile(r"[｜|]([^｜|《》\n]{1,20})《[^《》\n]{1,30}》|(?<=[一-龠々〆ヵヶ])《[ぁ-んァ-ヶー・]{1,30}》")


def fix_text(t: str) -> str:
    from prep_text import clean
    t = clean(t)
    t = RUBY_RE.sub(lambda m: m.group(1) or "", t)
    t = re.sub(r"[ \t]+\n", "\n", t)
    return re.sub(r"\n{3,}", "\n\n", t).strip()


def fetch_one(args):
    """1ファイルを取得し、選んだ作品の章だけを残して書き出す。元のファイルは消す"""
    import zstandard
    from huggingface_hub import hf_hub_download
    from nsfw_filter import is_blocked_strict
    sub, name, ids = args
    dst = SEL / sub / (name.replace(".parquet", ".jsonl.zst"))
    if dst.exists():
        return sub, name, -1, 0, 0
    m = META[sub]
    for attempt in range(5):
        try:
            p = Path(hf_hub_download(REPO, f"{sub}/{name}", repo_type="dataset", local_dir=WORK / "dl"))
            break
        except Exception as e:
            err = e
    else:
        raise err
    n = blocked = 0
    used = {}
    tmp = dst.with_suffix(".tmp")
    cctx = zstandard.ZstdCompressor(level=6)
    with tmp.open("wb") as fo, cctx.stream_writer(fo) as w, p.open("rb") as fh:
        pf = pq.ParquetFile(fh)
        cols = [c for c in m["cols"] if c in pf.schema_arrow.names] + [m["text"]]
        for rg in range(pf.num_row_groups):
            for r in pf.read_row_group(rg, columns=cols).to_pylist():
                nid = str(r[m["id"]])
                if nid not in ids or (sub == "pixiv" and r.get("is_success") is False):
                    continue
                t = fix_text(r[m["text"]] or "")
                if len(t) < 200 or used.get(nid, 0) >= NOVEL_CAP:
                    continue
                if is_blocked_strict(t):
                    blocked += 1
                    continue
                used[nid] = used.get(nid, 0) + len(t)
                ch = r.get("chapter_index") or r.get("chapter") or 0
                rec = dict(sub=sub, id=str(nid), title=r.get("title") or "", ch=int(float(ch or 0)), text=t)
                if sub == "Narou_NSFW":
                    rec["nsfw"] = True
                w.write((json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8"))
                n += 1
    del pf
    tmp.replace(dst)
    p.unlink()  # 閉じてから消す
    return sub, name, n, sum(used.values()), blocked


def fetch(subs: list[str]):
    from concurrent.futures import ProcessPoolExecutor
    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    for sub in subs or SUBS:
        (SEL / sub).mkdir(parents=True, exist_ok=True)
        s = selected(sub)
        ids = set(s.index.astype(str))
        fdf = pq.read_table(WORK / "meta" / f"{sub}.parquet", columns=[META[sub]["id"], "file"]).to_pandas()
        todo = sorted(fdf[fdf[META[sub]["id"]].astype(str).isin(ids)]["file"].unique())
        print(f"{sub}: {len(s):,} 作品、{len(todo)} ファイル", flush=True)
        keyed = ids
        with ProcessPoolExecutor(4) as ex:
            for sb, name, n, chars, bl in ex.map(fetch_one, [(sub, f, keyed) for f in todo]):
                if n >= 0:
                    print(f"  {name}: {n:,} 章 {chars / 1e6:.1f}M 文字(未成年で外した {bl:,})", flush=True)


DEDUP_ORDER = ["Narou_NSFW", "Narou_SFW", "Kakuyomu", "Hameln", "pixiv"]  # 同じ作品は先の部分のものを残す
DEDUP_AGAINST = ["nsfw-syosetsu", "web-nsfw", "web", "web-dialog", "aozora"]  # 既存データ(dedup_lines の指紋)
NORM_RE = re.compile(r"[\s　、。,.!?！？・…‥ー〜~「」『』()（）\[\]【】]+")


def read_sel(f: Path):
    import zstandard
    with f.open("rb") as fi:
        for l in io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fi), encoding="utf-8"):
            yield json.loads(l)


def dedup():
    """重複を除く → SEL/<部分>/drop.parquet(外す章: id, ch, 理由)。本文は書き換えず、書き出しのときに外す。
    1. 部分どうし: 作品の最初の章の書き出し(正規化して 500 文字)が同じなら、DEDUP_ORDER で先の部分の作品だけ残す
    2. 既存データ: 章の行の半分以上が既存データ(DEDUP_AGAINST)にあれば外す"""
    import zlib
    import pandas as pd
    from dedup_lines import LineIndex
    idx = LineIndex(DEDUP_AGAINST)
    seen: dict[int, str] = {}  # 書き出しの指紋 → 最初に見た部分/作品
    for sub in DEDUP_ORDER:
        files_ = sorted((SEL / sub).glob("*.jsonl.zst"))
        if not files_:
            continue
        first: dict[str, tuple[int, int]] = {}  # 作品 → (一番小さい章番号, 書き出しの指紋)
        drops = []
        for f in files_:
            for r in read_sel(f):
                head = NORM_RE.sub("", r["text"])[:500]
                if len(head) >= 200 and (r["id"] not in first or r["ch"] < first[r["id"]][0]):
                    first[r["id"]] = (r["ch"], zlib.crc32(head.encode("utf-8")))
                if idx.overlap(r["text"]) >= 0.5:
                    drops.append((r["id"], r["ch"], "既存データと重複"))
        dup_novels = set()
        for nid, (_, h) in first.items():
            if h in seen and not seen[h].startswith(sub + "/"):
                dup_novels.add(nid)
            else:
                seen.setdefault(h, f"{sub}/{nid}")
        drops += [(nid, -1, "ほかの部分と同じ作品") for nid in dup_novels]  # ch=-1 は作品ごと外す
        pd.DataFrame(drops, columns=["id", "ch", "why"]).to_parquet(SEL / sub / "drop.parquet")
        print(f"{sub}: 作品 {len(first):,} のうち、ほかの部分と同じ {len(dup_novels):,} 作品 / "
              f"既存データと重なる章 {sum(1 for d in drops if d[1] >= 0):,}", flush=True)


EXPORT_NAME = {"Narou_SFW": "novels-narou", "Narou_NSFW": "novels-nocturne", "Hameln": "novels-hameln",
               "Kakuyomu": "novels-kakuyomu", "pixiv": "novels-pixiv"}


def export_one(args):
    """1ファイル分: 作品ごとに章を番号順につなぎ、1作品 = 1文書にする(drop.parquet の章・作品は外す)"""
    from prep_text import clean
    f, drop_novels, drop_ch = args
    works: dict[str, dict] = {}
    for r in read_sel(f):
        if r["id"] in drop_novels or (r["id"], r["ch"]) in drop_ch:
            continue
        w = works.setdefault(r["id"], {"title": r["title"], "ch": []})
        w["ch"].append((r["ch"], r["text"]))
    docs = []
    for w in works.values():
        body = "\n\n".join(clean(t) for _, t in sorted(w["ch"], key=lambda x: x[0]))
        title = clean(w["title"])
        docs.append("<|genre_story|>" + (f"【{title}】\n\n" if title else "") + body)
    return docs


def export(subs: list[str]):
    """選んだ本文 → data/text/novels-<部分>(実体は E:/jp-chat-1b-data/text/ に置き、data/text からジャンクション)。
    文書の頭は <|genre_story|> とタイトル。文体の数値タグは付けない(小説の分類器の点がないため)"""
    from concurrent.futures import ProcessPoolExecutor
    import pandas as pd
    from prep_text import write
    for sub in subs or SUBS:
        d = pd.read_parquet(SEL / sub / "drop.parquet") if (SEL / sub / "drop.parquet").exists() else None
        drop_novels = set(d[d["ch"] < 0]["id"].astype(str)) if d is not None else set()
        drop_ch = set(zip(d[d["ch"] >= 0]["id"].astype(str), d[d["ch"] >= 0]["ch"].astype(int))) if d is not None else set()
        fs = sorted((SEL / sub).glob("*.jsonl.zst"))
        print(f"{sub}: {len(fs)} ファイル、外す作品 {len(drop_novels):,}、外す章 {len(drop_ch):,}", flush=True)

        def gen():
            with ProcessPoolExecutor(6) as ex:
                for docs in ex.map(export_one, [(f, drop_novels, drop_ch) for f in fs]):
                    yield from docs
        write(EXPORT_NAME[sub], gen())


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "export":
        export(args)
    elif cmd == "dedup":
        dedup()
    elif cmd == "meta":
        meta(args)
    elif cmd == "plan":
        plan()
    elif cmd == "fetch":
        fetch(args)
