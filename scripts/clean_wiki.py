"""wiki-full(日本語 Wikipedia 2025-06)の質を上げて wiki-full-v2 に書く(2026-12-12)。元は消さない。

直すこと(data/text/wiki-full を 3.2 万記事調べた結果から):
  - ジャンルのタグ: 自動判定で「ニュース・ハウツー・広告」が付いていた → 以前の wiki-* と同じ <|genre_other|> にそろえる
  - 中身の消えた括弧(外国語の表記などを消した跡、約 9%): 「（, ）」「（）」→ 消す。「（, 1963年 - ）」の先頭の「, 」も消す
  - 表の残骸(約 1%): 「|-」「||」「{|」「!」で始まる行など → その行を消す(元の表は復元できないため)
  - 書式・参照の残り: {{…}}、<ref…>…</ref>、[[a|b]] → b
  - 記事名が 2 回続く: 「【X】⏎⏎X⏎⏎」→「【X】⏎⏎」
  - 「、、」→「、」(消えた語の跡)。「」(中身の消えたかぎ括弧)は直せないので数えるだけ
  - 空行の連続をまとめる。直したあと 300 字未満になった記事は外す
  python scripts/clean_wiki.py [--workers 3] [--sample 3]   # --sample は直す前後を 3 記事見せるだけ(書かない)
出力: E:/jp-chat-1b-data/text/wiki-full-v2(data/text/wiki-full-v2 はそこへのジャンクション)。統計は data/clean_wiki.json
"""
import argparse
import json
import random
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = Path(r"E:\jp-chat-1b-data\text\wiki-full")
DST = Path(r"E:\jp-chat-1b-data\text\wiki-full-v2")

TAGS = re.compile(r"^((?:<\|[a-z_]+\d?\|>)*)")
GENRE = re.compile(r"<\|genre_[a-z]+\|>")
EMPTY_PAREN = re.compile(r"[（(][\s,、;；:：・/]*[）)]")
LEAD_COMMA = re.compile(r"([（(])[\s]*[,、;；]\s*")
TAIL_COMMA = re.compile(r"\s*[,、;；]\s*([）)])")
TABLE_LINE = re.compile(r"^\s*(\{\||\|\}|\|-|\||!)|\|\|")
TEMPLATE = re.compile(r"\{\{[^{}]*\}\}")
REF = re.compile(r"<ref[^>]*/>|<ref[^>]*>.*?</ref>|</?ref[^>]*>", re.S)
LINK = re.compile(r"\[\[(?:[^\[\]|]*\|)?([^\[\]]*)\]\]")
HTML = re.compile(r"</?(?:br|small|sup|sub|span|div|center|big|s|u|nowiki)[^>]*>", re.I)


def fix(doc: str, st: Counter) -> str | None:
    m = TAGS.match(doc)
    tags, body = m.group(1), doc[m.end():]
    if tags:
        n = len(GENRE.findall(tags))
        tags = GENRE.sub("<|genre_other|>", tags)
        st["タグ直し"] += n > 0
    t0 = body
    m2 = re.match(r"【(.+?)】\n\n(.+?)\n\n", body)
    if m2 and m2.group(1).strip() == m2.group(2).strip():
        body = f"【{m2.group(1)}】\n\n" + body[m2.end():]
        st["記事名の重複"] += 1
    for name, pat, rep in (("書式の残り", TEMPLATE, ""), ("参照の残り", REF, ""), ("リンクの残り", LINK, r"\1"),
                           ("HTML の残り", HTML, "")):
        body, k = pat.subn(rep, body)
        st[name] += k > 0
    body, k1 = EMPTY_PAREN.subn("", body)
    body, k2 = LEAD_COMMA.subn(r"\1", body)
    body, k3 = TAIL_COMMA.subn(r"\1", body)
    body, k4 = re.subn(r"、{2,}", "、", body)  # 消えた語の跡「かな、、英語」
    st["空の括弧"] += (k1 + k2 + k3 + k4) > 0
    st["空のかぎ括弧が残る(直せない)"] += "「」" in body
    lines = body.split("\n")
    kept = [x for x in lines if not TABLE_LINE.search(x)]
    st["表の残骸"] += len(kept) < len(lines)
    body = re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip() + "\n"
    if body != t0:
        st["直した記事"] += 1
    if len(body) < 300:
        st["短くなって外した"] += 1
        return None
    return tags + body


def one(f: Path):
    st = Counter()
    text = f.read_text(encoding="utf-8")
    out = []
    for d in text.split("<s>")[1:]:
        d = d.split("</s>")[0]
        st["記事"] += 1
        r = fix(d, st)
        if r is not None:
            out.append(f"<s>{r}</s>\n")
    tmp = DST / (f.name + ".tmp")
    tmp.write_text("".join(out), encoding="utf-8", newline="\n")
    tmp.replace(DST / f.name)
    return st


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--sample", type=int, default=0)
    a = p.parse_args()
    files = sorted(SRC.glob("part-*.txt"))
    if a.sample:
        docs = files[0].read_text(encoding="utf-8").split("<s>")[1:]
        rnd = random.Random(1)
        cand = [d for d in docs if EMPTY_PAREN.search(d) or TABLE_LINE.search(d)]
        for d in rnd.sample(cand, min(a.sample, len(cand))):
            d = d.split("</s>")[0]
            print("==== 前\n" + d[:900] + "\n==== 後\n" + (fix(d, Counter()) or "(外す)")[:900])
        return
    DST.mkdir(exist_ok=True)
    todo = [f for f in files if not (DST / f.name).exists()]
    total = Counter()
    with ProcessPoolExecutor(a.workers) as ex:
        for i, st in enumerate(ex.map(one, todo), 1):
            total += st
            if i % 20 == 0:
                print(f"{i}/{len(todo)} {dict(total)}", flush=True)
    (ROOT / "data" / "clean_wiki.json").write_text(json.dumps(dict(total), ensure_ascii=False, indent=1), encoding="utf-8")
    print(dict(total))


if __name__ == "__main__":
    main()
