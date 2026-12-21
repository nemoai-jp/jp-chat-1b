"""資料の要約の会話を作る(<|mode_assistant|> 付き)。

  python scripts/prep_summary.py          # data/text/asst-summary と data/text/asst-wikisum に書き出す
  python scripts/prep_summary.py show     # 例を表示

- asst-summary: hachi-intelligence/JapaneseSummarization-FW2EduJa-Distill(Apache-2.0)。
  Web の文章(fineweb-2-edu-japanese)を Qwen3-30B-A3B / gpt-oss-120b が 100・300・500字、三行、長さ指定なしで要約したもの。
  ユーザーが文章を貼って頼む形に直す(頼み方はいろいろに変える。文章の前に頼むことも後に頼むこともある)
- asst-wikisum: 日本語版 Wikipedia(CC BY-SA 4.0)の記事で、冒頭の概要(最初の見出しより前)を、本文の要約として使う。
  人が書いた要約なので自然。本文は 6,000 文字まで(長い文脈の段階では全文を使う)
"""
from __future__ import annotations

import random
import re
import sys
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).parent))
from prep_text import clean, write  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
TEXT = ROOT / "data" / "text"
SYS = "<|system|><|mode_assistant|></s>"

ASKS = {
    "100": ["100字くらいで要約して", "100字以内でまとめてください", "一言でいうと？100字くらいで", "短く要約して"],
    "300": ["300字くらいで要約して", "300字以内でまとめてください", "要点を300字くらいで教えて"],
    "500": ["500字くらいで要約して", "500字以内で要約してください", "少し詳しめに、500字くらいでまとめて"],
    "三行で": ["三行でまとめて", "3行で要約してください", "三行で教えて"],
    "": ["要約して", "これ要約してください", "要点をまとめて", "何が書いてあるかまとめて", "ざっくりまとめてほしい"],
}
WIKI_ASKS = ["この記事を要約して", "これを短くまとめてください", "どんな内容か簡単に教えて", "要点をまとめて",
             "長いので要約してほしい", "何について書いてあるか説明して"]


def ask_with(text: str, ask: str, rng) -> str:
    """頼み方と貼った文章の並べ方をいろいろにする"""
    r = rng.random()
    if r < 0.45:
        return f"{text}\n\n{ask}"
    if r < 0.8:
        return f"{ask}\n\n{text}"
    return f"{ask}\n「{text}」" if len(text) < 1500 else f"{ask}\n---\n{text}\n---"


def fw2edu(rng):
    for f in sorted((RAW / "summ-fw2edu" / "data").glob("*.parquet")):
        t = pq.read_table(f, columns=["length", "input", "output"]).to_pylist()
        for r in t:
            src, out = clean(r["input"]).strip(), clean(r["output"]).strip()
            if not src or not out or len(out) >= len(src):
                continue
            ask = rng.choice(ASKS.get(r["length"] or "", ASKS[""]))
            yield SYS + f"<|user|>{ask_with(src, ask, rng)}</s><|assistant|>{out}</s>"


WIKI_DOC_RE = re.compile(r"<s>(?:<\|[^|]*\|>)*【([^】]+)】\n(.*?)</s>", re.S)


TAIL_RE = re.compile(r"\n(?:脚注|注釈|出典|参考文献|関連項目|外部リンク)\s*\n")


def split_lead(body: str):
    """最初の見出し(句点で終わらない短い行)より前を概要、後ろを本文とする"""
    lines = body.split("\n")
    for i, ln in enumerate(lines):
        s = ln.strip()
        if i > 0 and s and len(s) <= 25 and not s.endswith(("。", "」", "）", ")")):
            return "\n".join(lines[:i]).strip(), "\n".join(lines[i:]).strip()
    return None, None


def wikisum(rng, max_body: int = 6000):
    for g in ("wiki-transport-top", "wiki-culture-top", "wiki-culture", "wiki-pop-top"):
        for fp in sorted((TEXT / g).glob("part-*.txt")):
            for m in WIKI_DOC_RE.finditer(fp.read_text(encoding="utf-8")):
                title, body = m.group(1), m.group(2)
                lead, rest = split_lead(body)
                if not lead or len(lead) < 200:  # 定義の1文だけの概要は本文の要約になっていない
                    continue
                rest = TAIL_RE.split(rest, 1)[0].strip()  # 脚注・出典・関連項目・外部リンク・カテゴリーを落とす
                if len(rest) < 3 * len(lead):
                    continue
                rest = rest[:max_body]
                yield SYS + f"<|user|>{ask_with(f'【{title}】' + chr(10) + rest, rng.choice(WIKI_ASKS), rng)}</s><|assistant|>{lead}</s>"


SOURCES = {"asst-summary": fw2edu, "asst-wikisum": wikisum}


def main():
    for name, fn in SOURCES.items():
        docs = list(fn(random.Random(name)))
        random.Random(0).shuffle(docs)
        write(name, docs)


def show():
    for name, fn in SOURCES.items():
        it = fn(random.Random(3))
        for _ in range(2):
            d = next(it)
            print(f"===== {name}({len(d):,}文字)\n{d[:500]}\n…\n{d[-400:]}\n")


if __name__ == "__main__":
    show() if "show" in sys.argv else main()
