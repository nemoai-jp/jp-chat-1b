"""トークン化の直前にかける文章の直し(2026-12-12)。元の data/text は書き換えない。
tokenize_corpus.py が fix(text, 名前) を呼ぶ。

- pixiv 記法: ルビ [[rb:漢字 > かんじ]] →「漢字（かんじ）」(読みの知識として残す。傍点「・」だけのルビは本文だけ)
  [[jumpuri:文字 > URL]] → 文字、[chapter:題] → 題の行、[newpage] → 空行、[jump:N] [pixivimage:…] [uploadedimage:…] → 消す
- 全角・半角の空白だけの行 → 空行。空行は 2 つまでにまとめる
- 文字化け: 「�@」→①、「�p」→cm など(Shift_JIS の特殊文字の 1 バイト目が欠けた化け)を戻す、それ以外の「�」は消す
- 半角カナの約物 ｡､｢｣･ → 。、「」・
- Web(web・web-v2・web-nsfw)だけ: 行末の「、⏎」を次の行とつなげる(箇条書き・かぎ括弧・番号で始まる行は残す)
  python scripts/text_fix.py <名前> [--n 3]   # 直す前と後の見本を表示
"""
import re
import unicodedata

RUBY = re.compile(r"\[\[rb:\s*([^>\]]+?)\s*>\s*([^\]]+?)\s*\]\]")
JUMPURI = re.compile(r"\[\[jumpuri:\s*([^>\]]*?)\s*>\s*[^\]]*\]\]")
CHAPTER = re.compile(r"\[chapter:\s*([^\]]*)\]")
NEWPAGE = re.compile(r"[ 　]*\[newpage\][ 　]*")
DROP = re.compile(r"\[(?:jump:\d+|pixivimage:[^\]]*|uploadedimage:[^\]]*)\]")
BLANK = re.compile(r"(?m)^[ 　\t]+$")
MANY_NL = re.compile(r"\n{3,}")
MARU = re.compile(r"�([@-u])")  # Shift_JIS の 0x87 段(丸数字・ローマ数字・単位)の 1 バイト目が欠けた化け
BAD = re.compile(r"�")
HANKAKU = str.maketrans({"｡": "。", "､": "、", "｢": "「", "｣": "」", "･": "・"})
# 次の行が箇条書き・括弧・番号・記号で始まるときはつながない
WEB_JOIN = re.compile(r"、\n(?![\n「『（(【\[・\-ー―‐*＊•●○◆◇■□※→①-⑳\d０-９一二三四五六七八九十<])")
EMPH = set("・﹅﹆•●○◦、. ")
WEB = {"web", "web-v2", "web-nsfw"}


def _ruby(m):
    base, yomi = m.group(1), m.group(2)
    if not yomi or set(yomi) <= EMPH or yomi == base:
        return base
    return f"{base}（{yomi}）"


def _nec(m):
    try:
        c = bytes([0x87, ord(m.group(1))]).decode("cp932")
    except UnicodeDecodeError:
        return ""
    # 単位(㎝ ㌔ など)は普通の書き方に。丸数字・ローマ数字はそのまま
    return unicodedata.normalize("NFKC", c) if "㌀" <= c <= "㏿" else c


def fix(text: str, name: str = "") -> str:
    if "[[" in text or "[newpage]" in text or "[chapter:" in text:
        text = RUBY.sub(_ruby, text)
        text = JUMPURI.sub(r"\1", text)
        text = CHAPTER.sub(lambda m: f"\n{m.group(1).strip()}\n", text)
        text = NEWPAGE.sub("\n\n", text)
    if "[" in text:
        text = DROP.sub("", text)
    if "�" in text:
        text = MARU.sub(_nec, text)
        text = BAD.sub("", text)
    text = text.translate(HANKAKU)
    if name in WEB:
        text = WEB_JOIN.sub("、", text)
    text = BLANK.sub("", text)
    text = MANY_NL.sub("\n\n", text)
    return text


if __name__ == "__main__":
    import argparse
    import random
    from pathlib import Path
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--n", type=int, default=3)
    a = p.parse_args()
    d = Path(__file__).resolve().parent.parent / "data" / "text" / a.name
    f = random.Random(0).choice(sorted(d.glob("part-*.txt")))
    docs = f.read_text(encoding="utf-8", errors="replace")[:5_000_000].split("<s>")[1:]
    changed = [x for x in docs if fix(x, a.name) != x]
    print(f"{f.name}: 文書 {len(docs)}、直る文書 {len(changed)}({len(changed) / max(1, len(docs)):.0%})")
    import difflib
    for x in random.Random(1).sample(changed, min(a.n, len(changed))):
        y = fix(x, a.name)
        sm = difflib.SequenceMatcher(None, x, y, autojunk=False)
        shown = 0
        for op, i1, i2, j1, j2 in sm.get_opcodes():
            if op != "equal" and shown < 4:
                print("  前:", x[max(0, i1 - 30):i2 + 30].replace("\n", "⏎"))
                print("  後:", y[max(0, j1 - 30):j2 + 30].replace("\n", "⏎"))
                shown += 1
        print("  ----")
