"""e-Gov 法令検索の全法令 XML(法令標準XML v3)を学習用のテキストにする(2026-12-12)。
出典: e-Gov 法令検索(https://laws.e-gov.go.jp/)、XML 一括ダウンロード(2026-12-12 取得)。公共データ利用規約 1.0(出典を書けば編集・加工して利用可)。
法令そのものは著作権法 13 条で著作権の目的とならない。

- 1 法令 = 1 文書。同じ法令の版が複数あれば、2026-12-12 時点で施行済みの最新版(なければ最も早い版)
- 本則だけ(附則は改正の経過措置が大半なので外す)。目次も外す
- 書き方は六法の体裁:「（見出し）⏎第一条　本文」「２　第二項」「一　号」「イ　細目」
- ふりがな(Rt)は外す。表(TableStruct)は | 区切りの表にする
- 文体タグは付けない(Web の分類器は法令向けでない)
  python scripts/export_laws.py
出力: E:/jp-chat-1b-data/text/laws/part-*.txt(data/text/laws はそこへのジャンクション)
"""
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

ZIP = Path(r"E:\jp-chat-1b-data\raw_more\egov_laws\all_xml.zip")
OUT = Path(r"E:\jp-chat-1b-data\text\laws")
TODAY = "20261212"
PART_CHARS = 20_000_000

SKIP = {"Rt", "TOC", "SupplProvision", "SupplProvisionLabel"}
HEAD = {"PartTitle", "ChapterTitle", "SectionTitle", "SubsectionTitle", "DivisionTitle"}
ITEMS = {"Item": "ItemSentence", "Subitem1": "Subitem1Sentence", "Subitem2": "Subitem2Sentence",
         "Subitem3": "Subitem3Sentence", "Subitem4": "Subitem4Sentence", "Subitem5": "Subitem5Sentence"}


def text(e) -> str:
    """ふりがなを除いた中身の文字"""
    if e.tag in SKIP:
        return e.tail or ""
    s = e.text or ""
    for c in e:
        s += text(c)
    return s + (e.tail or "") if e.tag != "__root__" else s


def inner(e) -> str:
    s = e.text or ""
    for c in e:
        s += text(c)
    return s.strip()


def sentence(e) -> str:
    """Sentence が並ぶ所(列 Column があれば全角空白でつなぐ)"""
    cols = e.findall("Column")
    if cols:
        return "　".join(inner(c) for c in cols)
    return "".join(inner(s) for s in e.iter("Sentence")) or inner(e)


def table(e) -> list[str]:
    """表を | 区切りにする。縦につないだ欄(rowspan)は下の行にも同じ中身を入れ、横につないだ欄(colspan)は繰り返す"""
    rows, carry = [], {}  # carry: 列の位置 → (残りの行数, 中身)
    for r in e.iter("TableRow"):
        cells, col = [], 0
        for c in r.findall("TableColumn"):
            while col in carry:
                n, v = carry[col]
                cells.append(v)
                carry[col] = (n - 1, v)
                if n - 1 <= 0:
                    del carry[col]
                col += 1
            v = re.sub(r"\s+", " ", "".join(inner(s) for s in c.iter("Sentence")) or inner(c))
            span = int(c.get("colspan", "1") or 1)
            for _ in range(span):
                cells.append(v)
                rs = int(c.get("rowspan", "1") or 1)
                if rs > 1:
                    carry[col] = (rs - 1, v)
                col += 1
        while col in carry:
            n, v = carry[col]
            cells.append(v)
            carry[col] = (n - 1, v)
            if n - 1 <= 0:
                del carry[col]
            col += 1
        rows.append("| " + " | ".join(cells) + " |")
    if rows:
        n = rows[0].count("|") - 1
        rows.insert(1, "|" + "---|" * n)
    return rows


def render(e, out: list[str]):
    tag = e.tag
    if tag in SKIP:
        return
    if tag in HEAD:
        out += ["", inner(e)]
        return
    if tag == "Article":
        cap = e.find("ArticleCaption")
        title = e.find("ArticleTitle")
        if cap is not None:
            out.append(inner(cap))
        first = True
        for p in e.findall("Paragraph"):
            ps = p.find("ParagraphSentence")
            body = sentence(ps) if ps is not None else ""
            if first:
                out.append(f"{inner(title) if title is not None else ''}　{body}")
                first = False
            else:
                num = p.find("ParagraphNum")
                out.append(f"{inner(num) if num is not None else ''}　{body}")
            for c in p:
                if c.tag not in ("ParagraphNum", "ParagraphSentence", "ParagraphCaption"):
                    render(c, out)
        return
    if tag in ITEMS:
        t = e.find(tag + "Title")
        s = e.find(ITEMS[tag])
        out.append(f"{inner(t) if t is not None else ''}　{sentence(s) if s is not None else ''}")
        for c in e:
            if c.tag not in (tag + "Title", ITEMS[tag]):
                render(c, out)
        return
    if tag == "TableStruct":
        tt = e.find("TableStructTitle")
        if tt is not None:
            out.append(inner(tt))
        out += table(e)
        return
    if tag in ("Paragraph",):  # 条のない法令(本則が段落だけ)
        ps = e.find("ParagraphSentence")
        num = e.find("ParagraphNum")
        out.append(((inner(num) + "　") if num is not None and inner(num) else "") + (sentence(ps) if ps is not None else ""))
        for c in e:
            if c.tag not in ("ParagraphNum", "ParagraphSentence", "ParagraphCaption"):
                render(c, out)
        return
    if tag in ("Sentence",):
        out.append(inner(e))
        return
    for c in e:
        render(c, out)


def law_text(xml: bytes) -> str | None:
    root = ET.fromstring(xml)
    title = root.find("LawBody/LawTitle")
    num = root.find("LawNum")
    main = root.find("LawBody/MainProvision")
    if title is None or main is None:
        return None
    out = []
    render(main, out)
    body = re.sub(r"\n{3,}", "\n\n", "\n".join(x.rstrip() for x in out)).strip()
    if len(body) < 50:
        return None
    return f"【{inner(title)}】\n（{inner(num) if num is not None else ''}）\n\n{body}\n"


def main():
    z = zipfile.ZipFile(ZIP)
    best: dict[str, str] = {}
    for n in z.namelist():
        if not n.endswith(".xml"):
            continue
        law_id, date = n.split("/")[0].split("_")[:2]
        cur = best.get(law_id)
        if cur is None:
            best[law_id] = n
            continue
        cd = cur.split("/")[0].split("_")[1]
        # 施行済みの中で最新、どちらも未施行なら早いほう
        if (date <= TODAY and (cd > TODAY or date > cd)) or (date > TODAY and cd > TODAY and date < cd):
            best[law_id] = n
    OUT.mkdir(exist_ok=True)
    buf, size, part, n_docs, n_chars = [], 0, 0, 0, 0
    for i, n in enumerate(sorted(best.values()), 1):
        t = law_text(z.read(n))
        if t is None:
            continue
        buf.append(f"<s>{t}</s>\n")
        size += len(t)
        n_docs += 1
        n_chars += len(t)
        if size >= PART_CHARS:
            (OUT / f"part-{part:04d}.txt").write_text("".join(buf), encoding="utf-8", newline="\n")
            buf, size, part = [], 0, part + 1
        if i % 1000 == 0:
            print(f"{i}/{len(best)} 文書 {n_docs} 文字 {n_chars / 1e6:.1f}M", flush=True)
    if buf:
        (OUT / f"part-{part:04d}.txt").write_text("".join(buf), encoding="utf-8", newline="\n")
    print(f"法令 {len(best)} → 文書 {n_docs}、{n_chars / 1e6:.1f}M 文字")


if __name__ == "__main__":
    main()
