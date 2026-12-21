"""データの質の点検(2026-12-12)。各データから文書を抜き出し、よくある問題の割合を数える。直さない(見るだけ)。
  python scripts/audit_data.py [名前 ...] [--n 400]
結果は data/audit_data.json と画面に。見本は data/audit_samples/<名前>.txt
"""
import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEXT = ROOT / "data" / "text"
TAG = re.compile(r"^(?:<\|[a-z_]+\d?\|>)+")
CHECKS = {
    "文字化け": re.compile(r"�|縺|繧|譁|�"),
    "HTML・書式の残り": re.compile(r"</?(?:div|span|br|p|a|table|td|tr)\b[^>]*>|&(?:nbsp|amp|lt|gt|quot);|\{\{|\}\}|\[\[|\]\]"),
    "URL": re.compile(r"https?://"),
    "空の括弧": re.compile(r"（\s*[,、]?\s*）|\(\s*\)|「」"),
    "同じ行の繰り返し": None,
    "とても短い(100字未満)": None,
    "日本語が少ない(かな2割未満)": None,
    "メール・電話": re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+|0\d{1,4}-\d{1,4}-\d{3,4}"),
    "定型の残り(Cookie・ログイン等)": re.compile(r"Cookie|cookie|ログイン|会員登録|利用規約に同意|Copyright|©|All Rights Reserved|この記事をシェア|続きを読む"),
    "AI 定型句": re.compile(r"いかがでしたか|AIとして|AI アシスタント|言語モデルとして|お役に立てれば幸いです|ご不明な点がございましたら"),
    "読点⏎(行の途中の改行)": re.compile(r"、\n(?!\n)"),
}
KANA = re.compile(r"[ぁ-んァ-ン]")


def docs_of(d: Path, n: int, rnd: random.Random):
    files = sorted(d.glob("part-*.txt"))
    if not files:
        return []
    out = []
    for f in rnd.sample(files, min(3, len(files))):
        with f.open(encoding="utf-8", errors="replace") as fi:
            head = fi.read(6_000_000)
        out += [x.split("</s>")[0] for x in head.split("<s>")[1:]]
    return rnd.sample(out, min(n, len(out)))


def check(doc: str, st: Counter, ex: dict):
    body = TAG.sub("", doc)
    st["文書"] += 1
    st["タグあり"] += body != doc
    for k, pat in CHECKS.items():
        hit = False
        if pat is not None:
            hit = bool(pat.search(body))
        elif k == "同じ行の繰り返し":
            ls = [x.strip() for x in body.split("\n") if len(x.strip()) >= 8]
            c = Counter(ls)
            hit = bool(ls) and c.most_common(1)[0][1] >= 3
        elif k == "とても短い(100字未満)":
            hit = len(body) < 100
        elif k == "日本語が少ない(かな2割未満)":
            hit = len(body) >= 50 and len(KANA.findall(body)) / max(1, len(body)) < 0.2
        if hit:
            st[k] += 1
            if len(ex[k]) < 2:
                m = pat.search(body) if pat is not None else None
                i = m.start() if m else 0
                ex[k].append(body[max(0, i - 80):i + 120].replace("\n", "⏎"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="*")
    p.add_argument("--n", type=int, default=400)
    a = p.parse_args()
    rnd = random.Random(0)
    res = {}
    (ROOT / "data" / "audit_samples").mkdir(exist_ok=True)
    for d in sorted(TEXT.iterdir()):
        if not d.is_dir() or (a.names and d.name not in a.names):
            continue
        docs = docs_of(d, a.n, rnd)
        if not docs:
            continue
        st, ex = Counter(), {k: [] for k in CHECKS}
        hashes = Counter(hashlib.md5(TAG.sub("", x).strip()[:500].encode()).hexdigest() for x in docs)
        for x in docs:
            check(x, st, ex)
        n = st["文書"]
        row = {k: round(st[k] / n, 3) for k in ["タグあり"] + list(CHECKS)}
        row["重複(先頭500字が同じ)"] = round(sum(v - 1 for v in hashes.values()) / n, 3)
        row["平均の長さ"] = int(sum(len(x) for x in docs) / n)
        res[d.name] = {"rates": row, "examples": {k: v for k, v in ex.items() if v}}
        (ROOT / "data" / "audit_samples" / f"{d.name}.txt").write_text("\n\n=====\n\n".join(x[:1500] for x in docs[:8]), encoding="utf-8")
        bad = {k: v for k, v in row.items() if k not in ("タグあり", "平均の長さ") and v >= 0.05}
        print(f"{d.name:20s} n={n:4d} 長さ{row['平均の長さ']:6d}  {bad}", flush=True)
    (ROOT / "data" / "audit_data.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
