"""FineWeb の選別候補(E:\\jp-chat-1b-web\\cand)から、二人のやりとりを規則で抜き出す(Web を会話に直す合成の代わり)。

  python scripts/web_dialog.py scan [シャード数]   # → E:\\jp-chat-1b-web\\dialog\\<シャード>.jsonl
  python scripts/web_dialog.py show [件数]          # 抜き出した例を見る
  python scripts/web_dialog.py export               # → data/text/web-dialog

抜き出す形:
  script: 「名前「セリフ」」「名前:セリフ」の行が並び、話し手がほぼ二人だけで、交互に話している部分(対談・会話ログ・掛け合い)
  qa:     Q/A、質問/回答、Q./A. の組が続く部分(よくある質問、インタビュー)
一方の話し手を user、もう一方を assistant にする(先に話した方を user)。
"""
from __future__ import annotations

import collections
import json
import random
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

CAND = Path(r"E:\jp-chat-1b-web\cand")
OUT = Path(r"E:\jp-chat-1b-web\dialog")
MIN_QUALITY = 3.0

# 名前は記号を含まない1〜10文字。「名前「…」」か「名前:…」「名前：…」
SPEAKER_RE = re.compile(r"^\s*([^\s「」『』:：()（）【】\[\]<>、。!！?？…・*#\d][^\s「」『』:：()（）【】\[\]<>、。!！?？…]{0,9})\s*(?:「(.+)」|[:：]\s*(.+))\s*$")
NOT_NAME = re.compile(r"^(http|https|www|URL|TEL|電話|住所|日時|日程|時間|場所|料金|価格|定価|会場|期間|営業|定休|対象|"
                      r"内容|備考|注意|※|URL|メール|E-mail|Mail|FAX|アクセス|最寄|締切|主催|問合|お問い合わせ|出典|引用|参考|"
                      r"作者|著者|出演|監督|脚本|原作|発売|販売|サイズ|重量|カラー|素材|容量|品番|型番|ISBN|ジャンル)")
QA_RE = re.compile(r"^\s*(?:(Q|Ｑ|質問|問)(?:\d+|[０-９]+)?[\.．:：、\s]|(A|Ａ|回答|答え?)(?:\d+|[０-９]+)?[\.．:：、\s])\s*(.+)$")


def find_script(lines):
    """話し手の行が続く区間を探し、二人の交互のやりとりなら [(話し手, 文)] を返す"""
    best = []
    cur = []
    for ln in lines + [""]:
        m = SPEAKER_RE.match(ln)
        if m and not NOT_NAME.match(m.group(1)):
            cur.append((m.group(1), (m.group(2) or m.group(3)).strip()))
        elif ln.strip() == "" and cur:
            continue  # 空行は区切りにしない
        else:
            if len(cur) > len(best):
                best = cur
            cur = []
    if len(best) < 6:
        return None
    cnt = collections.Counter(n for n, _ in best)
    two = [n for n, _ in cnt.most_common(2)]
    if len(two) < 2 or sum(cnt[n] for n in two) < 0.9 * len(best) or cnt[two[1]] < 0.3 * len(best):
        return None
    best = [(n, t) for n, t in best if n in two]
    switches = sum(a[0] != b[0] for a, b in zip(best, best[1:]))
    if switches < 0.6 * (len(best) - 1):  # 交互に話していない(片方の長い語り)
        return None
    return best


def find_qa(lines):
    pairs, q = [], None
    for ln in lines:
        m = QA_RE.match(ln)
        if not m:
            if q is not None and pairs and pairs[-1][0] is q and ln.strip():  # 答えの続きの行
                pairs[-1] = (q, pairs[-1][1] + "\n" + ln.strip())
            continue
        if m.group(1):
            q = m.group(3).strip()
        elif q is not None:
            pairs.append((q, m.group(3).strip()))
    pairs = [(q, a) for q, a in pairs if 4 <= len(q) and 2 <= len(a)]
    # 同じ質問の繰り返し(出演者ごとのメッセージなど)は会話ではないので、違う質問が半分以上あるものだけ
    return pairs if len(pairs) >= 3 and len({q for q, _ in pairs}) >= max(2, len(pairs) // 2) else None


def scan_one(f: Path):
    out = OUT / (f.stem + ".jsonl")
    if out.exists():
        return f.stem, -1
    n = 0
    tmp = out.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as w:
        pf = pq.ParquetFile(f)
        for b in pf.iter_batches(batch_size=8192, columns=["id", "url", "text", "quality", "dialog"]):
            for r in b.to_pylist():
                if r["quality"] < MIN_QUALITY:
                    continue
                lines = r["text"].split("\n")
                s = find_script(lines) if r["dialog"] >= 1.5 else None
                if s:
                    w.write(json.dumps(dict(id=r["id"], url=r["url"], kind="script", turns=s), ensure_ascii=False) + "\n")
                    n += 1
                    continue
                qa = find_qa(lines)
                if qa:
                    w.write(json.dumps(dict(id=r["id"], url=r["url"], kind="qa", turns=qa), ensure_ascii=False) + "\n")
                    n += 1
    tmp.replace(out)
    return f.stem, n


def scan(k: int | None):
    OUT.mkdir(parents=True, exist_ok=True)
    files = sorted(CAND.glob("*.parquet"))[:k]
    with ProcessPoolExecutor(6) as ex:
        for stem, n in ex.map(scan_one, files):
            print(f"{stem}: {n:,} 件" if n >= 0 else f"{stem}: 済み", flush=True)


def rows():
    for f in sorted(OUT.glob("*.jsonl")):
        for l in f.open(encoding="utf-8"):
            yield json.loads(l)


def show(k: int = 12):
    rs = list(rows())
    c = collections.Counter(r["kind"] for r in rs)
    print(f"合計 {len(rs):,} 件 {dict(c)}")
    for r in random.Random(0).sample(rs, min(k, len(rs))):
        print(f"\n■ {r['kind']}  {r['url']}")
        for a, b in r["turns"][:10]:
            print(f"  {a[:12]}: {b[:90]}")


def export():
    """script は 名前→役(先に話した方が user)。qa は 質問→user、答え→assistant。同じ役が続けば改行でつなぐ"""
    sys.path.insert(0, str(Path(__file__).parent))
    from prep_text import clean, write

    def docs():
        for r in rows():
            if r["kind"] == "script":
                first = r["turns"][0][0]
                turns = [("user" if n == first else "assistant", t) for n, t in r["turns"]]
            else:
                turns = [x for q, a in r["turns"] for x in (("user", q), ("assistant", a))]
            merged = []
            for role, t in turns:
                t = clean(t).strip()
                if merged and merged[-1][0] == role:
                    merged[-1][1].append(t)
                else:
                    merged.append((role, [t]))
            yield "".join(f"<|{role}|>{chr(10).join(ts)}</s>" for role, ts in merged)

    write("web-dialog", docs())


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "scan":
        scan(int(sys.argv[2]) if len(sys.argv) > 2 else None)
    elif cmd == "show":
        show(int(sys.argv[2]) if len(sys.argv) > 2 else 12)
    elif cmd == "export":
        export()
