"""判定で外れる文書が「どの語で」外れているかを数える。本文は出さない。結果はファイルにだけ書き、画面には件数だけ出す。
ユーザーが動かして読むためのもの(Claude は結果を読まない)。

  python scripts/blocked_words.py                  # 全データ、各 2 ファイルを抜き出して数える
  python scripts/blocked_words.py glm46 2ch        # 名前を指定
  python scripts/blocked_words.py --files 0        # 全ファイル(時間がかかる)
出力: data/review/blocked_words.txt
  外した文書: その語が当たった文書の数(1 文書で複数の語が当たることがある)
  この語だけ: その語がなければ残った文書の数。ここが大きい語を見直すと、外れる量が大きく減る
"""
import argparse
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from nsfw_filter import MINOR_RE, SEX_RE, STRICT_MINOR_RE, WINDOW, blocked_for, is_blocked_strict  # noqa: E402
from text_fix import fix  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TEXT = ROOT / "data" / "text"
OUT = ROOT / "data" / "review" / "blocked_words.txt"
NUM = re.compile(r"[0-9０-９]+|[一二三四五六七八九十]+(?=歳)")


def hit_words(doc: str, patterns) -> set[str]:
    """性的な語が 2 つ以上近くにある、未成年の印の語(年齢の数字は N にまとめる)"""
    sex = [m.start() for m in SEX_RE.finditer(doc)]
    if len(sex) < 2:
        return set()
    out = set()
    for pat in patterns:
        for m in pat.finditer(doc):
            if sum(1 for q in sex if abs(q - m.start()) <= WINDOW) >= 2:
                out.add(NUM.sub("N", m.group(0)))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="*")
    p.add_argument("--files", type=int, default=2, help="データごとに調べるファイル数。0 で全部")
    a = p.parse_args()
    rnd = random.Random(0)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    total, total_only = Counter(), Counter()
    lines = []
    dirs = [d for d in sorted(TEXT.iterdir()) if d.is_dir() and (not a.names or d.name in a.names)]
    for i, d in enumerate(dirs, 1):
        files = sorted(d.glob("part-*.txt"))
        if a.files:
            files = rnd.sample(files, min(a.files, len(files)))
        judge = blocked_for(d.name)
        patterns = [MINOR_RE, STRICT_MINOR_RE] if judge is is_blocked_strict else [MINOR_RE]
        n_docs = n_blocked = 0
        words, only = Counter(), Counter()
        for f in files:
            for doc in fix(f.read_text(encoding="utf-8"), d.name).split("<s>")[1:]:
                n_docs += 1
                if not judge(doc):
                    continue
                n_blocked += 1
                w = hit_words(doc, patterns)
                words.update(w)
                if len(w) == 1:
                    only.update(w)
        print(f"{i}/{len(dirs)} {d.name}: {n_blocked:,}/{n_docs:,}", flush=True)
        if not n_blocked:
            continue
        total.update(words)
        total_only.update(only)
        lines.append(f"\n== {d.name}({judge.__name__}) 調べた文書 {n_docs:,} 外れる {n_blocked:,}({n_blocked / n_docs:.1%})")
        lines += [f"  {w}\t外した文書 {c:,}\tこの語だけ {only[w]:,}" for w, c in words.most_common(30)]
    head = ["== 全体"] + [f"  {w}\t外した文書 {c:,}\tこの語だけ {total_only[w]:,}" for w, c in total.most_common(60)]
    OUT.write_text("\n".join(head + lines) + "\n", encoding="utf-8")
    print(f"書き出した: {OUT}")


if __name__ == "__main__":
    main()
