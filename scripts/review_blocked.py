"""未成年の判定(nsfw_filter.is_blocked)に当たる文書を、ユーザーが目で確かめるための見本を書き出す。
Claude は中身を見ない(2026-12-12 決定)。画面には件数だけ出し、本文はファイルにだけ書く。

  python scripts/review_blocked.py glm46 rp-nsfw-dsv3 --n 30
出力: data/review/blocked_<名前>.txt(当たった語の前後を【】で印つき)
"""
import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from nsfw_filter import MINOR_RE, SEX_RE, STRICT_MINOR_RE, WINDOW, blocked_for  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="+")
    p.add_argument("--n", type=int, default=30)
    a = p.parse_args()
    out = ROOT / "data" / "review"
    out.mkdir(exist_ok=True)
    rnd = random.Random(0)
    for name in a.names:
        files = sorted((ROOT / "data" / "text" / name).glob("part-*.txt"))
        docs = []
        for f in rnd.sample(files, min(3, len(files))):
            docs += f.read_text(encoding="utf-8").split("<s>")[1:]
        blocked = blocked_for(name)
        hit = [d for d in docs if blocked(d)]
        lines = []
        for d in rnd.sample(hit, min(a.n, len(hit))):
            m = next(m for m in list(MINOR_RE.finditer(d)) + list(STRICT_MINOR_RE.finditer(d))
                     if sum(abs(s.start() - m.start()) <= WINDOW for s in SEX_RE.finditer(d)) >= 2)
            lines.append(f"===== 当たった語: {m.group(0)}\n{d[max(0, m.start() - 400):m.start()]}【{m.group(0)}】{d[m.end():m.end() + 400]}\n")
        (out / f"blocked_{name}.txt").write_text("\n".join(lines), encoding="utf-8")
        print(f"{name}: 文書 {len(docs)} のうち当たる {len(hit)}({len(hit) / max(1, len(docs)):.1%})→ {out / f'blocked_{name}.txt'}")


if __name__ == "__main__":
    main()
