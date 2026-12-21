"""キュレーション済みのデータ(data/text/<名前>、web 以外)の各文書の先頭に文体タグを付ける。

  python scripts/tag_curated.py [名前…]  # → data/text_tagged/<名前>/part-*.txt(名前を省くと全部。タグ付き済みの文書は飛ばす)
  python scripts/tag_curated.py --swap   # 元のテキストを data/text_untagged/ へ移し、タグ付きを data/text/ に置く

- 数値の軸(くだけ具合・丁寧さ・会話・語り・表現)は Web と同じ分類器(data/label/clf.npz)で採点する。
  採点するのは特殊トークンを除いた本文の先頭 3,000 文字
- 改行・絵文字は規則で数える(Web と同じ)
- ジャンルは出どころで決める(分類器はほとんどを「日記」と判定するため): 青空文庫は story、それ以外は chat
- Web と同じく 15% の文書ではタグを省く(タグなしでも書けるように)
"""
from __future__ import annotations

import random
import zlib
import re
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from web_select import MAX_CHARS, LinearClf, emoji_bin, lines_bin, tags, vectorizer  # noqa: E402
from tokenizer_jpchat import STYLE_GENRES  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TEXT = ROOT / "data" / "text"
OUT = ROOT / "data" / "text_tagged"
OLD = ROOT / "data" / "text_untagged"
CLF = ROOT / "data" / "label" / "clf.npz"
DROP_TAGS = 0.15
GENRE = {"aozora": "story", "nsfw-syosetsu": "story", "web-nsfw": "diary"}  # 書いていないものは chat
SPECIAL_RE = re.compile(r"<\|[^|]*\|>|</?s>")
SYSTEM_RE = re.compile(r"<\|system\|>.*?</s>", re.S)
DOC_RE = re.compile(r"<s>(.*?)</s>(?=<s>|\Z)", re.S)


def split_docs(raw: str) -> list[str]:
    """part-*.txt は <s>文書</s> の連続。会話の中の </s>(発話の区切り)では切らない"""
    return [m.group(1) for m in DOC_RE.finditer(raw)]


def tag_part(args):
    src, dst, genre, seed = args
    raw = src.read_text(encoding="utf-8")
    docs = split_docs(raw)
    assert "".join(f"<s>{d}</s>" for d in docs) == raw, f"{src}: 文書に分けて戻すと元と一致しない"
    # 会話形式はシステムプロンプト(世界観の説明が長い)を除き、発話の部分で採点する
    plain = [SPECIAL_RE.sub("\n", SYSTEM_RE.sub("", d)).strip()[:MAX_CHARS] for d in docs]
    pred, _ = LinearClf(CLF).predict(vectorizer().transform(plain))
    rng = random.Random(seed)
    g = STYLE_GENRES.index(genre)
    out = []
    for i, d in enumerate(docs):
        if d.startswith("<|casual_"):  # すでにタグ付き(二重に付けない)
            out.append(f"<s>{d}</s>")
            continue
        if rng.random() < DROP_TAGS:
            out.append(f"<s>{d}</s>")
            continue
        r = type("R", (), {k: float(v[i]) for k, v in pred.items()} |
                 {"lines": lines_bin(plain[i]), "emoji": emoji_bin(plain[i]), "genre": g})
        out.append(f"<s>{tags(r)}{d}</s>")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp")
    tmp.write_text("".join(out), encoding="utf-8")
    tmp.replace(dst)
    return src, len(docs)


def main(names: list[str]):
    """names を指定するとそのデータだけ(例: rpc web-dialog)"""
    jobs = []
    for d in sorted(TEXT.iterdir()):
        if names and d.name not in names:
            continue
        # アシスタントは <|mode_assistant|>、合成のキャラクター会話はキャラクタータグで区別するので文体タグを付けない
        if not d.is_dir() or d.name == "web" or d.name.startswith(("asst-", "synth-")):
            continue
        genre = "other" if d.name.startswith("wiki-") else GENRE.get(d.name, "chat")  # 百科事典の記事
        for i, p in enumerate(sorted(d.glob("part-*.txt"))):
            jobs.append((p, OUT / d.name / p.name, genre, zlib.crc32(f"{d.name}/{i}".encode())))
    with ProcessPoolExecutor(8) as ex:
        for src, n in ex.map(tag_part, jobs):
            print(f"{src.parent.name}/{src.name}: {n:,} 文書", flush=True)


def swap():
    """タグ付きを data/text/ に置く。元のテキストは消さずに data/text_untagged/ へ移す"""
    for d in sorted(OUT.iterdir()):
        cur, old = TEXT / d.name, OLD / d.name
        if old.exists():
            print(f"飛ばす(すでに移してある): {old}")
            continue
        OLD.mkdir(parents=True, exist_ok=True)
        shutil.move(str(cur), str(old))
        shutil.move(str(d), str(cur))
        print(f"{d.name}: タグ付きに入れ替え(元は {old})")


if __name__ == "__main__":
    swap() if "--swap" in sys.argv else main([x for x in sys.argv[1:] if not x.startswith("--")])
