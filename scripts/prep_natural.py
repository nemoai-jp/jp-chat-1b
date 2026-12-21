"""人が書いた会話・質問のデータを学習用テキストにする(合成の代わり)。

  python scripts/prep_natural.py          # data/text/rpc と data/text/asst-jaqket に書き出す
  python scripts/prep_natural.py bsky     # 名前を指定すると、そのデータだけ
  python scripts/prep_natural.py show     # 例を表示

- RealPersonaChat(CC BY-SA 4.0): 人どうしの一対一の雑談 1.36万会話。どちらの話し手をアシスタント側にするかは会話ごとに抽選。
  半分の会話には、アシスタント側の話し手本人のプロフィール(ペルソナ)をシステム文として付ける。
  文体タグは scripts/tag_curated.py で付ける(ジャンル chat)
- JAQKET(CC BY-SA 4.0): 人が書いたクイズの問題と答え。<|mode_assistant|> 付きで、1会話に1〜4問。
  答えは「〇〇です。」などの短い形(元の答え original_answer を使う)
- Bluesky(Human-Convs/Bluesky-Japanese-Multi-Turn-Conversations、ライセンス記載なし。Web と同じく30条の4で学習にだけ使う):
  人どうしの多ターンの雑談。文体タグは scripts/tag_curated.py で付ける(ジャンル chat)
"""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from prep_text import clean, write  # noqa: E402

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
RPC = RAW / "realpersonachat" / "real-persona-chat-1.0.0" / "real_persona_chat"
JAQ = RAW / "jaqket"

SURNAMES = ["佐藤", "鈴木", "高橋", "田中", "伊藤", "渡辺", "山本", "中村", "小林", "加藤", "吉田", "山田", "佐々木", "山口",
            "松本", "井上", "木村", "林", "清水", "山崎", "森", "池田", "橋本", "阿部", "石川", "前田", "藤田", "小川", "岡田", "後藤"]
MASK_RE = re.compile(r"<([A-Z]{2})>")  # 個人名は <AB> のように伏せてある。会話ごとに普通の名字に置き換える
PERSONA_HEAD = ["あなたのプロフィール:", "あなたは次のような人です。", "あなたについて:", "設定:"]


def rpc(rng):
    people = json.loads((RPC / "interlocutors.json").read_text(encoding="utf-8"))
    for f in sorted((RPC / "dialogues").glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        a, b = d["interlocutors"]
        asst = rng.choice([a, b])
        names = dict(zip([a, b], rng.sample(SURNAMES, 2)))
        turns = []
        for u in d["utterances"]:
            role = "assistant" if u["interlocutor_id"] == asst else "user"
            t = MASK_RE.sub(lambda m: names.get(m.group(1), rng.choice(SURNAMES)), clean(u["text"])).strip()
            if not t:
                continue
            if turns and turns[-1][0] == role:
                turns[-1][1].append(t)
            else:
                turns.append((role, [t]))
        if turns and turns[0][0] == "assistant":  # ユーザーから始める
            turns = turns[1:]
        if len(turns) < 4:
            continue
        sys_part = ""
        if rng.random() < 0.5 and asst in people:
            ps = people[asst]["persona"]
            ps = rng.sample(ps, k=rng.randint(min(3, len(ps)), len(ps)))
            sys_part = f"<|system|>{rng.choice(PERSONA_HEAD)}\n" + "\n".join(ps) + "</s>"
        yield sys_part + "".join(f"<|{r}|>{chr(10).join(ts)}</s>" for r, ts in turns)


BSKY = Path("E:/jp-chat-1b-data/raw_new/bluesky-ja/bluesky_jpn_conversations_v2.parquet")
URL_RE = re.compile(r"https?://\S+")
HANDLE_RE = re.compile(r"@[A-Za-z0-9_.-]+(?:\.[A-Za-z]{2,})?")
PER_ROOT = 3  # 同じ投稿へのリプライから作られた会話は3つまで(最初の投稿の重複を減らす)


def bsky(rng):
    """Bluesky の日本語の会話スレッド(Human-Convs、177万件)。二人だけの会話を使い、最初の投稿者をユーザー側にする。
    URL を含む発話は外し、@ハンドルは消す。表示名(〇〇さん)はハンドルネームなのでそのまま"""
    import pyarrow.parquet as pq
    per_root, seen = {}, set()
    pf = pq.ParquetFile(BSKY)
    for b in pf.iter_batches(batch_size=20000, columns=["messages", "thread_root_id", "author_count"]):
        for r in b.to_pylist():
            if r["author_count"] != 2:
                continue
            root = r["thread_root_id"]
            if per_root.get(root, 0) >= PER_ROOT:
                continue
            ms = r["messages"]
            if any(URL_RE.search(m["content"] or "") for m in ms):
                continue
            first = ms[0]["role"]
            turns = []
            for m in ms:
                t = clean(HANDLE_RE.sub("", m["content"] or "")).strip()
                if not t:
                    break
                turns.append(("user" if m["role"] == first else "assistant", t))
            if len(turns) < 2 or sum(len(t) for _, t in turns) < 15:
                continue
            key = hash(tuple(t for _, t in turns))
            if key in seen:
                continue
            seen.add(key)
            per_root[root] = per_root.get(root, 0) + 1
            yield "".join(f"<|{role}|>{t}</s>" for role, t in turns)


ANSWER_FORMS = ["{a}です。", "{a}です。", "答えは{a}です。", "「{a}」です。", "{a}。", "正解は{a}です。"]


def jaqket(rng):
    qs = []
    for name in ("train_questions.json", "dev1_questions.json", "dev2_questions.json"):
        for line in (JAQ / name).open(encoding="utf-8"):
            r = json.loads(line)
            q, ans = r.get("original_question") or r["question"], r.get("original_answer") or r["answer_entity"]
            if q and ans:
                qs.append((clean(q).strip(), clean(ans).strip()))
    rng.shuffle(qs)
    i = 0
    while i < len(qs):
        k = rng.choice([1, 1, 2, 3, 4])
        forms = lambda a: [f for f in ANSWER_FORMS if not (a[0] in "「『" and "「" in f)]  # 括弧が二重にならないように
        body = "".join(f"<|user|>{q}</s><|assistant|>{rng.choice(forms(a)).format(a=a)}</s>" for q, a in qs[i:i + k])
        i += k
        yield "<|system|><|mode_assistant|></s>" + body


SOURCES = {"rpc": rpc, "asst-jaqket": jaqket, "bsky": bsky}


def main(names=()):
    for name, fn in SOURCES.items():
        if not names or name in names:
            write(name, fn(random.Random(name)))


def show():
    for name, fn in SOURCES.items():
        it = fn(random.Random(1))
        for _ in range(2):
            print(f"===== {name}\n{next(it)[:900]}\n")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "show"]
    show() if "show" in sys.argv else main(args)
