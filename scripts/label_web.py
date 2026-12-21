"""FineWeb-2 の文書を Gemma に採点させる(選別器の学習用の正解データ)。

  python scripts/label_web.py --n 4000            # 8360 番の Gemma(一時サーバー)に投げる
  python scripts/label_web.py --n 5 --show        # 試しに数件、結果を表示

出力: data/label/fw_labels.jsonl(1行1文書。途中で止めても続きから)
採点の項目(すべて整数):
  quality     0-5  文章として読む価値(広告・定型文・一覧・壊れた文は低い)
  dialog      0-5  会話・セリフ・話し言葉の多さ
  narrative   0-5  物語・体験の語りの度合い
  expressive  0-5  表現の豊かさ(語彙・感情・描写・個性)
  casual      0-4  くだけ具合(0 堅い文章語 … 4 友達との雑談・ネットスラング)
  polite      0-2  です・ます(0 常体、1 混在、2 敬体)
  genre       日記・ブログ / 会話・掲示板 / 小説・物語 / 解説・ハウツー / ニュース・報道 /
              広告・商品 / 一覧・定型 / その他
"""
from __future__ import annotations

import argparse
import json
import random
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
SHARDS = sorted((ROOT / "data" / "raw" / "fineweb2-jpn" / "data" / "jpn_Jpan" / "train").glob("*.parquet"))
OUT = ROOT / "data" / "label" / "fw_labels.jsonl"
URL = "http://127.0.0.1:8360/v1/chat/completions"
MAX_CHARS = 1500

GENRES = ["日記・ブログ", "会話・掲示板", "小説・物語", "解説・ハウツー", "ニュース・報道", "広告・商品", "一覧・定型", "その他"]

SCHEMA = {
    "type": "object",
    "properties": {
        "quality": {"type": "integer", "minimum": 0, "maximum": 5},
        "dialog": {"type": "integer", "minimum": 0, "maximum": 5},
        "narrative": {"type": "integer", "minimum": 0, "maximum": 5},
        "expressive": {"type": "integer", "minimum": 0, "maximum": 5},
        "casual": {"type": "integer", "minimum": 0, "maximum": 4},
        "polite": {"type": "integer", "minimum": 0, "maximum": 2},
        "genre": {"type": "string", "enum": GENRES},
    },
    "required": ["quality", "dialog", "narrative", "expressive", "casual", "polite", "genre"],
}

INSTR = """あなたは日本語の文章を評価する採点者です。以下の文章(Web から集めたもの、途中で切れていることがある)を読み、項目ごとに整数で採点して JSON で答えてください。

- quality (0-5): 文章として読む価値。人が書いた自然でまとまった文章なら高い。広告、定型文、メニュー・一覧、機械翻訳調、文字化けや断片は低い。内容の専門性や正しさは問わない。
- dialog (0-5): 会話・セリフ・話し言葉の多さ。0 = まったくない、5 = ほぼ会話か話し言葉。
- narrative (0-5): 物語や体験を語っている度合い。0 = 情報の羅列、5 = 物語・体験談そのもの。
- expressive (0-5): 表現の豊かさ。語彙、感情の表現、描写、書き手の個性。平板で無個性なら低い。
- casual (0-4): くだけ具合。0 = 論文・公文書、2 = 普通のブログ、4 = 友達との雑談・ネットスラング。
- polite (0-2): 0 = 常体(だ・である)、1 = 混在、2 = 敬体(です・ます)。
- genre: 次のどれか: """ + "、".join(GENRES) + """

性的な内容や乱暴な言葉があっても、それだけで点を下げないでください。文章の質と性質だけを見てください。

文章:
<<<
{text}
>>>"""


def sample_docs(n: int, seed: int = 0):
    """各シャードの行グループから均等に抜く(同じ seed なら同じ文書)"""
    rng = random.Random(seed)
    picks = []
    per = n // len(SHARDS) + 1
    for s in SHARDS:
        pf = pq.ParquetFile(s)
        rgs = list(range(pf.num_row_groups))
        rng.shuffle(rgs)
        got = 0
        for rg in rgs:
            rows = pf.read_row_group(rg, columns=["id", "url", "text"]).to_pylist()
            for r in rng.sample(rows, min(len(rows), 40)):
                picks.append(r)
                got += 1
                if got >= per:
                    break
            if got >= per:
                break
    rng.shuffle(picks)
    return picks[:n]


def ask(text: str) -> dict:
    body = {
        "messages": [{"role": "user", "content": INSTR.replace("{text}", text[:MAX_CHARS])}],
        "temperature": 0.0, "max_tokens": 200,
        "response_format": {"type": "json_schema", "json_schema": {"name": "score", "schema": SCHEMA}},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        out = json.loads(r.read())
    return json.loads(out["choices"][0]["message"]["content"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=4000)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--show", action="store_true")
    a = p.parse_args()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if OUT.exists():
        done = {json.loads(l)["id"] for l in OUT.open(encoding="utf-8")}
    docs = [d for d in sample_docs(a.n) if d["id"] not in done]
    print(f"採点済み {len(done)}、これから {len(docs)}", flush=True)
    lock = threading.Lock()
    f = OUT.open("a", encoding="utf-8")
    count = [0]

    def work(d):
        try:
            s = ask(d["text"])
        except Exception as e:  # 1件の失敗で全体を止めない
            print("失敗:", d["id"], type(e).__name__, str(e)[:100], flush=True)
            return
        rec = dict(id=d["id"], url=d["url"], **s)
        with lock:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            count[0] += 1
            if a.show:
                print(json.dumps(rec, ensure_ascii=False), "|", d["text"][:150].replace("\n", "⏎"), flush=True)
            elif count[0] % 100 == 0:
                print(f"{count[0]} / {len(docs)}", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, docs))
    f.close()
    print("終了", flush=True)


if __name__ == "__main__":
    main()
