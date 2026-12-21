"""data/raw の各データセットを、学習用のテキストに整える。

  python scripts/prep_text.py            # 全部
  python scripts/prep_text.py rp- aozora # 名前の一部で絞る

出力: data/text/<名前>/part-NNNN.txt(1ファイル約32MB)
各文書は "<s>" + 本文 + "</s>"。会話は Sarashina 式のチャット形式
(<|system|>…</s><|user|>…</s><|assistant|>…</s>)で書く。
文書の区切りは <s>(id 1)。会話では </s> が発話の区切りにも使われるため。
本文に特殊トークンと同じ文字列があれば消す(llama-tokenize が特殊トークンとして読むため)。
"""
from __future__ import annotations

import ast
import gzip
import io
import json
import re
import sys
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "text"
PART_BYTES = 32 << 20

SPECIAL_RE = re.compile(r"<\|[a-z_0-9]+\|>|</?s>|<unk>|<pad>|<mask>|<cls>|<sep>")


def clean(s: str | None) -> str:
    s = SPECIAL_RE.sub("", s or "")
    return s.replace("\r\n", "\n").replace("\r", "\n").strip()


def chat(messages: list[tuple[str, str]]) -> str:
    tag = {"system": "<|system|>", "user": "<|user|>", "assistant": "<|assistant|>"}
    turns = [(r, clean(c)) for r, c in messages]
    turns = [(r, c) for r, c in turns if c]
    if sum(r != "system" for r, _ in turns) < 2:
        return ""
    return "".join(f"{tag[r]}{c}</s>" for r, c in turns)


# ---------------------------------------------------------------- 読み込み

def jsonl(path: Path):
    if path.suffix == ".zst":
        import zstandard
        f = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(open(path, "rb")), encoding="utf-8")
    elif path.suffix == ".gz":
        f = gzip.open(path, "rt", encoding="utf-8")
    else:
        f = open(path, encoding="utf-8")
    with f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def parquet(path: Path):
    pf = pq.ParquetFile(path)
    for i in range(pf.num_row_groups):
        yield from pf.read_row_group(i).to_pylist()


# ---------------------------------------------------------------- 青空文庫

def modern(meta) -> bool:
    """新字新仮名の作品だけ使う(旧仮名は口調が古くなる)"""
    if isinstance(meta, str):
        try:
            meta = ast.literal_eval(meta)
        except (ValueError, SyntaxError):
            return "新字新仮名" in meta
    return meta.get("文字遣い種別") == "新字新仮名"


def aozora():
    for r in jsonl(RAW / "aozorabunko-clean" / "aozorabunko-dedupe-clean.jsonl.gz"):
        t = clean(r["text"])
        if len(t) > 200 and modern(r["meta"]):
            yield t


def aozora_chats():
    """作品ごとのセリフのやりとり。1つのやりとりを「」の行で書き、やりとりの間は空行"""
    for r in jsonl(RAW / "aozorabunko-chats" / "aozorabunko-dedupe-clean-chats.jsonl.zst"):
        if not modern(r["meta"]):
            continue
        blocks = []
        for ex in r["chats"]:
            lines = [clean(x) for x in ex]
            lines = [x for x in lines if x]
            if len(lines) >= 2:
                blocks.append("\n".join(f"「{x}」" for x in lines))
        if blocks:
            yield "\n\n".join(blocks)


def multiturn_aozora():
    for r in parquet(RAW / "multiturn-conv-from-aozora" / "data" / "train-00000-of-00001.parquet"):
        # system は「セリフのみ出力せよ」という生成用の指示なので捨てる
        yield chat([(m["role"], m["content"]) for m in r["messages"] if m["role"] != "system"])


# ---------------------------------------------------------------- ロールプレイ掲示板

def forum_doc(r) -> str:
    """募集文と投稿。投稿者は登場順に A, B, C… と書く"""
    names: dict[str, str] = {}

    def who(p):
        if p not in names:
            names[p] = chr(ord("A") + len(names)) if len(names) < 26 else "?"
        return names[p]

    parts = [f"【{clean(r.get('title'))}】", f"{who(r['first_poster'])}: {clean(r['first_post'])}"]
    for p in r["posts"]:
        c = clean(p["post_content"])
        if c:
            parts.append(f"{who(p['poster'])}: {c}")
    return "\n\n".join(parts) if len(parts) >= 4 else ""


def jp_roleplay():
    for f in sorted((RAW / "jp-roleplay").glob("*.jsonl")):
        for r in jsonl(f):
            yield forum_doc(r)


RPD = RAW / "jp-roleplay-dialogues"


def rpd_filtered():
    for r in jsonl(RPD / "Japanese-Roleplay-Dialogues-Filtered.jsonl"):
        yield forum_doc(r)


def rpd_original():
    """Filtered に入っていない残り"""
    seen = {r["id"] for r in jsonl(RPD / "Japanese-Roleplay-Dialogues-Filtered.jsonl")}
    for r in jsonl(RPD / "Japanese-Roleplay-Dialogues-Original.jsonl"):
        if r["id"] not in seen:
            yield forum_doc(r)


# ---------------------------------------------------------------- 会話データ

ROLE = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant"}


def bluemoon_aratako():
    for r in jsonl(RAW / "bluemoon-ja-aratako" / "Bluemoon_Top50MB_Sorted_Fixed_ja.jsonl"):
        # system は英語の RP 指示なので捨てる
        yield chat([(ROLE[m["from"]], m["value"]) for m in r.get("translated_conversations") or []
                    if m["from"] in ROLE])


def bluemoon_joujiboi():
    for r in parquet(RAW / "bluemoon-ja-joujiboi" / "data" / "train-00000-of-00000.parquet"):
        yield chat([(ROLE[m["from"]], m["value"]) for m in json.loads(r["conversation"]) if m["from"] in ROLE])


def aratako_rp(name: str):
    """設定(世界・場面・人物・口調)を system に書き、会話をチャット形式で続ける"""
    for r in parquet(RAW / name / "data" / "train-00000-of-00001.parquet"):
        sys_txt = (f"世界観: {clean(r['world_setting'])}\n場面: {clean(r['scene_setting'])}\n"
                   f"ユーザーの人物: {clean(r['user_setting'])}\nあなたの人物: {clean(r['assistant_setting'])}\n"
                   f"口調: {clean(r['dialogue_tone'])}")
        yield chat([("system", sys_txt)] + [(m["role"], m["content"]) for m in r["conversations"]])


def rp_10turns():
    for r in jsonl(RAW / "rp-10turns-nemotron" / "Synthetic-JP-10-Turns-Roleplay-Dialogues-Nemotron-4-1k.jsonl"):
        yield chat([(m["role"], m["content"]) for m in r["messages"]])


ACK_RE = re.compile(r"^(はい、)?(承知|かしこまり|了解)[^\n]*\n+(\*\*\*+\n+)?")


def glm_writing(name: str):
    """依頼文 → 物語。英語の思考部分と「承知いたしました」の前置きは捨てる"""
    for r in jsonl(RAW / name / "dataset.jsonl"):
        msgs = r["messages"]
        user = [m["content"] for m in msgs if m["role"] == "user"]
        a = msgs[-1]["content"] if msgs[-1]["role"] == "assistant" else ""
        if "</think>" in a:
            a = a[a.rfind("</think>") + len("</think>"):]
        a = ACK_RE.sub("", a.strip())
        if user and len(a) > 500:
            yield chat([("user", user[0]), ("assistant", a)])


# ---------------------------------------------------------------- 日本語オープンコンテンツデータセット(権利者の許諾つき)

NARRATOR = {"", "narration", "ナレーション", "地の文", "主人公", "モノローグ"}


def script(lines: list[tuple[str, str]]) -> str:
    """台本の形: セリフは 名前「…」、地の文はそのまま"""
    out = []
    for who, text in lines:
        t = clean(text)
        if not t:
            continue
        if who in NARRATOR or t.startswith(("「", "『", "（", "(")):
            out.append(t)
        else:
            out.append(f"{who}「{t}」")
    return "\n".join(out) if len(out) >= 5 else ""


def rosebleu():
    for f in sorted((RAW / "rosebleu").glob("*/*.jsonl")):
        rows = sorted(jsonl(f), key=lambda r: r["index"])
        yield script([(r["speaker"], r["utterance"]) for r in rows])


def charconv():
    for f in sorted((RAW / "charconv").glob("*.jsonl")):
        yield script([("" if r["name"] == "narration" else ("わたし" if r["name"] == "player" else r["name"]),
                       r["text"]) for r in jsonl(f)])


def ojousama():
    """一問一答 200 件。10 件ずつ1つの会話にまとめる(GPT-3.5 で作り直した版は使わない)"""
    rows = list(jsonl(RAW / "ojousama" / "ojousamatalkscript200.jsonl"))
    for i in range(0, len(rows), 10):
        msgs = []
        for r in rows[i:i + 10]:
            msgs += [("user", r["prompt"].replace("->", "").strip()), ("assistant", r["completion"].strip())]
        yield chat(msgs)


SOURCES = {
    "rosebleu": rosebleu,
    "charconv": charconv,
    "ojousama": ojousama,
    "aozora": aozora,
    "aozora-chats": aozora_chats,
    "multiturn-aozora": multiturn_aozora,
    "jp-roleplay": jp_roleplay,
    "rpd-filtered": rpd_filtered,
    "rpd-original": rpd_original,
    "bluemoon-aratako": bluemoon_aratako,
    "bluemoon-joujiboi": bluemoon_joujiboi,
    "rp-sfw-dsv3": lambda: aratako_rp("rp-sfw-dsv3"),
    "rp-nsfw-dsv3": lambda: aratako_rp("rp-nsfw-dsv3"),
    "rp-sfw-dsr1": lambda: aratako_rp("rp-sfw-dsr1"),
    "rp-nsfw-dsr1": lambda: aratako_rp("rp-nsfw-dsr1"),
    "rp-10turns": rp_10turns,
    "glm46": lambda: glm_writing("nsfw-writing-glm46"),
    "glm46-v2": lambda: glm_writing("nsfw-writing-glm46-v2"),
}


def write(name: str, docs):
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("part-*.txt"):  # このスクリプトが前回書いた出力だけを置き換える
        old.unlink()
    from nsfw_filter import is_blocked  # 性的な描写と未成年を示す語が近くにある文書は、どのデータでも書き出さない
    part, buf, size, n, chars, blocked = 0, [], 0, 0, 0, 0
    for d in docs:
        if not d:
            continue
        if is_blocked(d):
            blocked += 1
            continue
        s = f"<s>{d}</s>"
        buf.append(s)
        size += len(s.encode("utf-8"))
        n += 1
        chars += len(d)
        if size >= PART_BYTES:
            (out / f"part-{part:04d}.txt").write_text("".join(buf), encoding="utf-8", newline="\n")
            part, buf, size = part + 1, [], 0
    if buf:
        (out / f"part-{part:04d}.txt").write_text("".join(buf), encoding="utf-8", newline="\n")
    print(f"{name:20s} 文書 {n:8,d}  文字 {chars / 1e6:8.1f}M  外した {blocked:,d}", flush=True)


if __name__ == "__main__":
    flt = sys.argv[1:]
    for name, fn in SOURCES.items():
        if flt and not any(f in name for f in flt):
            continue
        write(name, fn())
