"""LLM-jp のアシスタント向けデータを学習用テキストにする。キャラクタータグの代わりに <|mode_assistant|> を付ける。

  python scripts/prep_assistant.py          # data/text/asst-* に書き出す
  python scripts/prep_assistant.py show     # 各データの例を1件ずつ表示

形:
  <|system|><|mode_assistant|>(短いシステム文があることも)</s><|user|>…</s><|assistant|>…</s>…
ツール呼び出し(仮の形。PLAN の「ツール呼び出しの形式」が決まったら合わせる):
  <|system|><|mode_assistant|></s><|available_tools|>[{"name":…,"description":…,"parameters":{…}}]</s>
  <|user|>…</s><|tool_calls|><|tool_call|>{"name":…,"arguments":{…}}<|tool_call_end|></s>
  <|tool_results|>{…}</s><|assistant|>…</s>

- 4.1-thinking-sft-data は思考(analysis)を捨て、最終応答(final)だけを使う。LLM-jp と名乗る応答は捨てる
- ツールのデータは、英語の長い業務規程(developer の instructions)が付いたものを捨てる
- oasst1 は oasst2 と重なるので、最初の発言が同じものを捨てる
- llm-jp-instructions(-jculture) は評価用に取っておき、ここでは使わない
"""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).parent))
from prep_text import clean, write  # noqa: E402

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
TAG = "<|mode_assistant|>"
SYSTEMS = [  # 3割の会話にだけ付ける(残りはタグだけ)
    "あなたは親切なアシスタントです。", "ユーザーの質問に分かりやすく答えてください。", "丁寧に、正確に答えてください。",
    "簡潔に答えてください。", "あなたは物知りなアシスタントです。分からないことは分からないと言ってください。",
]
JA_RE = re.compile(r"[ぁ-んァ-ヶ]")
SELF_RE = re.compile(r"LLM-jp|OpenAI|ChatGPT|Qwen|calm3|CyberAgent|アリババ|Alibaba", re.I)


def system(rng: random.Random) -> str:
    return f"<|system|>{TAG}{rng.choice(SYSTEMS) if rng.random() < 0.3 else ''}</s>"


def turns_doc(turns, rng) -> str | None:
    """turns: [(role, text)]。user と assistant が交互で、日本語で、名乗りがないものだけ"""
    out = [system(rng)]
    prev = None
    for role, text in turns:
        text = clean(text or "").strip()
        if not text or role == prev or role not in ("user", "assistant"):
            return None
        if role == "assistant" and SELF_RE.search(text):
            return None
        out.append(f"<|{role}|>{text}</s>")
        prev = role
    if len(out) < 3 or prev != "assistant" or not JA_RE.search("".join(out)):
        return None
    return "".join(out)


def jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def oasst(rng):
    seen = set()
    for name in ("llmjp-oasst2-ja/oasst2-33k-ja.jsonl", "llmjp-oasst1-ja/oasst1-21k-ja.jsonl"):
        for r in jsonl(RAW / name):
            # oasst1 は {"from": "human"/"gpt", "value"} の形
            c = [(m.get("role") or {"human": "user", "gpt": "assistant"}.get(m.get("from")), m.get("content", m.get("value")))
                 for m in r["conversations"]]
            key = hash(tuple(c))  # 枝分かれした会話は別物として残し、oasst1 と oasst2 で完全に同じものだけ捨てる
            if key in seen:
                continue
            seen.add(key)
            if d := turns_doc(c, rng):
                yield d


def magpie(rng):
    for r in jsonl(RAW / "llmjp-magpie/magpie-sft-v1.0.jsonl"):
        if d := turns_doc([(m["role"], m["content"]) for m in r["conversations"]], rng):
            yield d


def text_of(m) -> str:
    return "".join(c.get("text", "") for c in m["content"] if isinstance(c, dict))


def calm3(rng):
    for sub in ("multiturn_calm3", "random_to_fixed_multiturn_calm3"):
        for f in sorted((RAW / "llmjp-sft41" / sub).glob("*.parquet")):
            for r in pq.read_table(f).to_pylist():
                ms = json.loads(r["messages"])
                turns = [(m["role"], text_of(m)) for m in ms
                         if m["role"] == "user" or (m["role"] == "assistant" and m.get("channel") == "final")]
                if d := turns_doc(turns, rng):
                    yield d


def compact_tool(t) -> dict:
    p = t.get("parameters") or {}
    props = {k: (v.get("type", "string") if isinstance(v, dict) else "string")
             for k, v in (p.get("properties") or {}).items()}
    out = {"name": t["name"], "description": (t.get("description") or "")[:200]}
    if props:
        out["parameters"] = props
    return out


def tools(rng):
    for f in sorted((RAW / "llmjp-sft41" / "nemotron_agentic_mix_v0.1.1_ja").glob("*.parquet")):
        for r in pq.read_table(f).to_pylist():
            ms = json.loads(r["messages"])
            defs, ok, out = [], True, []
            for m in ms:
                role = m["role"]
                if role == "developer":
                    for c in m["content"]:
                        if c.get("instructions"):
                            ok = False
                        for grp in (c.get("tools") or {}).values():
                            defs += [compact_tool(t) for t in grp.get("tools", [])]
                elif role == "user":
                    out.append(f"<|user|>{clean(text_of(m)).strip()}</s>")
                elif role == "assistant" and m.get("channel") == "commentary" and m.get("recipient", "").startswith("functions."):
                    try:
                        args = json.loads(text_of(m) or "{}")
                    except json.JSONDecodeError:
                        ok = False
                        break
                    call = json.dumps({"name": m["recipient"][10:], "arguments": args}, ensure_ascii=False)
                    out.append(f"<|tool_calls|><|tool_call|>{call}<|tool_call_end|></s>")
                elif role == "tool":
                    out.append(f"<|tool_results|>{text_of(m).strip()}</s>")
                elif role == "assistant" and m.get("channel") == "final":
                    t = clean(text_of(m)).strip()
                    if SELF_RE.search(t):
                        ok = False
                    out.append(f"<|assistant|>{t}</s>")
            if not ok or not defs or not out or not out[-1].startswith("<|assistant|>") or not JA_RE.search(out[-1]):
                continue
            # 同じ発話者が続く所(ツールを並べて呼ぶ所)はそのまま残す
            yield (f"<|system|>{TAG}</s><|available_tools|>{json.dumps(defs, ensure_ascii=False)}</s>" + "".join(out))


# ---------------------------------------------------------------- glaive 形式のツール呼び出し(日本語訳)

RAW_NEW = Path("E:/jp-chat-1b-data/raw_new")
CALL_RE = re.compile(r"<functioncall>\s*(.*?)\s*(?:<\|endoftext\|>|</functioncall>|$)", re.S)


def json_objects(text: str) -> list:
    """システム文に並んだ関数定義(JSON)を順に取り出す"""
    dec, out, i = json.JSONDecoder(), [], 0
    while (i := text.find("{", i)) >= 0:
        try:
            obj, end = dec.raw_decode(text, i)
        except json.JSONDecodeError:
            i += 1
            continue
        if isinstance(obj, dict) and "name" in obj:
            out.append(obj)
        i = end
    return out


def parse_call(body: str) -> dict | None:
    """{"name": …, "arguments": '{…}'}(引数が単引用符の文字列)も読む"""
    body = re.sub(r"\"arguments\":\s*'(.*)'\s*}\s*$", r'"arguments": \1}', body.strip(), flags=re.S)
    try:
        c = json.loads(body)
        args = c.get("arguments", {})
        if isinstance(args, str):
            args = json.loads(args or "{}")
    except (json.JSONDecodeError, AttributeError):
        return None
    if not isinstance(c, dict) or not c.get("name") or not isinstance(args, dict):
        return None
    return {"name": c["name"], "arguments": args}


def glaive_doc(system: str, turns: list[tuple[str, str]]) -> str | None:
    """turns: (user / gpt / tool, 本文)。関数の定義がない会話は使わない(普通のアシスタント会話は他に十分ある)"""
    defs = [compact_tool(t) for t in json_objects(system)]
    if not defs:
        return None
    out = []
    for role, text in turns:
        text = (text or "").replace("<|endoftext|>", "").strip()
        if role == "user":
            out.append(f"<|user|>{clean(text)}</s>")
        elif role == "tool":
            out.append(f"<|tool_results|>{text}</s>")
        elif role == "gpt":
            m = CALL_RE.search(text)
            pre = clean(text[: m.start()] if m else text).strip()
            if pre:
                if SELF_RE.search(pre):
                    return None
                out.append(f"<|assistant|>{pre}</s>")
            if m:
                call = parse_call(m.group(1))
                if call is None:
                    return None
                out.append(f"<|tool_calls|><|tool_call|>{json.dumps(call, ensure_ascii=False)}<|tool_call_end|></s>")
    if not out or not out[-1].startswith("<|assistant|>") or not JA_RE.search(out[-1]):
        return None
    return f"<|system|>{TAG}</s><|available_tools|>{json.dumps(defs, ensure_ascii=False)}</s>" + "".join(out)


def glaive(rng):
    """nappa0326/glaive-function-calling-v2-sharegpt-japanese(MIT、11.3万件、機械翻訳)。同じ依頼と関数の組は1つに"""
    seen = set()
    for f in sorted((RAW_NEW / "tool-glaive-ja" / "data").glob("*.parquet")):
        for r in pq.read_table(f, columns=["conversations"]).to_pylist():
            cv = r["conversations"]
            if not cv or cv[0]["from"] != "system":
                continue
            turns = [("user" if m["from"] == "human" else m["from"], m["value"]) for m in cv[1:]]
            key = hash((cv[0]["value"][:300], turns[0][1] if turns else ""))
            if key in seen:
                continue
            seen.add(key)
            if d := glaive_doc(cv[0]["value"], turns):
                yield d


def datapilot(rng):
    """DataPilot/Function-Calling-Japanese-Dataset(ODC-By、7,000件、DeepSeek V3.2 で翻訳)"""
    path = RAW_NEW / "tool-datapilot-ja" / "cleaned_function_calling_ja.jsonl"
    for line in path.open(encoding="utf-8"):
        ms = json.loads(line)["messages"]
        if not ms or ms[0]["role"] != "system":
            continue
        turns = [({"assistant": "gpt"}.get(m["role"], m["role"]), m["content"]) for m in ms[1:]]
        if d := glaive_doc(ms[0]["content"], turns):
            yield d


SOURCES = {"asst-oasst": oasst, "asst-magpie": magpie, "asst-calm3": calm3, "asst-tools": tools,
           "asst-glaive": glaive, "asst-datapilot": datapilot}


def main(names=()):
    for name, fn in SOURCES.items():
        if names and name not in names:
            continue
        docs = list(fn(random.Random(name)))
        random.Random(0).shuffle(docs)
        write(name, docs)


def show():
    for name, fn in SOURCES.items():
        d = next(iter(fn(random.Random(1))))
        print(f"===== {name}\n{d[:1500]}\n")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "show"]
    show() if "show" in sys.argv else main(args)
