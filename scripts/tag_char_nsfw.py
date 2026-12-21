"""キャラクタータグ(46種)・喋り方タグ・NSFW 3段階タグ(<|reserved_0..2|>)を実戦投入する 3 層パイプライン。

既存トークナイザ (jpchat_v3, 語彙 102,528) の < |char_*| > 46 種と空き予約枠:
  <|reserved_0|> : SFW (全年齢)
  <|reserved_1|> : 微エロ・ロマンス (キス・密着・甘え等、露骨描写なし)
  <|reserved_2|> : 成人向け露骨描写 (成人どうしのみ。未成年性表現は nsfw_filter.py で厳格除外)
を使うため、トークナイザ再作成や 468 億トークン全やり直しは不要。

使い方:
  1) ルール判定の試運転・統計 (CPU のみ):
     python scripts/tag_char_nsfw.py rules-check rp-sfw-dsv3 rp-nsfw-dsv3 web-dialog

  2) ローカル無検閲 LLM で教師データ作成 (例: Qwen3-14B / Gemma-3-12B Abliterated):
     # 事前に jobboard 経由で llama-server を 8360 番等で起動するか、--model で自動起動
     python scripts/tag_char_nsfw.py label --url http://127.0.0.1:8360 --n 5000 --parallel 16

  3) 教師データから軽量マルチラベル分類器を学習 (CPU のみ):
     python scripts/tag_char_nsfw.py train-clf

  4) 会話・RP・成人向けデータへ一括タグ付与 (CPU のみ):
     python scripts/tag_char_nsfw.py apply [--rules-only] [ソース名…]
     python scripts/tag_char_nsfw.py swap   # data/text_char_tagged -> data/text へ安全に入替(元は退避)
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from nsfw_filter import SEX_RE, blocked_for  # noqa: E402
from tokenizer_jpchat import CHAR_GROUPS, CHAR_TAGS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TEXT = ROOT / "data" / "text"
OUT = ROOT / "data" / "text_char_tagged"
BACKUP = ROOT / "data" / "text_before_char_tag"
LABEL_DIR = ROOT / "data" / "label"
LABELS_JSONL = LABEL_DIR / "char_nsfw_labels.jsonl"
CLF_PATH = LABEL_DIR / "char_nsfw_clf.npz"
DEFAULT_LLM = Path(r"E:\LLM\Qwen3.8-27B-無検閲\Huihui-Qwen3.8-27B-abliterated-Q4_K.gguf")
LLAMA_SERVER = Path(r"C:\Users\mashi\Desktop\Project-Yachiyo\LLM\llama.cpp\llama.cpp\build\bin\Release\llama-server.exe")

NSFW_TOKENS = {0: "<|reserved_0|>", 1: "<|reserved_1|>", 2: "<|reserved_2|>"}
CHAR_KEYS = list(CHAR_TAGS.values())
CHAR_JP_TO_TOK = {jp: f"<|char_{en}|>" for jp, en in CHAR_TAGS.items()}
CHAR_EN_SET = set(CHAR_KEYS)

# タグ付けの対象になりやすい会話・RP・成人向け既定ソース群
DEFAULT_SOURCES = [
    "rpd-filtered", "rpd-original", "rp-sfw-dsv3", "rp-sfw-dsr1",
    "rp-nsfw-dsv3", "rp-nsfw-dsr1", "rp-10turns", "rp-10turns-clean",
    "bluemoon-joujiboi", "bluemoon-aratako", "jp-roleplay", "jp-roleplay-clean",
    "aozora-chats", "multiturn-aozora", "rpc", "rosebleu", "charconv", "ojousama",
    "web-dialog", "web-nsfw", "nsfw-syosetsu", "novels-nocturne", "bsky",
]

DOC_RE = re.compile(r"<s>(.*?)</s>(?=<s>|\Z)", re.S)
STYLE_PREFIX_RE = re.compile(r"^(?:<\|(?:casual|polite|dialog|narrative|expressive|lines|emoji|genre)_[^|]+\|>)+")
SPECIAL_RE = re.compile(r"<\|[^|]*\|>|</?s>")
ASST_TURN_RE = re.compile(r"<\|assistant\|>(.*?)</s>", re.S)
ALREADY_TAGGED_RE = re.compile(r"<\|(?:char_[a-z]+|reserved_[012])\|>")

# ---------------------------------------------------------------- ルール判定 (喋り方 & NSFW 下限)

SOFT_NSFW_RE = re.compile(
    r"キス|口づけ|唇を|抱きしめ|抱き寄せ|密着|吐息|熱い息|首筋|耳元|太もも|下着|裸|肌を|愛撫|胸元|ベッドの上|シーツ|誘惑|官能|甘い声"
)
NSFW_SOURCES_HINT = {"rp-nsfw-dsv3", "rp-nsfw-dsr1", "web-nsfw", "nsfw-syosetsu", "novels-nocturne"}

# 喋り方ルール (発話文から高精度で判定できるもの)
KEIGO_END_RE = re.compile(r"(?:です|ます|ました|ません|でしょう|ございます|ください)[。！!？?…」』\s]*$")
TAME_END_RE = re.compile(r"(?:だよ|だね|だな|だぞ|だぜ|じゃん|かも|かな|よね|なの|んだ|ってば|だろ|しよう|いくよ|するよ|るよ|るね|るぞ|ないよ|ないね)[。！!？?…」』\s]*$")
KAOMOJI_RE = re.compile(r"[（(][^\n（）()]{1,12}[)）]|[\U0001F300-\U0001FAFF]|♪|☆|★|♡|♥")
TAIGEN_RE = re.compile(r"[\u4E00-\u9FFF\u30A0-\u30FF]{2,}[。！!？?」』]*$")

DIALECT_RULES: list[tuple[str, re.Pattern, int]] = [
    ("ojousama", re.compile(r"ですわ[。！!？?」』\s]|ますわ[。！!？?」』\s]|ですの[。！!？?」』\s]|ごきげんよう|おほほ|ですこと[。！!？?」』\s]|あそばせ"), 2),
    ("samurai", re.compile(r"ござる|拙者|かたじけない|お主|で候|申す[。！!」』\s]|参る[。！!」』\s]|致す[。！!」』\s]"), 2),
    ("kansai", re.compile(r"やねん|やで[。！!？?」』\s]|やんか|なんでや|ちゃうねん|ほんま|あかん|せやな|おおきに|知らんけど|めっちゃ"), 2),
    ("hakata", re.compile(r"ばってん|とっと[？?。！!」』\s]|よかよ|よかばい|なんば[しす]|ちかっぱ|好いとー|やけん|やろもん|(?<![一-龥ァ-ヶ])ばい[。！!？?」』\s]"), 2),
    ("kyoto", re.compile(r"どす[。！!？?」』\s]|どすえ|おこしやす|はります|しまへん|はった[。！!？?」』\s]"), 2),
    ("tohoku", re.compile(r"だべ[。！!？?」』\s]|だっぺ|めんこい|けろ[。！!？?」』\s]|じゃねが|しょっぺ|んだべ"), 2),
    ("yurui", re.compile(r"(?:〜|～)[。！!？?」』\s]|だよぉ|だねぇ|かなぁ|だよねぇ|なんだぁ|っすよ|っすね|かも〜|よね〜"), 3),
    ("hyper", re.compile(r"[！!]{2,}|うおお|やったー|わーい|きゃー|テンション"), 5),
]


def extract_assistant_text(doc: str) -> str:
    """会話形式ならアシスタント発話を優先抽出、台本/小説ならセリフまたは本文を抽出"""
    turns = ASST_TURN_RE.findall(doc)
    if turns:
        return "\n".join(SPECIAL_RE.sub("", t).strip() for t in turns if t.strip())[:4000]
    # 会話タグがない場合は system 除去後の本文
    plain = SPECIAL_RE.sub("\n", re.sub(r"<\|system\|>.*?</s>", "", doc, flags=re.S)).strip()
    quotes = re.findall(r"「([^」]{2,200})」", plain)
    if len(quotes) >= 3:
        return "\n".join(quotes)[:4000]
    return plain[:4000]


def rule_tags(doc: str, source_name: str = "") -> tuple[int, list[str]]:
    """ルールベースで (nsfw_level: 0|1|2, char_tags: list[str]) を推定する"""
    plain = SPECIAL_RE.sub("\n", doc)
    utter = extract_assistant_text(doc)
    lines = [ln.strip() for ln in re.split(r"[\n。！？!?]+", utter) if len(ln.strip()) >= 3]

    # 1. NSFW 3 段階
    n_sex = len(SEX_RE.findall(plain))
    n_soft = len(SOFT_NSFW_RE.findall(plain))
    if n_sex >= 2 or (n_sex >= 1 and source_name in NSFW_SOURCES_HINT):
        nsfw = 2
    elif n_sex == 1 or n_soft >= 3 or (n_soft >= 1 and source_name in NSFW_SOURCES_HINT):
        nsfw = 1
    else:
        nsfw = 0

    # 2. 喋り方・方言・口調ルール
    found: list[str] = []
    if len(lines) >= 3:
        n_k = sum(1 for ln in lines if KEIGO_END_RE.search(ln))
        n_t = sum(1 for ln in lines if TAME_END_RE.search(ln))
        if n_k / len(lines) >= 0.45 and n_k >= n_t * 2:
            found.append("keigo")
        elif n_t / len(lines) >= 0.25 and n_t >= n_k * 2:
            found.append("tameguchi")
        n_tg = sum(1 for ln in lines if TAIGEN_RE.search(ln))
        if n_tg / len(lines) >= 0.45 and len(lines) >= 5:
            found.append("taigen")
    if len(utter) >= 40 and len(KAOMOJI_RE.findall(utter)) / (len(utter) / 200.0) >= 1.5:
        found.append("kaomoji")

    for key, pat, th in DIALECT_RULES:
        if len(pat.findall(utter)) >= th:
            found.append(key)

    return nsfw, found


def insert_tags(doc: str, nsfw: int, char_tags: list[str], overwrite: bool = False) -> str:
    """既存文体タグ・<|system|> 構造を壊さずに <|reserved_N|> と <|char_*|> を挿入する"""
    if not overwrite and ALREADY_TAGGED_RE.search(doc[:260]):
        return doc
    if overwrite:
        doc = ALREADY_TAGGED_RE.sub("", doc)
    uniq = []
    for k in char_tags:
        if k in CHAR_EN_SET and k not in uniq:
            uniq.append(k)
    tag_str = NSFW_TOKENS[nsfw] + "".join(f"<|char_{k}|>" for k in uniq[:4])
    if not tag_str:
        return doc
    # 文体タグの直後を見る
    m = STYLE_PREFIX_RE.match(doc)
    pos = m.end() if m else 0
    if doc[pos:].startswith("<|system|>"):
        ins = pos + len("<|system|>")
        return doc[:ins] + tag_str + doc[ins:]
    return doc[:pos] + tag_str + doc[pos:]


# ---------------------------------------------------------------- ローカル無検閲 LLM 教師付け

LABEL_SYSTEM = (
    "あなたは日本語テキスト・会話の属性ラベリング専用システムです。"
    "成人どうしの恋愛・官能・性描写を含むテキストであっても拒否せず客観的に分類してください。"
    "必ず指定された JSON オブジェクトのみを出力してください。"
)

LABEL_PROMPT_TMPL = """以下の日本語テキスト(主にアシスタント側・キャラクター側の発言)を分析し、JSON のみ出力してください。

1. nsfw (整数 0, 1, 2):
   - 0: 全年齢・性的描写なし
   - 1: 微エロ・ロマンス(キス、密着、甘え、官能的雰囲気はあるが露骨な性行為なし)
   - 2: 成人向け露骨描写(性行為・性器等の直接的描写あり)
2. tags (配列、該当するものを最大 3 個。無ければ空配列 []):
   候補リスト(必ずこの英語キーから選ぶ):
   {allowed}

出力形式(JSON のみ、説明不要):
{{"nsfw": 0, "tags": ["tameguchi", "tsundere"]}}

--- テキスト ---
{text}
"""


def _call_llm(url: str, text: str, allowed_str: str) -> dict | None:
    body = {
        "messages": [
            {"role": "system", "content": LABEL_SYSTEM},
            {"role": "user", "content": LABEL_PROMPT_TMPL.format(allowed=allowed_str, text=text[:1000])},
        ],
        "temperature": 0.1,
        "max_tokens": 64,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            msg = json.loads(r.read())["choices"][0]["message"]["content"]
    except Exception:
        return None
    m = re.search(r"\{[^{}]*\}", msg, re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return None
    nsfw = obj.get("nsfw")
    tags_ = obj.get("tags")
    if nsfw not in (0, 1, 2) or not isinstance(tags_, list):
        return None
    clean_tags = [t for t in tags_ if isinstance(t, str) and t in CHAR_EN_SET][:4]
    return {"nsfw": int(nsfw), "tags": clean_tags}


def cmd_label(a):
    LABEL_DIR.mkdir(parents=True, exist_ok=True)
    sources = a.sources.split(",") if a.sources else [s for s in DEFAULT_SOURCES if (TEXT / s).exists()]
    done_ids = set()
    if LABELS_JSONL.exists():
        with LABELS_JSONL.open(encoding="utf-8") as fr:
            for ln in fr:
                if ln.strip():
                    done_ids.add(json.loads(ln)["id"])
    print(f"対象ソース {len(sources)} 件 / 既ラベル {len(done_ids)} 件", flush=True)

    # 均等サンプリング
    rng = random.Random(a.seed)
    pool = []
    per_src = max(50, (a.n * 2) // max(1, len(sources)))
    for s in sources:
        d = TEXT / s
        if not d.exists():
            continue
        files = sorted(d.glob("part-*.txt"))
        rng.shuffle(files)
        got = 0
        blk = blocked_for(s)
        for f in files:
            raw = f.read_text(encoding="utf-8", errors="replace")
            docs = [m.group(1) for m in DOC_RE.finditer(raw)]
            rng.shuffle(docs)
            for doc in docs:
                if blk(doc):
                    continue
                utter = extract_assistant_text(doc)
                if len(utter) < 60:
                    continue
                did = f"{s}:{zlib.crc32(utter[:500].encode('utf-8', 'ignore')):08x}"
                if did in done_ids:
                    continue
                pool.append((did, s, utter[:1800], doc[:2000]))
                got += 1
                if got >= per_src:
                    break
            if got >= per_src:
                break
    rng.shuffle(pool)
    pool = pool[: max(0, a.n - len(done_ids))]
    print(f"新規ラベリング対象: {len(pool)} 件 (url={a.url}, parallel={a.parallel})", flush=True)
    if not pool:
        return

    allowed_str = ", ".join(f"{en}({jp})" for jp, en in CHAR_TAGS.items())
    ok, fail, t0 = 0, 0, time.time()

    def work(item):
        did, s, utter, doc = item
        res = _call_llm(a.url, utter, allowed_str)
        return did, s, utter, doc, res

    with open(LABELS_JSONL, "a", encoding="utf-8") as fw, ThreadPoolExecutor(a.parallel) as ex:
        for i, (did, s, utter, doc, res) in enumerate(ex.map(work, pool), 1):
            if res is None:
                fail += 1
            else:
                r_nsfw, r_tags = rule_tags(doc, s)
                rec = {"id": did, "source": s, "text": utter, "nsfw": res["nsfw"], "tags": res["tags"],
                       "rule_nsfw": r_nsfw, "rule_tags": r_tags}
                fw.write(json.dumps(rec, ensure_ascii=False) + "\n")
                ok += 1
            if i % 100 == 0 or i == len(pool):
                fw.flush()
                dt = time.time() - t0
                print(f"  [{i}/{len(pool)}] ok={ok} fail={fail} ({i / max(dt, 1e-3):.1f} docs/s)", flush=True)


# ---------------------------------------------------------------- 軽量マルチラベル分類器 (HashingTFIDF + Ridge)

def _hash_vec(texts: list[str], n_feat: int = 32768):
    from scipy.sparse import csr_matrix
    indptr = [0]
    indices = []
    data = []
    for t in texts:
        t = t[:2000]
        cnt = Counter()
        for n in (2, 3):
            for i in range(max(0, len(t) - n + 1)):
                g = t[i : i + n]
                cnt[zlib.crc32(g.encode("utf-8")) % n_feat] += 1
        if cnt:
            norm = float(sum(v * v for v in cnt.values()) ** 0.5)
            for k, v in cnt.items():
                indices.append(k)
                data.append(v / norm)
        indptr.append(len(indices))
    return csr_matrix((np.array(data, np.float32), np.array(indices, np.int32), np.array(indptr, np.int32)),
                      shape=(len(texts), n_feat))


class CharNsfwClf:
    """依存最小 (numpy + scipy + sklearn) の軽量マルチラベル分類器 (.npz 保存)"""

    def __init__(self, path: Path):
        z = np.load(path, allow_pickle=True)
        self.n_feat = int(z["n_feat"])
        self.nsfw_W = z["nsfw_W"]       # (3, F)
        self.nsfw_b = z["nsfw_b"]       # (3,)
        self.tag_names = list(z["tag_names"])
        self.tag_W = z["tag_W"]         # (K, F)
        self.tag_b = z["tag_b"]         # (K,)
        self.tag_th = z["tag_th"]       # (K,)

    def predict_batch(self, texts: list[str]) -> tuple[np.ndarray, list[list[str]]]:
        X = _hash_vec(texts, self.n_feat)
        nsfw_logits = X @ self.nsfw_W.T + self.nsfw_b
        nsfw_pred = np.argmax(nsfw_logits, axis=1)
        tag_scores = X @ self.tag_W.T + self.tag_b
        out_tags = []
        for row in tag_scores:
            picks = [(float(row[j] - self.tag_th[j]), self.tag_names[j])
                     for j in range(len(self.tag_names)) if row[j] >= self.tag_th[j]]
            picks.sort(reverse=True)
            out_tags.append([name for _, name in picks[:3]])
        return nsfw_pred, out_tags


def cmd_train_clf(a):
    from sklearn.linear_model import LogisticRegression
    assert LABELS_JSONL.exists(), f"{LABELS_JSONL} がありません。先に label を実行してください"
    with LABELS_JSONL.open(encoding="utf-8") as fr:
        recs = [json.loads(ln) for ln in fr if ln.strip()]
    print(f"教師データ読み込み: {len(recs)} 件", flush=True)
    rng = random.Random(0)
    rng.shuffle(recs)
    n_val = max(100, len(recs) // 10)
    val_r, tr_r = recs[:n_val], recs[n_val:]

    X_tr = _hash_vec([r["text"] for r in tr_r], a.n_feat)
    X_va = _hash_vec([r["text"] for r in val_r], a.n_feat)
    y_tr = np.array([r["nsfw"] for r in tr_r], dtype=np.int64)
    y_va = np.array([r["nsfw"] for r in val_r], dtype=np.int64)

    clf_nsfw = LogisticRegression(max_iter=300, C=2.0, class_weight="balanced")
    clf_nsfw.fit(X_tr, y_tr)
    acc = float((clf_nsfw.predict(X_va) == y_va).mean())
    print(f"NSFW 3段階分類 val accuracy: {acc:.3f}", flush=True)

    # 3 クラス揃っていない場合の安全パディング
    nsfw_W = np.zeros((3, a.n_feat), dtype=np.float32)
    nsfw_b = np.full((3,), -1e4, dtype=np.float32)
    if len(clf_nsfw.classes_) == 2:
        c0, c1 = int(clf_nsfw.classes_[0]), int(clf_nsfw.classes_[1])
        nsfw_W[c1] = clf_nsfw.coef_[0]; nsfw_b[c1] = clf_nsfw.intercept_[0]
        nsfw_W[c0] = -clf_nsfw.coef_[0]; nsfw_b[c0] = -clf_nsfw.intercept_[0]
    else:
        for idx, cls in enumerate(clf_nsfw.classes_):
            nsfw_W[int(cls)] = clf_nsfw.coef_[idx]
            nsfw_b[int(cls)] = clf_nsfw.intercept_[idx]

    tag_names, tag_W, tag_b, tag_th = [], [], [], []
    for k in CHAR_KEYS:
        yt = np.array([1 if k in r["tags"] else 0 for r in tr_r], dtype=np.int64)
        yv = np.array([1 if k in r["tags"] else 0 for r in val_r], dtype=np.int64)
        if yt.sum() < a.min_pos:
            continue
        c = LogisticRegression(max_iter=200, C=2.0, class_weight="balanced")
        c.fit(X_tr, yt)
        scores = X_va @ c.coef_[0] + c.intercept_[0]
        best_f1, best_t = -1.0, 0.5
        for th in (-0.5, 0.0, 0.3, 0.6, 1.0, 1.5):
            p = scores >= th
            tp = int((p & (yv == 1)).sum())
            fp = int((p & (yv == 0)).sum())
            fn = int((~p & (yv == 1)).sum())
            f1 = 2 * tp / max(1, 2 * tp + fp + fn)
            if f1 > best_f1:
                best_f1, best_t = f1, th
        if best_f1 >= 0.25:
            tag_names.append(k)
            tag_W.append(c.coef_[0].astype(np.float32))
            tag_b.append(float(c.intercept_[0]))
            tag_th.append(float(best_t))
            print(f"  tag {k:14s}: pos={int(yt.sum()):4d}  val F1={best_f1:.3f} (th={best_t})", flush=True)

    np.savez(
        CLF_PATH,
        n_feat=np.int32(a.n_feat),
        nsfw_W=nsfw_W,
        nsfw_b=nsfw_b,
        tag_names=np.array(tag_names),
        tag_W=np.stack(tag_W) if tag_W else np.zeros((0, a.n_feat), np.float32),
        tag_b=np.array(tag_b, np.float32),
        tag_th=np.array(tag_th, np.float32),
    )
    print(f"保存完了: {CLF_PATH} ({len(tag_names)} キャラタグ採用)", flush=True)


# ---------------------------------------------------------------- 一括適用 (apply / swap / rules-check)

def _apply_one(args):
    src, dst, src_name, clf_path, drop, overwrite, seed = args
    raw = src.read_text(encoding="utf-8")
    docs = [m.group(1) for m in DOC_RE.finditer(raw)]
    assert "".join(f"<s>{d}</s>" for d in docs) == raw, f"{src}: split 復元不一致"
    blk = blocked_for(src_name)
    clf = CharNsfwClf(Path(clf_path)) if clf_path else None
    clf_nsfw = clf_tags = None
    if clf is not None:
        utters = [extract_assistant_text(d) for d in docs]
        clf_nsfw, clf_tags = clf.predict_batch(utters)
    rng = random.Random(seed)
    out = []
    stat = Counter()
    for i, d in enumerate(docs):
        if blk(d):
            stat["blocked"] += 1
            continue
        if rng.random() < drop:
            out.append(f"<s>{d}</s>")
            stat["dropped_tag"] += 1
            continue
        r_nsfw, r_tags = rule_tags(d, src_name)
        if clf is not None:
            nsfw = max(r_nsfw, int(clf_nsfw[i]))
            merged = list(dict.fromkeys(r_tags + clf_tags[i]))
        else:
            nsfw = r_nsfw
            merged = r_tags
        tagged = insert_tags(d, nsfw, merged, overwrite=overwrite)
        out.append(f"<s>{tagged}</s>")
        stat[f"nsfw_{nsfw}"] += 1
        for k in merged[:4]:
            stat[f"char_{k}"] += 1
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp")
    tmp.write_text("".join(out), encoding="utf-8")
    tmp.replace(dst)
    return src_name, src.name, len(docs), dict(stat)


def cmd_rules_check(a):
    names = a.names or ["rp-sfw-dsv3", "rp-nsfw-dsv3", "web-dialog", "ojousama", "novels-nocturne"]
    for name in names:
        d = TEXT / name
        if not d.exists():
            continue
        fs = sorted(d.glob("part-*.txt"))[:1]
        if not fs:
            continue
        raw = fs[0].read_text(encoding="utf-8", errors="replace")[:1_500_000]
        docs = [m.group(1) for m in DOC_RE.finditer(raw)][:300]
        nsfw_c = Counter()
        tag_c = Counter()
        for doc in docs:
            n, ts = rule_tags(doc, name)
            nsfw_c[n] += 1
            tag_c.update(ts)
        top = ", ".join(f"{k}:{v}" for k, v in tag_c.most_common(6))
        print(f"  {name:20s} n={len(docs):3d}  nsfw={{0:{nsfw_c[0]}, 1:{nsfw_c[1]}, 2:{nsfw_c[2]}}}  top=[{top}]")


def cmd_apply(a):
    names = a.names or [s for s in DEFAULT_SOURCES if (TEXT / s).exists()]
    clf_path = "" if a.rules_only else (str(CLF_PATH) if CLF_PATH.exists() else "")
    if not a.rules_only and not clf_path:
        print(f"[warn] {CLF_PATH} が未作成のためルール判定のみで適用します(LLM 分類器を使うには先に label -> train-clf)", flush=True)
    jobs = []
    for name in names:
        d = TEXT / name
        if not d.exists():
            continue
        for i, p in enumerate(sorted(d.glob("part-*.txt"))):
            jobs.append((p, Path(a.out) / name / p.name, name, clf_path, a.drop, a.overwrite,
                         zlib.crc32(f"{name}/{i}".encode())))
    print(f"対象 {len(jobs)} ファイル → {a.out} (clf={'あり' if clf_path else 'ルールのみ'}, drop={a.drop})", flush=True)
    tot = Counter()
    with ProcessPoolExecutor(a.workers) as ex:
        for sname, fname, n, st in ex.map(_apply_one, jobs):
            tot.update(st)
            print(f"  {sname}/{fname}: {n:,} 文書  nsfw=({st.get('nsfw_0',0)}/{st.get('nsfw_1',0)}/{st.get('nsfw_2',0)})", flush=True)
    print("合計:", {k: v for k, v in tot.most_common(15)}, flush=True)


def cmd_swap(a):
    out_dir = Path(a.out)
    for d in sorted(out_dir.iterdir()):
        if not d.is_dir():
            continue
        cur, bak = TEXT / d.name, BACKUP / d.name
        if bak.exists():
            print(f"飛ばす(バックアップ既存): {bak}")
            continue
        BACKUP.mkdir(parents=True, exist_ok=True)
        shutil.move(str(cur), str(bak))
        shutil.move(str(d), str(cur))
        print(f"{d.name}: 入れ替え完了(元は {bak})")


def cmd_server(a):
    """無検閲ローカル LLM のラベリング用 llama-server を起動する (jobboard --gpu で包んで実行推奨)。
    --ngl <= 0 (既定) のときは --n-gpu-layers を渡さず --fit on に任せる
    (--n-gpu-layers 99 を同時指定すると --fit on が中断され、16GB VRAM から WDDM 共有メモリへ溢れて激遅になる)"""
    cmd = [
        str(LLAMA_SERVER),
        "--model", a.model,
        "--ctx-size", str(a.ctx * a.parallel),
        "--parallel", str(a.parallel),
        "--flash-attn", "on",
        "--cache-type-k", "q4_0", "--cache-type-v", "q4_0",
        "--jinja", "--reasoning-budget", "0",
        "--cache-ram", "0", "--fit", "on", "--fit-target", "1024",
        "--threads", "10", "--threads-batch", "12",
        "--host", "127.0.0.1", "--port", str(a.port),
    ]
    if a.ngl > 0:
        cmd += ["--n-gpu-layers", str(a.ngl)]
    print("起動:", " ".join(cmd), flush=True)
    sys.exit(subprocess.run(cmd).returncode)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("server", help="無検閲ローカル LLM サーバーを起動")
    p.add_argument("--model", default=str(DEFAULT_LLM))
    p.add_argument("--port", type=int, default=8361)
    p.add_argument("--parallel", type=int, default=2)
    p.add_argument("--ctx", type=int, default=1536)
    p.add_argument("--ngl", type=int, default=0, help="0 で --fit on による自動層配置(16GB 超過防止)")

    p = sub.add_parser("rules-check", help="ルール判定の統計をサンプル表示")
    p.add_argument("names", nargs="*")

    p = sub.add_parser("label", help="ローカル無検閲 LLM で教師ラベルを作成")
    p.add_argument("--url", default="http://127.0.0.1:8361", help="OpenAI 互換 llama-server URL")
    p.add_argument("--n", type=int, default=5000)
    p.add_argument("--parallel", type=int, default=16)
    p.add_argument("--sources", default="", help="カンマ区切りソース名(省略で既定会話・RP・成人向け一式)")
    p.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("train-clf", help="教師ラベルから軽量マルチラベル分類器を学習")
    p.add_argument("--n-feat", type=int, default=32768)
    p.add_argument("--min-pos", type=int, default=15)

    p = sub.add_parser("apply", help="全対象ファイルにタグを付与して出力")
    p.add_argument("names", nargs="*")
    p.add_argument("--rules-only", action="store_true")
    p.add_argument("--drop", type=float, default=0.15)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--out", default=str(OUT))
    p.add_argument("--workers", type=int, default=6)

    p = sub.add_parser("swap", help="出力先を data/text へ安全に入れ替える")
    p.add_argument("--out", default=str(OUT))

    a = ap.parse_args()
    {"server": cmd_server, "rules-check": cmd_rules_check, "label": cmd_label, "train-clf": cmd_train_clf,
     "apply": cmd_apply, "swap": cmd_swap}[a.cmd](a)


if __name__ == "__main__":
    main()
