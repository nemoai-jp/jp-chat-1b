"""jp-chat のトークナイザー: Sarashina2.2 の SentencePiece(102,400語、MIT)に特殊トークンを足したもの。

  python scripts/tokenizer_jpchat.py build <out_dir>     # トークナイザーのフォルダを作る
  python scripts/tokenizer_jpchat.py check <out_dir>     # llama.cpp と分割が一致するか確かめる

語彙は 102,528(128 の倍数)。102,400 以降の 128 枠を jp-chat 用に使い、残りは予備として空けておく。

llama.cpp での分割方式は「plamo2」にする(2026-12-08 に調べた結果):
  - "llama" 型(SentencePiece 用)は BPE 風の結合なので、ユニグラムの Sarashina とは分割がずれる(134件中1件しか一致せず)
  - "t5" 型(ユニグラム)はバイトでの代替が無く、語彙に無い文字(絵文字など)が <unk> になる
  - "plamo2" 型は、生の文字列全体をスコアで最適分割(ユニグラムと同じ目的)し、未知の文字はバイトに落とす
学習側の分割は SentencePiece ではなく、llama.cpp の plamo2 と同じ計算をこのファイルで行う。
語彙の "▁" は空白に戻して書き出す(plamo2 は空白をそのまま扱う)。
"""
from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "tokenizers" / "sarashina2.2"
VOCAB_SIZE = 102_528

# 102,400 から順に割り当てる(順番を変えると id が変わるので、足すときは末尾に足す)
EXTRA = [
    "<|memory|>",        # 記憶メモの始まり(案3: 文字の記憶)
    "<|memory_end|>",
    "<|mem_slot|>",      # 圧縮記憶ベクトルを差し込む場所(案2)
    "<|think|>",
    "<|think_end|>",
    "<|tool_call|>",     # 1件のツール呼び出しの始まり(<|tool_calls|> の中で使う)
    "<|tool_call_end|>",
    # 同じ書き手の次の文章(見本の文章のあとに置くと、同じ書き方で続ける)
    "<|next_doc|>",
]
# 文体の数値タグ(文書の先頭に付ける。学習の最後の1割はタグなしも混ぜる)。scripts/style_tags.py が使う
STYLE_AXES = {
    "casual": 5,      # くだけ具合 0 堅い … 4 雑談・スラング
    "polite": 3,      # 0 常体、1 混在、2 敬体
    "dialog": 4,      # 会話・話し言葉の多さ
    "narrative": 4,   # 物語・体験の語り
    "expressive": 4,  # 表現の豊かさ
    "lines": 3,       # 改行の多さ 0 少ない … 2 一文ごとに改行
    "emoji": 2,       # 絵文字・顔文字 0 なし、1 あり
}
STYLE_GENRES = ["diary", "chat", "story", "howto", "news", "ad", "list", "other"]
EXTRA += [f"<|{ax}_{v}|>" for ax, n in STYLE_AXES.items() for v in range(n)]
EXTRA += [f"<|genre_{g}|>" for g in STYLE_GENRES]
# キャラクタータグ(会話のアシスタント側の性格・口調。1つの会話に2〜3個)。日本語名 → トークン名
CHAR_TAGS = {
    # 口調・立場
    "お嬢様": "ojousama", "執事・メイド": "servant", "姉御": "aneki", "ギャル": "gal", "オタク": "otaku",
    "中二病": "chuuni", "武士・古風": "samurai", "ロリババア": "lolibaba", "先輩": "senpai", "後輩": "kouhai",
    "幼なじみ": "osananajimi",
    # 性格・温度感
    "サバサバ": "sabasaba", "湿度高め": "humid", "ツンデレ": "tsundere", "ヤンデレ": "yandere", "クール": "cool",
    "無口": "quiet", "元気": "genki", "おっとり": "ottori", "天然": "tennen", "甘えん坊": "amaenbo", "毒舌": "dokuzetsu",
    "皮肉屋": "sarcastic", "世話焼き": "sewayaki", "陰キャ": "inkya", "陽キャ": "youkya", "真面目": "majime",
    "ちゃらい": "charai", "小悪魔": "koakuma", "母性": "bosei",
    # 話し方
    "関西弁": "kansai", "博多弁": "hakata", "東北弁": "tohoku", "京都弁": "kyoto", "敬語": "keigo", "タメ口": "tameguchi",
    "早口・ハイテンション": "hyper", "ゆるい語尾": "yurui", "体言止め多め": "taigen", "顔文字多め": "kaomoji",
    # 関係性
    "恋人": "lover", "親友": "bestie", "兄弟姉妹": "sibling", "主従": "master", "師弟": "mentor", "初対面": "stranger",
}
CHAR_GROUPS = {
    "口調・立場": list(CHAR_TAGS)[:11], "性格・温度感": list(CHAR_TAGS)[11:30],
    "話し方": list(CHAR_TAGS)[30:40], "関係性": list(CHAR_TAGS)[40:],
}
EXTRA += [f"<|char_{v}|>" for v in CHAR_TAGS.values()]
# アシスタントとしての応答(質問に答える・ツールを使う)。キャラクタータグの代わりにシステム文の先頭に付ける
EXTRA += ["<|mode_assistant|>"]
N_RESERVED = VOCAB_SIZE - 102_400 - len(EXTRA)


def special_tokens(sp) -> dict[int, str]:
    out = {}
    for i in range(sp.get_piece_size()):
        if sp.is_control(i) or sp.is_unknown(i) or _is_user_defined(sp, i):
            out[i] = sp.id_to_piece(i)
    for j, t in enumerate(EXTRA + [f"<|reserved_{k}|>" for k in range(N_RESERVED)]):
        out[102_400 + j] = t
    return out


def _is_user_defined(sp, i):
    p = sp.id_to_piece(i)
    return p.startswith("<|") and p.endswith("|>") or p in ("<pad>", "<sep>", "<mask>", "<cls>")


def build(out: Path):
    import sentencepiece as spm
    if out.exists():
        sys.exit(f"{out} は既にあります")
    out.mkdir(parents=True)
    shutil.copy(SRC / "tokenizer.model", out / "tokenizer.model")
    shutil.copy(SRC / "LICENSE", out / "LICENSE.sarashina")
    sp = spm.SentencePieceProcessor(model_file=str(out / "tokenizer.model"))
    specials = special_tokens(sp)
    cfg = json.loads((SRC / "tokenizer_config.json").read_text(encoding="utf-8"))
    cfg["added_tokens_decoder"] = {
        str(i): {"content": t, "lstrip": False, "rstrip": False, "normalized": False,
                 "single_word": False, "special": True}
        for i, t in sorted(specials.items())
    }
    cfg["chat_template"] = CHAT_TEMPLATE
    (out / "tokenizer_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"作成: {out}(特殊トークン {len(specials)} 個、語彙 {VOCAB_SIZE})")


# Sarashina2.2-instruct と同じ形: <|user|>本文</s><|assistant|>本文</s>
CHAT_TEMPLATE = (
    "{% for m in messages %}"
    "{% if m['role'] == 'system' %}<|system|>{{ m['content'] }}</s>"
    "{% elif m['role'] == 'user' %}<|user|>{{ m['content'] }}</s>"
    "{% elif m['role'] == 'assistant' %}<|assistant|>{{ m['content'] }}</s>"
    "{% elif m['role'] == 'tool' %}<|tool_results|>{{ m['content'] }}</s>"
    "{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>{% endif %}"
)


def vocab_entries(d: Path) -> list[tuple[str, float, str]]:
    """GGUF に書く語彙: (文字列, スコア, 種類)。種類は NORMAL / CONTROL / BYTE / UNKNOWN / UNUSED"""
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=str(Path(d) / "tokenizer.model"))
    cfg = json.loads((Path(d) / "tokenizer_config.json").read_text(encoding="utf-8"))
    specials = {int(k): v["content"] for k, v in cfg["added_tokens_decoder"].items()}
    out = []
    for i in range(VOCAB_SIZE):
        if i in specials:
            out.append((specials[i], 0.0 if i < 102_400 else -1000.0,
                        "UNKNOWN" if i < 102_400 and sp.is_unknown(i) else "CONTROL"))
        elif i < sp.get_piece_size():
            p = sp.id_to_piece(i)
            if sp.is_byte(i):
                out.append((p, 0.0, "BYTE"))
            else:
                out.append((p.replace("▁", " "), sp.get_score(i), "NORMAL"))
        else:
            out.append((f"[PAD{i}]", -1000.0, "UNUSED"))
    return out


def _round_half_away(x: float) -> int:
    return int(math.copysign(math.floor(abs(x) + 0.5), x))


class JPChatTokenizer:
    """学習で使う側。llama.cpp の plamo2 と同じ分割をする。

    特殊トークン(CONTROL / UNKNOWN)を先に切り出し、残りを動的計画法で分割する:
      コスト = -round(スコア * 1e4) の和を最小にする。同点なら長い断片を優先。
      どの語彙にも当たらない文字は 1e7 のコストで 1 文字ぶん進み、UTF-8 のバイトトークンに落とす。
    """

    UNKNOWN_COST = 10_000_000

    def __init__(self, d: Path):
        import numpy as np
        ents = vocab_entries(Path(d))
        self.special = {t: i for i, (t, _, ty) in enumerate(ents) if ty in ("CONTROL", "UNKNOWN")}
        self.id2text = [t for t, _, _ in ents]
        self.types = [ty for _, _, ty in ents]
        self.byte_id = {}
        self.piece: dict[str, tuple[int, int]] = {}
        for i, (t, s, ty) in enumerate(ents):
            if ty == "BYTE":
                self.byte_id[int(t[3:5], 16)] = i
            elif t:  # 同じ文字列が複数あれば後の id とスコアが残る(llama.cpp と同じ)
                self.piece[t] = (i, _round_half_away(float(np.float32(s)) * 1e4))
        self.maxlen = max(len(t) for t in self.piece)
        pats = sorted(self.special, key=len, reverse=True)
        self._re = re.compile("(" + "|".join(re.escape(p) for p in pats) + ")")
        self.eos_id, self.bos_id, self.pad_id = 2, 1, 3

    def _encode_plain(self, text: str) -> list[int]:
        n = len(text)
        if n == 0:
            return []
        INF = 1 << 60
        best = [INF] * (n + 1)
        best[n] = 0
        choice: list[tuple[int, int]] = [(0, -1)] * (n + 1)  # (長さ, id。-1 はバイト)
        piece = self.piece
        for i in range(n - 1, -1, -1):
            lim = min(self.maxlen, n - i)
            for L in range(lim, 0, -1):  # 長い順(同点は先に見たものが残る)
                hit = piece.get(text[i:i + L])
                if hit is None:
                    continue
                tid, sc = hit
                s = best[i + L] - sc
                if s < best[i]:
                    best[i] = s
                    choice[i] = (L, tid)
            s = best[i + 1] + self.UNKNOWN_COST
            if s < best[i]:
                best[i] = s
                choice[i] = (1, -1)
        out, pos = [], 0
        while pos < n:
            L, tid = choice[pos]
            if tid >= 0:
                out.append(tid)
            else:
                out.extend(self.byte_id[b] for b in text[pos].encode("utf-8"))
            pos += L
        return out

    def encode(self, text: str, parse_special: bool = True) -> list[int]:
        if not parse_special:
            return self._encode_plain(text)
        ids = []
        for part in self._re.split(text):
            if not part:
                continue
            if part in self.special:
                ids.append(self.special[part])
            else:
                ids.extend(self._encode_plain(part))
        return ids

    def decode(self, ids: list[int]) -> str:
        buf = bytearray()
        for i in ids:
            if self.types[i] == "BYTE":
                buf.append(int(self.id2text[i][3:5], 16))
            else:
                buf.extend(self.id2text[i].encode("utf-8"))
        return buf.decode("utf-8", "replace")


def set_vocab_plamo2(model) -> None:
    """変換スクリプトの set_vocab の差し替え(Qwen4ExpTextModel に付ける)"""
    import gguf
    ents = vocab_entries(model.dir_model)
    tt = gguf.TokenType
    kind = {"NORMAL": tt.NORMAL, "CONTROL": tt.CONTROL, "BYTE": tt.BYTE, "UNKNOWN": tt.UNKNOWN,
            "UNUSED": tt.UNUSED}
    w = model.gguf_writer
    w.add_tokenizer_model("plamo2")
    w.add_tokenizer_pre("default")
    w.add_token_list([t.encode("utf-8") for t, _, _ in ents])
    w.add_token_scores([s for _, s, _ in ents])
    w.add_token_types([kind[k] for _, _, k in ents])
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    w.add_unk_token_id(0)
    w.add_pad_token_id(3)
    w.add_add_bos_token(False)
    w.add_add_eos_token(False)
    cfg = json.loads((Path(model.dir_model) / "tokenizer_config.json").read_text(encoding="utf-8"))
    if cfg.get("chat_template"):
        w.add_chat_template(cfg["chat_template"])


# ---------------------------------------------------------------- llama.cpp との一致確認

TESTS = [
    "こんにちは、今日はいい天気だね。",
    "えー、マジで？ｗｗｗ 笑",
    "12345円の(´・ω・｀)",
    "I think so, too.",
    "  先頭に空白が2つ",
    "末尾に空白   ",
    "改行\nあり\n\n二重改行\r\nCRLF",
    "\tタブ\tと 全角　スペース",
    "絵文字😀👍🏽🇯🇵と顔文字(*´ω｀*)ﾉｼ",
    "珍しい漢字: 𠮷野家、𩸽、髙橋、齋藤",
    "半角ｶﾀｶﾅとＡＢＣ全角英字、①②③",
    "URL https://example.com/path?a=1&b=2 と code `print('hi')`",
    "<|user|>おはよう</s><|assistant|>おはよう！よく眠れた？</s>",
    "<|memory|>ユーザーは猫を飼っている。名前はミケ。<|memory_end|>",
    "<|available_tools|>[{\"name\":\"weather\",\"parameters\":{\"city\":\"string\"}}]</s>",
    "<|tool_calls|><|tool_call|>{\"name\":\"weather\",\"arguments\":{\"city\":\"東京\"}}<|tool_call_end|></s>",
    "<|mem_slot|><|mem_slot|><|mem_slot|>前の会話の続き",
    "<|system|><|char_ojousama|><|char_humid|>のじゃが口癖</s><|user|>やあ</s>",
    "<|system|><|mode_assistant|></s><|user|>東京駅は何年に開業した？</s>",
    "<|casual_3|><|polite_0|><|dialog_2|><|lines_1|><|emoji_1|><|genre_diary|>今日さ〜<|next_doc|><|genre_story|>昔々",
    "数字 3.14159 と 1,000,000 と 2026年12月8日",
    "ぁぃぅぇぉゃゅょっゎゕゖ ヴヵヶ ー〜～",
    "「かぎ括弧」『二重』（丸括弧）【隅付き】…‥・",
    "Mixed 日本語 and English, with 句読点。and periods.",
    "<s>bos と </s> eos と <unk> と <pad> の文字列",
    "",
    " ",
    "\n",
]


def check(d: Path):
    import torch
    sys.path.insert(0, str(ROOT / "scripts"))
    from qwen4_model import Qwen4ForCausalLM, qwen4_config
    from qwen4_smoke import LLAMA_BIN, LLAMA_SRC
    from safetensors.torch import save_file

    tok = JPChatTokenizer(d)
    m_dir = d.parent / (d.name + "_gguf_plamo2")
    if not m_dir.exists():
        cfg = qwen4_config(hidden_size=128, num_hidden_layers=4, intermediate_size=256,
                           num_attention_heads=2, num_key_value_heads=1, head_dim=64,
                           linear_num_key_heads=2, linear_num_value_heads=2, linear_head_dim=32,
                           vocab_size=VOCAB_SIZE, indexer_n_heads=1, indexer_head_dim=32,
                           ple_layer=None, eos_token_id=2)
        m = Qwen4ForCausalLM(cfg)
        m_dir.mkdir()
        save_file(m.hf_state_dict(), str(m_dir / "model.safetensors"))
        (m_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        for f in ["tokenizer.model", "tokenizer_config.json"]:
            shutil.copy(d / f, m_dir / f)
        sys.path.insert(0, str(LLAMA_SRC)); sys.path.insert(0, str(LLAMA_SRC / "gguf-py"))
        import runpy
        import conversion.qwen4exp as q4
        q4.Qwen4ExpTextModel.set_vocab = set_vocab_plamo2
        sys.argv = ["x", str(m_dir), "--outfile", str(m_dir / "m.gguf"), "--outtype", "f16", "--no-mtp"]
        try:
            runpy.run_path(str(LLAMA_SRC / "convert_hf_to_gguf.py"), run_name="__main__")
        except SystemExit as e:
            if e.code not in (0, None):
                raise
    bad = 0
    for t in TESTS + _extra_lines():
        r = subprocess.run([str(LLAMA_BIN / "llama-tokenize.exe"), "-m", str(m_dir / "m.gguf"), "--stdin",
                            "--ids", "--no-bos", "--log-disable"],
                           input=t.encode("utf-8"), capture_output=True,
                           env={"CUDA_VISIBLE_DEVICES": "", "SYSTEMROOT": r"C:\Windows"})
        out = r.stdout.decode("utf-8", "replace").strip().splitlines()
        got = json.loads(out[-1]) if out else None
        want = tok.encode(t)
        ok = got == want
        bad += not ok
        if not ok:
            print(f"不一致: {t!r}\n  llama: {got}\n  py   : {want}")
    n = len(TESTS) + len(_extra_lines())
    print(f"{n} 件中 {n - bad} 件一致")
    rt = sum(tok.decode(tok.encode(t)) == t for t in TESTS)
    print(f"往復(encode→decode)で元に戻る: {rt}/{len(TESTS)}")


def _extra_lines():
    lines = []
    for p in [ROOT / "PLAN.md", SRC / "README.md"]:
        lines += [l for l in p.read_text(encoding="utf-8").splitlines() if l.strip()][:60]
    return lines


if __name__ == "__main__":
    cmd, d = sys.argv[1], Path(sys.argv[2])
    {"build": build, "check": check}[cmd](d)
