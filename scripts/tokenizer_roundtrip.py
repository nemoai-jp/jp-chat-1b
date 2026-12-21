"""トークナイザの往復テスト(2026-12-12)。個人モデルの失敗例(改行・タブが消える、語彙数のずれ)を学習前に潰す。
1. 難しい文字列を llama-tokenize(学習データを作ったのと同じ版と、PocketPal の b12292)で id にする
2. 2 つの版の id が一致するか(スマホで同じ分割になるか)
3. GGUF の語彙表で id を文字列に戻し、元と一致するか(改行・タブ・連続空白・絵文字・珍しい漢字)
4. 語彙数・特殊トークンの id
  python scripts/tokenizer_roundtrip.py
"""
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools" / "llama.cpp-src" / "gguf-py"))
sys.path.insert(0, str(ROOT / "scripts"))
import gguf  # noqa: E402
from qwen4_smoke import LLAMA_BIN  # noqa: E402

GGUF = ROOT / "data" / "tokenizers" / "jpchat_v3_gguf_plamo2" / "m.gguf"
BINS = {"学習データの版": LLAMA_BIN, "PocketPal(b12292)": ROOT / "tools" / "llama-b12292-cpu",
        "llama.rn 0.13.0 相当(b13146)": ROOT / "tools" / "llama-b13146-cpu"}

CASES = [
    "こんにちは。\n今日はいい天気ですね。\n\n段落が変わります。",
    "タブ\tで\t区切る\t表\n1\t2\t3",
    "空白  が  二つ、   三つ。行末の空白   \n全角　空白　も。",
    "「……っ、待って!」\n「え?」――そう言いかけて、彼女は黙った。",
    "絵文字😀👍🏻👨‍👩‍👧 と顔文字(´・ω・`)と記号※♪☆",
    "珍しい漢字: 𠮷野家、鬱、彅、髙橋、﨑、〆、々、ゟ",
    "半角ｶﾀｶﾅ と ＡＢＣ１２３ と abc123、English mixed.",
    "コード: def f(x):\n    return x * 2  # コメント\n",
    "URL https://example.com/a?b=c&d=e と メール a.b@example.jp",
    "改行だけ\n\n\n\n連続",
    "<|mode_assistant|>ツール呼び出しのタグの前後\n",
]


def tokenize(bin_dir: Path, text: str) -> list[int]:
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8", newline="") as f:
        f.write(text)
    r = subprocess.run([str(bin_dir / "llama-tokenize.exe"), "-m", str(GGUF), "-f", f.name,
                        "--ids", "--no-bos", "--log-disable"], capture_output=True, check=True)
    Path(f.name).unlink()
    return json.loads(r.stdout)


def load_vocab():
    rd = gguf.GGUFReader(str(GGUF))
    f = rd.fields["tokenizer.ggml.tokens"]
    toks = [bytes(f.parts[i]).decode("utf-8", "surrogateescape") for i in f.data]
    meta = {k: rd.fields[k].parts[rd.fields[k].data[0]].tolist() for k in rd.fields
            if k.startswith("tokenizer.ggml.") and k.endswith("_token_id")}
    model = bytes(rd.fields["tokenizer.ggml.model"].parts[-1]).decode()
    return toks, meta, model


BYTE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")


def decode(ids, toks) -> str:
    out = bytearray()
    for i in ids:
        t = toks[i]
        m = BYTE.match(t)
        out += bytes([int(m.group(1), 16)]) if m else t.encode("utf-8", "surrogateescape")
    return out.decode("utf-8", "replace")


def main():
    toks, meta, model = load_vocab()
    print(f"語彙 {len(toks):,}  方式 {model}  特殊トークン {meta}")
    bad = 0
    for text in CASES:
        res = {name: tokenize(b, text) for name, b in BINS.items() if (b / "llama-tokenize.exe").exists()}
        ids = next(iter(res.values()))
        same = all(v == ids for v in res.values())
        back = decode(ids, toks)
        ok = back == text
        bad += (not same) + (not ok)
        print(f"{'OK ' if same and ok else 'NG '} {len(ids):3d} トークン  版の一致 {same}  往復 {ok}  {text[:24]!r}")
        if not ok:
            print(f"     元: {text!r}\n     戻: {back!r}")
        if not same:
            for name, v in res.items():
                print(f"     {name}: {v[:20]}")
    print("全部 OK" if bad == 0 else f"問題 {bad} 件")


if __name__ == "__main__":
    main()
