"""Qwen4(qwen4exp, dense)の tiny をランダム重みで作り、GGUF に変換して llama.cpp と一致するかを見る。

  python scripts/qwen4_smoke.py <out_dir> [--no-ple]

トークナイザーは ckpt/smoke_tiny のものを使う(先に gguf_smoke.py を実行しておく)。
"""
import json
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).parent))
from qwen4_model import Qwen4ForCausalLM, qwen4_config  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LLAMA_SRC = ROOT / "tools" / "llama.cpp-src"
LLAMA_BIN = Path(r"C:\Users\mashi\Desktop\Project-Yachiyo\for-claude3\qwen4-35b-a3b\llama-b12977-cuda13.5")
TOK_DIR = ROOT / "ckpt" / "smoke_tiny"
PROMPT = "こんにちは、今日はいい天気だね。"


def build(out: Path, use_ple: bool):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOK_DIR)
    cfg = qwen4_config(hidden_size=256, num_hidden_layers=8, intermediate_size=512,
                       num_attention_heads=4, num_key_value_heads=2, head_dim=64,
                       linear_num_key_heads=2, linear_num_value_heads=4, linear_head_dim=64,
                       vocab_size=len(tok), indexer_n_heads=2, indexer_head_dim=32,
                       indexer_budget=64, indexer_compress_ratio=4,
                       ple_layer=1 if use_ple else None, ple_head_vocab=257,
                       eos_token_id=tok.eos_token_id)
    torch.manual_seed(0)
    model = Qwen4ForCausalLM(cfg).eval()
    with torch.no_grad():  # Gemma 式の norm を 0 のままにすると +1 の扱いの誤りが見えないので揺らす
        for n, p in model.named_parameters():
            if n.endswith("norm.weight") or "hc_norm" in n or "norm_" in n or "layernorm" in n:
                p.add_(torch.randn_like(p) * 0.1)
    out.mkdir(parents=True)
    save_file(model.hf_state_dict(), str(out / "model.safetensors"))
    (out / "config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    for f in ["tokenizer.json", "tokenizer_config.json"]:
        shutil.copy(TOK_DIR / f, out / f)
    return model, tok


def convert(out: Path):
    sys.path.insert(0, str(LLAMA_SRC))
    sys.path.insert(0, str(LLAMA_SRC / "gguf-py"))
    import conversion.base as base
    base.TextModel.get_vocab_base_pre = lambda self, tokenizer: "qwen2"
    sys.argv = ["convert_hf_to_gguf.py", str(out), "--outfile", str(out / "tiny-f32.gguf"),
                "--outtype", "f32", "--no-mtp"]
    try:
        runpy.run_path(str(LLAMA_SRC / "convert_hf_to_gguf.py"), run_name="__main__")
    except SystemExit as e:
        if e.code not in (0, None):
            raise


@torch.no_grad()
def hf_greedy(model, tok, n=16):
    ids = tok(PROMPT, return_tensors="pt").input_ids
    out = []
    for _ in range(n):
        logits, _ = model(ids)
        nxt = int(logits[0, -1].argmax())
        out.append(nxt)
        ids = torch.cat([ids, torch.tensor([[nxt]])], dim=1)
    return out


def llama_greedy(out: Path, n=16):
    r = subprocess.run([str(LLAMA_BIN / "llama-completion.exe"), "-m", str(out / "tiny-f32.gguf"),
                        "-p", PROMPT, "-n", str(n), "-ngl", "0", "-c", "256", "--temp", "0",
                        "-no-cnv", "--verbose-prompt", "--no-warmup"],
                       capture_output=True, env={"CUDA_VISIBLE_DEVICES": "", "SYSTEMROOT": r"C:\Windows"})
    txt = r.stdout.decode("utf-8", "replace")
    err = r.stderr.decode("utf-8", "replace")
    if r.returncode != 0:
        print(err[-3000:])
        raise SystemExit("llama.cpp の実行に失敗")
    return txt, err


if __name__ == "__main__":
    out = Path(sys.argv[1])
    if out.exists():
        sys.exit(f"{out} は既にあります。別名を指定してください")
    model, tok = build(out, use_ple="--no-ple" not in sys.argv)
    convert(out)
    ids = hf_greedy(model, tok)
    print("HF   :", tok.decode(ids))
    txt, _ = llama_greedy(out)
    print("llama:", txt.strip())
    print("一致" if txt.strip().endswith(tok.decode(ids).strip()) or txt.strip() == PROMPT + tok.decode(ids)
          else "不一致")
