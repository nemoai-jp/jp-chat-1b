"""スマホのアプリ(PocketPal など)が GGUF を読めない原因を切り分けるための、小さい GGUF を 3 つ作る(2026-12-11)。

  python scripts/gguf_compat_probe.py <out_dir> 1|2|3     # 1 つずつ別のプロセスで

  probe1_llama_plamo2.gguf  : llama の形 + 私たちのトークナイザー(plamo2 型)→ 読めればトークナイザーは大丈夫
  probe2_qwen35_bpe.gguf    : Qwen3.5 の形 + 普通の BPE(GPT-2 型)→ 読めれば Qwen3.5 の形は大丈夫
  probe3_llama_bpe.gguf     : llama の形 + 普通の BPE → 対照(これは読めるはず)

重みはでたらめ。BPE のトークナイザーは ckpt/smoke_tiny(gguf_smoke.py で作ったもの)を使う。
"""
import json
import runpy
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).parent))
from qwen4_model import Qwen4ForCausalLM, qwen4_config  # noqa: E402
from qwen4_smoke import LLAMA_SRC  # noqa: E402
from tokenizer_jpchat import VOCAB_SIZE, set_vocab_plamo2  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PLAMO_TOK = ROOT / "data" / "tokenizers" / "jpchat_v3"
BPE_TOK = ROOT / "ckpt" / "smoke_tiny"


def llama_dir(d: Path, vocab: int, tok: Path, files):
    from transformers import LlamaConfig, LlamaForCausalLM
    cfg = LlamaConfig(vocab_size=vocab, hidden_size=256, intermediate_size=512, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048,
                      bos_token_id=1, eos_token_id=2, tie_word_embeddings=True)
    torch.manual_seed(0)
    LlamaForCausalLM(cfg).save_pretrained(d, safe_serialization=True)
    for f in files:
        shutil.copy(tok / f, d / f)


def qwen35_dir(d: Path, vocab: int, tok: Path, files, eos: int):
    cfg = qwen4_config(hidden_size=256, num_hidden_layers=4, intermediate_size=512,
                       num_attention_heads=4, num_key_value_heads=2, head_dim=64,
                       linear_num_key_heads=2, linear_num_value_heads=4, linear_head_dim=64,
                       vocab_size=vocab, indexer_n_heads=2, indexer_head_dim=32,
                       ple_layer=None, eos_token_id=eos, hc_count=0)
    cfg.update(architectures=["Qwen3_5ForCausalLM"], model_type="qwen3_5_text")
    torch.manual_seed(0)
    m = Qwen4ForCausalLM(cfg)
    d.mkdir(parents=True)
    save_file({k: v.contiguous() for k, v in m.hf_state_dict().items()}, str(d / "model.safetensors"))
    (d / "config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    for f in files:
        shutil.copy(tok / f, d / f)


def convert(d: Path, outfile: Path, plamo: bool):
    import conversion.base as base
    import conversion.llama as ll
    import conversion.qwen as qw
    if plamo:
        ll.LlamaModel.set_vocab = set_vocab_plamo2
        qw.Qwen3_5TextModel.set_vocab = set_vocab_plamo2
    else:
        base.TextModel.get_vocab_base_pre = lambda self, tokenizer: "qwen2"
    sys.argv = ["x", str(d), "--outfile", str(outfile), "--outtype", "f16", "--no-mtp"]
    try:
        runpy.run_path(str(LLAMA_SRC / "convert_hf_to_gguf.py"), run_name="__main__")
    except SystemExit as e:
        if e.code not in (0, None):
            raise


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)  # 変換の差し替えが残らないよう、1 つずつ別のプロセスで作る(引数 1/2/3)
    sys.path.insert(0, str(LLAMA_SRC))
    sys.path.insert(0, str(LLAMA_SRC / "gguf-py"))
    from transformers import AutoTokenizer
    bpe = AutoTokenizer.from_pretrained(BPE_TOK)
    which = sys.argv[2] if len(sys.argv) > 2 else "all"
    if which in ("all", "1"):
        llama_dir(out / "w1", VOCAB_SIZE, PLAMO_TOK, ["tokenizer.model", "tokenizer_config.json"])
        convert(out / "w1", out / "probe1_llama_plamo2.gguf", plamo=True)
    if which in ("all", "2"):
        qwen35_dir(out / "w2", len(bpe), BPE_TOK, ["tokenizer.json", "tokenizer_config.json"], bpe.eos_token_id)
        convert(out / "w2", out / "probe2_qwen35_bpe.gguf", plamo=False)
    if which in ("all", "3"):
        llama_dir(out / "w3", len(bpe), BPE_TOK, ["tokenizer.json", "tokenizer_config.json"])
        convert(out / "w3", out / "probe3_llama_bpe.gguf", plamo=False)
    for f in sorted(out.glob("*.gguf")):
        print(f"{f.name}: {f.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
