"""tiny モデル + 仮トークナイザーを作り、GGUF に変換できるかを確かめる。

  python scripts/gguf_smoke.py <out_dir>

独自トークナイザーは llama.cpp の pre-tokenizer ハッシュ表に載らないので、
Qwen2 と同じ pre-tokenizer の正規表現を使い、変換時に "qwen2" を返すよう差し替える。
"""
import os
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from model_config import make_config  # noqa: E402

from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers  # noqa: E402
from transformers import PreTrainedTokenizerFast  # noqa: E402
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM  # noqa: E402

LLAMA_SRC = Path(__file__).resolve().parents[1] / "tools" / "llama.cpp-src"
QWEN2_PAT = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
SPECIAL = ["<|pad|>", "<|bos|>", "<|eos|>", "<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>"]


def build_tokenizer(texts):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(QWEN2_PAT), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=2000, special_tokens=SPECIAL,
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(texts, tr)
    return PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<|pad|>", bos_token="<|bos|>",
                                   eos_token="<|eos|>")


def convert(out: Path):
    sys.path.insert(0, str(LLAMA_SRC))
    sys.path.insert(0, str(LLAMA_SRC / "gguf-py"))
    import conversion.base as base
    base.TextModel.get_vocab_base_pre = lambda self, tokenizer: "qwen2"
    # MTP ヘッドはまだ無いので --no-mtp(後で MTP を学習したら外す)
    sys.argv = ["convert_hf_to_gguf.py", str(out), "--outfile", str(out / "tiny-f16.gguf"),
                "--outtype", "f16", "--no-mtp"]
    runpy.run_path(str(LLAMA_SRC / "convert_hf_to_gguf.py"), run_name="__main__")


def main(out: Path):
    if out.exists():
        sys.exit(f"{out} は既にあります。別名を指定するか --convert-only を使ってください")
    text = (Path(__file__).parents[1] / "PLAN.md").read_text(encoding="utf-8")
    texts = [text] * 20 + ["こんにちは、今日はいい天気だね。", "うん、散歩に行こうか。"] * 200
    hf_tok = build_tokenizer(texts)
    cfg = make_config("tiny", vocab=len(hf_tok))
    cfg.pad_token_id, cfg.bos_token_id, cfg.eos_token_id = 0, 1, 2
    model = Qwen3_5ForCausalLM(cfg)
    model.config.architectures = ["Qwen3_5ForCausalLM"]
    model.save_pretrained(out)
    hf_tok.save_pretrained(out)
    print("saved", out, "vocab", len(hf_tok))
    convert(out)


if __name__ == "__main__":
    if "--convert-only" in sys.argv:
        convert(Path(sys.argv[1]))
    else:
        main(Path(sys.argv[1]))
