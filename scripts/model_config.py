"""jp-chat-1b のモデル構成。

llama.cpp / transformers が既に対応している Qwen3.5(dense)と同じ構造にして、
GGUF 化とスマホでの実行を保証する。中身はフルスクラッチ(重みはランダム初期化)。

  - Gated DeltaNet(線形注意)3層 : 通常の注意 1層  → KV キャッシュが約1/4
  - 部分 RoPE(25%)、GQA、QK-Norm 相当、SwiGLU、tied embedding
  - 語彙は日本語寄りの独自トークナイザー(64k)

使い方:
  python scripts/model_config.py            # 各サイズのパラメータ数を表示
  python scripts/model_config.py --smoke    # tiny をCPUで1歩学習して動作確認
"""
import argparse

import torch
from transformers import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

VOCAB = 64000


def layer_types(n_layers: int, full_every: int = 4):
    return ["full_attention" if (i + 1) % full_every == 0 else "linear_attention" for i in range(n_layers)]


SIZES = {
    # 構造比較の実験用(ステップ0、手元GPUの空き4GB程度でも回る)
    "tiny": dict(hidden_size=512, intermediate_size=1536, num_hidden_layers=8,
                 num_attention_heads=8, num_key_value_heads=2, head_dim=64,
                 linear_num_key_heads=4, linear_num_value_heads=8,
                 linear_key_head_dim=64, linear_value_head_dim=64),
    # 中間確認用
    "300m": dict(hidden_size=1024, intermediate_size=3072, num_hidden_layers=20,
                 num_attention_heads=8, num_key_value_heads=2, head_dim=128,
                 linear_num_key_heads=8, linear_num_value_heads=16,
                 linear_key_head_dim=64, linear_value_head_dim=64),
    # 本番
    "1b": dict(hidden_size=2048, intermediate_size=4096, num_hidden_layers=24,
               num_attention_heads=16, num_key_value_heads=4, head_dim=128,
               linear_num_key_heads=16, linear_num_value_heads=32,
               linear_key_head_dim=64, linear_value_head_dim=64),
}


def make_config(size: str, vocab: int = VOCAB, max_pos: int = 32768) -> Qwen3_5TextConfig:
    s = dict(SIZES[size])
    return Qwen3_5TextConfig(
        vocab_size=vocab,
        layer_types=layer_types(s["num_hidden_layers"]),
        linear_conv_kernel_dim=4,
        partial_rotary_factor=0.25,
        rope_parameters={"rope_type": "default", "rope_theta": 1_000_000.0, "partial_rotary_factor": 0.25},
        max_position_embeddings=max_pos,
        tie_word_embeddings=True,
        rms_norm_eps=1e-6,
        bos_token_id=1, eos_token_id=2, pad_token_id=0,
        **s,
    )


def count(size: str):
    cfg = make_config(size)
    with torch.device("meta"):
        m = Qwen3_5ForCausalLM(cfg)
    total = sum(p.numel() for p in m.parameters())
    emb = m.model.embed_tokens.weight.numel()
    n_full = cfg.layer_types.count("full_attention")
    # KV キャッシュ(full_attention 層のみ、bf16)、32k トークンあたり
    kv = 2 * n_full * cfg.num_key_value_heads * cfg.head_dim * 2 * 32768 / 2**20
    print(f"{size:>5}: total {total/1e6:7.1f}M  (embedding {emb/1e6:.1f}M)  "
          f"layers {cfg.num_hidden_layers} (full {n_full})  KV@32k {kv:.0f}MiB")


def smoke():
    torch.manual_seed(0)
    m = Qwen3_5ForCausalLM(make_config("tiny", vocab=1000))
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    x = torch.randint(0, 1000, (2, 64))
    for step in range(3):
        loss = m(input_ids=x, labels=x).loss
        loss.backward(); opt.step(); opt.zero_grad()
        print(f"step {step} loss {loss.item():.3f}")
    print("smoke ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        smoke()
    else:
        for k in SIZES:
            count(k)
