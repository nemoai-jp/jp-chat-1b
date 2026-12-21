"""qwen4_model.py の学習用の機能のテスト(GPU と fla があればそちらで)。

  python scripts/model_tests.py

1. Qwen3.5 型(hc_count=0)が transformers の Qwen3_5ForCausalLM と同じ出力になる
2. 文書マスク: 1行に2文書を詰めた出力 = 文書ごとに別々に計算した出力(Qwen3.5 型と Qwen4 型)
3. ループ(層の通り順)と MTP の損失が計算でき、逆伝播できる
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from qwen4_model import DocMask, Qwen4ForCausalLM, _hf_text_config, qwen4_config  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)


def tiny(hc: int, ple: bool = False, mtp: int = 0):
    cfg = qwen4_config(256, 8, 512, 4, 2, 64, 4, 4, 64, 1000, hc_count=hc, hc_lowrank=16,
                       ple_layer=1 if ple else None, ple_head_vocab=101)
    cfg["mtp_num_hidden_layers"] = mtp
    m = Qwen4ForCausalLM(cfg).to(DEV)
    with torch.no_grad():  # ノルムの重みも乱数にして、比較を厳しくする
        for n, p in m.named_parameters():
            if "norm" in n and p.dim() >= 1:
                p.add_(torch.randn_like(p) * 0.1)
    return m.eval()


def test_qwen35_matches_hf():
    from transformers import Qwen3_5ForCausalLM
    m = tiny(0)
    hf_cfg = _hf_text_config(m.cfg)
    hf_cfg.tie_word_embeddings = True
    hf = Qwen3_5ForCausalLM(hf_cfg).to(DEV).eval()
    sd = {k: v for k, v in m.state_dict().items() if "rotary" not in k}
    missing, unexpected = hf.load_state_dict(sd, strict=False)
    missing = [k for k in missing if "rotary" not in k and k != "lm_head.weight"]
    assert not missing and not unexpected, (missing, unexpected)
    ids = torch.randint(3, 1000, (2, 64), device=DEV)
    with torch.no_grad():
        a, _ = m(ids)
        b = hf(input_ids=ids).logits
    d = (a.float() - b.float()).abs().max().item()
    print(f"Qwen3.5 型 と transformers: 最大差 {d:.2e}")
    assert d < 1e-3


def test_doc_mask(hc: int, ple: bool):
    m = tiny(hc, ple)
    bos = 1
    d1 = torch.randint(3, 1000, (37,), device=DEV)
    d2 = torch.randint(3, 1000, (91,), device=DEV)
    d1[0] = d2[0] = bos
    d1[-1] = 2  # 前の文書は </s> で終わる(PLE はここで n-gram を切る)
    row = torch.cat([d1, d2])[None]
    other = torch.randint(3, 1000, (1, 128), device=DEV)  # 2行目(行をまたがないことも見る)
    other[0, 50] = bos
    batch = torch.cat([row, other])
    with torch.no_grad():
        packed, _ = m(batch, doc=DocMask(batch, bos))
        a, _ = m(d1[None])
        b, _ = m(d2[None])
    sep = torch.cat([a, b], dim=1)[0]
    d = (packed[0].float() - sep.float()).abs().max().item()
    print(f"文書マスク (hc={hc}, PLE={ple}): 詰めた出力と別々の出力の最大差 {d:.2e}")
    assert d < 2e-2, d


def test_loop_and_mtp():
    m = tiny(4, ple=True, mtp=1).train()
    ids = torch.randint(3, 1000, (2, 128), device=DEV)
    ids[:, 0] = 1
    sched = list(range(4)) + list(range(2, 6)) + list(range(4, 8))  # 2..5 を2周
    with torch.autocast(DEV, dtype=torch.bfloat16):
        _, loss = m(ids, ids, doc=DocMask(ids, 1), schedule=sched, mtp_weight=0.3)
    loss.backward()
    g = sum(p.grad.abs().sum().item() for p in m.parameters() if p.grad is not None)
    print(f"ループ + MTP: 損失 {loss.item():.3f}(MTP {m.last_mtp_loss.item():.3f})、勾配の和 {g:.1f}")
    assert torch.isfinite(loss) and g > 0


if __name__ == "__main__":
    print("device:", DEV)
    test_qwen35_matches_hf()
    test_doc_mask(0, False)
    test_doc_mask(4, False)
    test_doc_mask(4, True)
    test_loop_and_mtp()
    print("すべて通過")
