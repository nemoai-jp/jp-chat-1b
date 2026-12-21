"""小さい実験のチェックポイントに続きを書かせて、日本語として読めるかを目で見る(CPU で動かす)。

  python scripts/sample_text.py <ckpt_dir> [温度]
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from qwen4_model import Qwen4ForCausalLM  # noqa: E402
from tokenizer_jpchat import JPChatTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = [
    "<s>今日は朝から雨が降っていて、",
    "<s>東京駅は、",
    "<s><|user|>おはよう！今日はなにする？</s><|assistant|>",
    "<s><|user|>最近ちょっと疲れてて…</s><|assistant|>",
    "<s>「ねえ、聞いてる？」\n「",
]


@torch.no_grad()
def main():
    d = Path(sys.argv[1])
    temp = float(sys.argv[2]) if len(sys.argv) > 2 else 0.8
    ck = torch.load(d / "last.pt", map_location="cpu", weights_only=False)
    m = Qwen4ForCausalLM(ck["cfg"])
    sd = {k.removeprefix("_orig_mod."): v for k, v in ck["model"].items()}
    print("読み込み:", m.load_state_dict(sd, strict=False))
    m.eval()
    tok = JPChatTokenizer(ROOT / "data" / "tokenizers" / "jpchat_v3")
    torch.manual_seed(0)
    for p in PROMPTS:
        ids = torch.tensor([tok.encode(p)])
        n0 = ids.shape[1]
        for _ in range(80):
            out = m(ids)
            logits = out[0] if isinstance(out, tuple) else out
            pr = torch.softmax(logits[0, -1].float() / temp, -1)
            nxt = int(torch.multinomial(pr, 1))
            ids = torch.cat([ids, torch.tensor([[nxt]])], 1)
            if nxt == 2:
                break
        print("────", p.replace("<s>", ""))
        print(tok.decode(ids[0, n0:].tolist()).replace("</s>", "⏎"))


if __name__ == "__main__":
    main()
