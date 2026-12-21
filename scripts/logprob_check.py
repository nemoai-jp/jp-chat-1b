"""HF 側の Qwen4 と llama-server の上位確率を数値で比べる。

  python scripts/logprob_check.py <変換済みフォルダ>

フォルダの model.safetensors / config.json から HF 側を組み直し、
llama-server(8350番、CPU のみ)を一時的に立てて、同じ入力の次トークン分布を比べる。
"""
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).parent))
from qwen4_model import Qwen4ForCausalLM  # noqa: E402
from qwen4_smoke import LLAMA_BIN  # noqa: E402

PORT = 8350
EXTRA = [a for a in sys.argv[2:] if a.startswith("--")]
PROMPTS = ["こんにちは、今日はいい天気だね。", "うん、散歩に行こうか。それとも", "計画 段階 データ",
           "モデル 構造 決定", "学習 データ 費用", "tiny Muon bf16", "GGUF llama.cpp 変換",
           "会話 小説 合成", "トークナイザー 語彙", "スマホ KV キャッシュ", "Web 選別 分類器"]


def load_hf(d: Path):
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    m = Qwen4ForCausalLM(cfg).eval()
    sd = load_file(str(d / "model.safetensors"))
    inv = {}
    for k, v in sd.items():
        if k == "model.ngram_embedding.shard_0.weight":
            k = "model.ple_embedding.shard_0.weight"
        elif k.startswith("model.ple_embedding."):
            k = "model.ple_embedding." + k.split(".")[-1]
        inv[k] = v
    missing, unexpected = m.load_state_dict(inv, strict=False)
    missing = [k for k in missing if "rotary_emb" not in k]
    assert not missing and not unexpected, (missing, unexpected)
    return m


def post(path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def main(d: Path):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(d)
    model = load_hf(d)
    gguf = next(d.glob("*.gguf"))
    srv = subprocess.Popen([str(LLAMA_BIN / "llama-server.exe"), "-m", str(gguf), "--port", str(PORT),
                            "--host", "127.0.0.1", "-ngl", "0", "-c", "512", "-np", "1"] + EXTRA,
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                           env={"CUDA_VISIBLE_DEVICES": "", "SYSTEMROOT": r"C:\Windows"})
    try:
        for _ in range(60):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)
                break
            except Exception:
                time.sleep(1)
        else:
            raise SystemExit("llama-server が起動しない")
        worst = 0.0
        for p in PROMPTS:
            ids = tok(p).input_ids
            r = post("/completion", {"prompt": ids, "n_predict": 8, "n_probs": 5, "temperature": 0,
                                     "post_sampling_probs": False, "cache_prompt": False})
            if "completion_probabilities" not in r:
                print({k: r[k] for k in ("content", "tokens_predicted", "stop_type") if k in r})
                raise SystemExit("確率が返ってこない")
            # 文字の途中で切れるトークンがあると、サーバーが確率をまとめてしまい位置が対応しない。その入力は飛ばす
            steps = r["completion_probabilities"]
            if len(steps) != r.get("tokens_predicted", len(steps)):
                print(f"\n{p!r}: 文字の途中で切れるトークンがあり、位置を対応づけられないので飛ばす")
                continue
            gen = [s["id"] for s in steps]
            with torch.no_grad():
                logits, _ = model(torch.tensor([ids + gen]))
            lps = torch.log_softmax(logits[0].float(), -1)
            print(f"\n{p!r}  ({len(steps)} 位置)")
            for j, s in enumerate(steps):
                lp = lps[len(ids) - 1 + j]
                hf_top = int(lp.argmax())
                d = max(abs(lp[t["id"]].item() - t["logprob"]) for t in s["top_logprobs"])
                worst = max(worst, d)
                print(f"  位置{j}: llama 1位 {s['top_logprobs'][0]['id']:5d} / HF 1位 {hf_top:5d}  上位5の最大差 {d:.2e}")
        print(f"\n最大の差: {worst:.2e}  →  {'一致' if worst < 2e-2 else '不一致'}")
    finally:
        srv.terminate()
        srv.wait(timeout=10)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
