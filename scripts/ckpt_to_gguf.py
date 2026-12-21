"""学習した ckpt(ckpt/<run>/last.pt)を GGUF(f16)にする(2026-12-12)。評価(scripts/eval_gguf.py)用。
qwen4exp + 私たちのトークナイザ(plamo2 方式)。MTP は書き出さない。

  python scripts/ckpt_to_gguf.py <run> [<run> ...]    # 出力は ckpt/eval_gguf/<run>-f16.gguf
"""
import argparse
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import torch  # noqa: E402

import phone_sweep  # noqa: E402  (変換の手順を使い回す)
import train  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "ckpt" / "eval_gguf"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for run in a.runs:
        dst = OUT / f"{run}-f16.gguf"
        if dst.exists():
            print(f"済み: {dst}")
            continue
        st = torch.load(ROOT / "ckpt" / run / "last.pt", map_location="cpu", weights_only=False)
        ns = argparse.Namespace(**({"pattern": "", "sandwich": False, "moe": "", "mtp": 0.0, "ple_vocab": 0, "hc": 4,
                                    "full_every": 4, "layers": 0, "ckpt_frac": 1.0} | st["args"]))  # 古い ckpt に無い引数
        ns.ckpt_act = False
        m = train.build_model(ns).eval()
        m.load_state_dict(st["model"])
        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            d = Path(tmp) / "hf"
            d.mkdir()
            sd = m.hf_state_dict()
            for k in [k for k in sd if k.endswith(".mlp.experts.gate_proj")]:
                sd[k[:-len("gate_proj")] + "gate_up_proj"] = torch.cat([sd.pop(k), sd.pop(k[:-len("gate_proj")] + "up_proj")], 1)
            from safetensors.torch import save_file
            import json
            save_file({k: v.contiguous() for k, v in sd.items()}, str(d / "model.safetensors"))
            (d / "config.json").write_text(json.dumps(m.cfg, indent=1), encoding="utf-8")
            for f in ["tokenizer.model", "tokenizer_config.json"]:
                shutil.copy(phone_sweep.TOK / f, d / f)
            del m, st, sd
            phone_sweep.convert(d, dst)
        print(f"書いた: {dst}")


if __name__ == "__main__":
    main()
