"""llama.rn(PocketPal)で動く範囲の形の候補を、スマホの速さの代わりに PC の CPU で測る(2026-12-11)。

  python scripts/phone_sweep.py [名前 ...]        # 省略するとすべて。済んだものは飛ばす

各候補をでたらめな重みで作り → GGUF(Q4_K_M)→ llama.cpp b13146(llama.rn 0.13.0 = b13151 相当)の
llama-bench で、生成(tg64)と読み込み(pp256)の速さを測る。生成の速さは「1 トークンごとに読む重みの量」で
ほぼ決まるので、CPU での順位は iPhone でもおおむね同じになるはず(絶対値は違う)。
HC は 4 本で固定(iPhone の Metal の HC の計算は 4 本専用)。結果は data/phone_sweep.jsonl。
"""
import argparse
import json
import re
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

import train  # noqa: E402
from qwen4_smoke import LLAMA_BIN, LLAMA_SRC  # noqa: E402
from tokenizer_jpchat import set_vocab_plamo2  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TOK = ROOT / "data" / "tokenizers" / "jpchat_v3"
OUT = ROOT / "ckpt" / "phone_sweep"
RES = ROOT / "data" / "phone_sweep.jsonl"
BENCH = ROOT / "tools" / "llama-b13146-cpu" / "llama-bench.exe"

# 名前: (幅, 層, MLP の幅, 注意の頭, KV の頭, 頭の次元, GDN の k の頭, v の頭, GDN の頭の次元), 並び, MoE
C = {
    "m1":        ((1280, 28, 3584, 10, 2, 128, 10, 10, 128), "", ""),
    "m1_ratio6": ((1280, 28, 3584, 10, 2, 128, 10, 10, 128), "DDDDDDG" * 4, ""),       # 注意を減らす
    "m1_ratio2": ((1280, 28, 3584, 10, 2, 128, 10, 10, 128), "DDG" * 9 + "G", ""),     # 注意を増やす
    "deep40":    ((1024, 40, 2816, 8, 2, 128, 8, 8, 128), "", ""),                      # 細く深く
    "wide20":    ((1536, 20, 4096, 12, 2, 128, 12, 12, 128), "", ""),                    # 太く浅く
    "ffn_heavy": ((1280, 24, 4608, 10, 2, 128, 10, 10, 128), "", ""),                    # MLP を厚く、層を減らす
    "gdn_light": ((1280, 28, 4096, 10, 2, 128, 8, 8, 128), "", ""),                      # GDN を細く、MLP に回す
    "moe32k4":   ((1280, 28, 3584, 10, 2, 128, 10, 10, 128), "", "32:4:512:1536"),       # 1 トークンが使う MLP の幅は m1 と同じ
    "m0":        ((1024, 24, 2816, 8, 2, 128, 8, 8, 128), "", ""),                       # 参考: 小さい
}


def build(name: str, d: Path):
    spec, pattern, moe = C[name]
    train.PRESETS["_sweep"] = spec
    ns = argparse.Namespace(preset="_sweep", layers=0, arch="qwen4", hc=4, ple_vocab=0, full_every=4, seq=2048,
                            pattern=pattern, sandwich=False, moe=moe, mtp=0.0, ckpt_act=False, ckpt_frac=1.0)
    m = train.build_model(ns).eval()
    n = sum(q.numel() for q in m.parameters())
    d.mkdir(parents=True)
    sd = m.hf_state_dict()
    for k in [k for k in sd if k.endswith(".mlp.experts.gate_proj")]:  # 変換は gate と up を 1 つにした形を読む
        sd[k[:-len("gate_proj")] + "gate_up_proj"] = torch.cat([sd.pop(k), sd.pop(k[:-len("gate_proj")] + "up_proj")], 1)
    save_file({k: v.contiguous() for k, v in sd.items()}, str(d / "model.safetensors"))
    (d / "config.json").write_text(json.dumps(m.cfg, indent=1), encoding="utf-8")
    for f in ["tokenizer.model", "tokenizer_config.json"]:
        shutil.copy(TOK / f, d / f)
    del m
    return n


def convert(d: Path, f16: Path):
    if str(LLAMA_SRC) not in sys.path:
        sys.path.insert(0, str(LLAMA_SRC))
        sys.path.insert(0, str(LLAMA_SRC / "gguf-py"))
    import conversion.qwen4exp as q4
    q4.Qwen4ExpTextModel.set_vocab = set_vocab_plamo2
    sys.argv = ["x", str(d), "--outfile", str(f16), "--outtype", "f16", "--no-mtp"]
    try:
        runpy.run_path(str(LLAMA_SRC / "convert_hf_to_gguf.py"), run_name="__main__")
    except SystemExit as e:
        if e.code not in (0, None):
            raise


def bench(gguf: Path, threads: int):
    r = subprocess.run([str(BENCH), "-m", str(gguf), "-t", str(threads), "-p", "256", "-n", "64", "-r", "2", "-o", "json"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    rows = json.loads(r.stdout[r.stdout.index("["):])
    return {("pp" if x["n_prompt"] else "tg"): round(x["avg_ts"], 1) for x in rows}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="*")
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    done = {json.loads(l)["name"] for l in RES.open(encoding="utf-8")} if RES.exists() else set()
    OUT.mkdir(parents=True, exist_ok=True)
    for name in a.names or list(C):
        if name in done:
            continue
        d = OUT / name
        q = d / f"{name}-Q4_K_M.gguf"
        if q.exists():  # 作り済みなら測り直すだけ
            s = bench(q, a.threads)
            row = {"name": name, "spec": C[name][0], "pattern": C[name][1] or "DDDG", "moe": C[name][2],
                   "gguf_MB": round(q.stat().st_size / 1e6), **s}
            print(json.dumps(row, ensure_ascii=False), flush=True)
            with RES.open("a", encoding="utf-8") as fo:
                fo.write(json.dumps(row, ensure_ascii=False) + "\n")
            continue
        if d.exists():
            sys.exit(f"{d} が残っています(前回の途中)。中身を確かめてから別名に移してください")
        n = build(name, d)
        f16 = d / "f16.gguf"
        convert(d, f16)
        r = subprocess.run([str(LLAMA_BIN / "llama-quantize.exe"), str(f16), str(q), "Q4_K_M"], capture_output=True,
                           env={"CUDA_VISIBLE_DEVICES": "", "SYSTEMROOT": r"C:\Windows"})
        if r.returncode != 0:
            raise SystemExit(r.stderr.decode("utf-8", "replace")[-2000:])
        for f in [f16, d / "model.safetensors"]:  # 自分で作った中間ファイルだけ消す(Q4_K_M は残す)
            f.unlink()
        s = bench(q, a.threads)
        row = {"name": name, "spec": C[name][0], "pattern": C[name][1] or "DDDG", "moe": C[name][2],
               "params_M": round(n / 1e6, 1), "gguf_MB": round(q.stat().st_size / 1e6), **s}
        print(json.dumps(row, ensure_ascii=False), flush=True)
        with RES.open("a", encoding="utf-8") as fo:
            fo.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
