"""スマホでの生成の速さを測るための GGUF を作る(重みはでたらめ、形だけ本番と同じ)。2026-12-11

  python scripts/make_speed_gguf.py <out_dir> [--preset m1] [--hc 4]

速さは重みの値に関係なく形だけで決まるので、学習前に実機(iPhone など)で HC や GDN の重さを確かめられる。
形は train.py の build_model と同じ(qwen4、HC、PLE なし、4 層に 1 層が全体の注意)。
トークナイザーは data/tokenizers/jpchat_v3(llama.cpp の分割方式は plamo2)。
出力: f16.gguf と、llama-quantize で作る Q4_K_M / Q4_0。中身はでたらめなので文章は出ない。
"""
import argparse
import json
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from safetensors.torch import save_file  # noqa: E402

import train  # noqa: E402
from qwen4_smoke import LLAMA_BIN, LLAMA_SRC  # noqa: E402
from tokenizer_jpchat import set_vocab_plamo2  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TOK = ROOT / "data" / "tokenizers" / "jpchat_v3"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--preset", default="m1")
    p.add_argument("--hc", type=int, default=4)
    p.add_argument("--compat", action="store_true", help="古い llama.cpp(PocketPal)向けに重みをまとめない")
    a = p.parse_args()
    out = Path(a.out)
    if out.exists():
        sys.exit(f"{out} は既にあります。別名を指定してください")
    ns = argparse.Namespace(preset=a.preset, layers=0, arch="qwen4" if a.hc else "qwen35", hc=a.hc, ple_vocab=0, full_every=4,
                            seq=2048, pattern="", sandwich=False, moe="", mtp=0.0, ckpt_act=False, ckpt_frac=1.0)
    m = train.build_model(ns).eval()
    n = sum(q.numel() for q in m.parameters())
    print(f"{a.preset} HC {a.hc}: {n / 1e6:.1f}M パラメータ", flush=True)
    out.mkdir(parents=True)
    save_file({k: v.contiguous() for k, v in m.hf_state_dict().items()}, str(out / "model.safetensors"))
    (out / "config.json").write_text(json.dumps(m.cfg,
                                                indent=1), encoding="utf-8")
    for f in ["tokenizer.model", "tokenizer_config.json"]:
        shutil.copy(TOK / f, out / f)
    del m

    sys.path.insert(0, str(LLAMA_SRC))
    sys.path.insert(0, str(LLAMA_SRC / "gguf-py"))
    import conversion.qwen4exp as q4
    q4.Qwen4ExpTextModel.set_vocab = set_vocab_plamo2
    import conversion.qwen as qw  # --hc 0 は Qwen3.5 の形(古い llama.cpp でも読める)
    qw.Qwen3_5TextModel.set_vocab = set_vocab_plamo2
    if a.compat:  # 重みをまとめずに書く(attn_qkv_gate / ssm_beta_alpha は 2026-11 の llama.cpp b12292 = PocketPal では読めない)
        qw.Qwen3_5TextModel._SHARED_INPUT_MERGES = ()
    f16 = out / f"{a.preset}_hc{a.hc}_random-f16.gguf"
    sys.argv = ["x", str(out), "--outfile", str(f16), "--outtype", "f16", "--no-mtp"]
    try:
        runpy.run_path(str(LLAMA_SRC / "convert_hf_to_gguf.py"), run_name="__main__")
    except SystemExit as e:
        if e.code not in (0, None):
            raise
    for q in ["Q4_K_M", "Q4_0"]:
        dst = out / f"{a.preset}_hc{a.hc}_random-{q}.gguf"
        r = subprocess.run([str(LLAMA_BIN / "llama-quantize.exe"), str(f16), str(dst), q],
                           capture_output=True, env={"CUDA_VISIBLE_DEVICES": "", "SYSTEMROOT": r"C:\Windows"})
        if r.returncode != 0:
            print(r.stderr.decode("utf-8", "replace")[-2000:])
            raise SystemExit(f"{q} の量子化に失敗")
        print(f"{dst.name}: {dst.stat().st_size / 1e6:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
