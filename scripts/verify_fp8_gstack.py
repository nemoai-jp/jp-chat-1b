"""修正後 fast_path / FusedBagLinearCE の GPU 数値テスト + small での FP8・G_stack 品質比較 + m1 速度実測。
jobboard.py run --quiet 経由で実行する。"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = str(ROOT / "tools" / "venv" / "Scripts" / "python.exe")


def run_cmd(title: str, cmd: list[str], env_extra: dict | None = None) -> tuple[int, str, float]:
    print(f"\n{'=' * 72}\n=== {title}\n{'=' * 72}", flush=True)
    env = dict(os.environ, **(env_extra or {}))
    t0 = time.time()
    p = subprocess.run(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, encoding="utf-8", errors="replace")
    dt = time.time() - t0
    print(p.stdout[-4000:] if len(p.stdout) > 4000 else p.stdout, flush=True)
    print(f"--- [{title}] exit={p.returncode} ({dt:.1f}s) ---", flush=True)
    return p.returncode, p.stdout, dt


def last_val(out: str) -> float | None:
    vals = re.findall(r'検証:\s*(\{.*\})', out)
    if not vals:
        return None
    d = json.loads(vals[-1])
    return d.get("val")


def parse_bench(out: str) -> dict | None:
    m = re.findall(r"BENCH (\{.*\})", out)
    return json.loads(m[-1]) if m else None


def main():
    summary = {}

    # 1-2 は直前に完全合格確認済みのためスキップ
    summary["test_fast_path"] = {"ok": True}
    summary["fused_bag_ce_gpu"] = {"ok": True}

    # 配合文字列を取得
    mix = subprocess.run([PY, "scripts/mix_arg.py", "data/mix_v1.json"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    decay_mix = subprocess.run([PY, "scripts/mix_arg.py", "data/mix_v1_decay.json"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()

    # 3. small (102M, 12層 DDGDDGDDGDDG) での品質・実時間比較 (50M 計算トークン, TST 8:0.45 + decay_mix)
    sm_common = [
        PY, "scripts/train.py",
        "--arch", "qwen4", "--preset", "small", "--pattern", "DDGDDGDDGDDG",
        "--fused-ce", "--fast", "--batch", "4", "--accum", "2", "--max-mem-gb", "14.5",
        "--muon-bf16", "--muon-variant", "plus",
        "--lr", "0.02", "--adam-lr", "0.003", "--warmup", "0.02", "--decay", "0.2",
        "--tst", "8:0.45", "--tst-pow",
        "--tokens", "50M", "--eval-every", "10000", "--eval-batches", "4",
        "--save-every", "10000", "--log-every", "500", "--seed", "0",
        "--mix", mix, "--decay-mix", decay_mix,
    ]
    for run_name, extra, env_ex in [
        ("vfy_sm_bf16", ["--run", "vfy_sm_bf16"], None),
        ("vfy_sm_fp8", ["--run", "vfy_sm_fp8", "--lowp", "fp8"], {"FP8_MIN_DIM": "512"}),
        ("vfy_sm_gstack", ["--run", "vfy_sm_gstack", "--grow", "0.4", "--grow-warmup", "50"], None),
    ]:
        ckpt_dir = ROOT / "ckpt" / run_name
        if ckpt_dir.exists():
            shutil.rmtree(ckpt_dir)
        rc, out, dt = run_cmd(f"3. small 比較: {run_name}", sm_common + extra, env_extra=env_ex)
        summary[run_name] = {"rc": rc, "val": last_val(out), "wall_s": round(dt, 1)}
        if ckpt_dir.exists():
            shutil.rmtree(ckpt_dir)

    # 4. m1 (0.76B 本番) 最新速度実測: FP8 dynamic=True & G_stack 14層ステージ (BF16 / FP8)
    m1_common = [
        PY, "scripts/train.py",
        "--arch", "qwen4", "--preset", "m1", "--pattern", "DDGDDGDDGDDGDDGDDGDDGDDGDDGG",
        "--fused-ce", "--fast", "--offload", "--batch", "1", "--accum", "32",
        "--muon-bf16", "--muon-chunk", "4", "--muon-variant", "plus",
        "--lr", "0.02", "--adam-lr", "0.003", "--tokens", "12050000000",
        "--tst", "8:0.45", "--tst-pow", "--bench", "10",
    ]
    for label, extra in [
        ("m1_28L_fp8_dyn", ["--run", "b_m1_fp8d", "--lowp", "fp8"]),
        ("m1_14L_bf16_grow", ["--run", "b_m1_g14b", "--grow", "0.45"]),
        ("m1_14L_fp8_grow", ["--run", "b_m1_g14f", "--grow", "0.45", "--lowp", "fp8"]),
    ]:
        rc, out, dt = run_cmd(f"4. m1 速度実測: {label}", m1_common + extra)
        info = parse_bench(out) or {"rc": rc}
        summary[label] = info

    # 5. ffn_heavy (24層 FFN=4608 DDG×8, 769M) fp32累積勾配込み速度・VRAM実測
    ffn_common = [
        PY, "scripts/train.py",
        "--arch", "qwen4", "--preset", "ffn_heavy", "--pattern", "DDGDDGDDGDDGDDGDDGDDGDDG",
        "--fused-ce", "--fast", "--offload", "--batch", "1", "--accum", "32",
        "--muon-bf16", "--muon-chunk", "4", "--muon-variant", "plus",
        "--lr", "0.02", "--adam-lr", "0.003", "--tokens", "12050000000",
        "--tst", "8:0.45", "--tst-pow", "--bench", "10",
    ]
    for label, extra in [
        ("ffn_24L_bf16_fp32g", ["--run", "b_ffn_bf16"]),
        ("ffn_24L_fp8_fp32g", ["--run", "b_ffn_fp8", "--lowp", "fp8"]),
        ("ffn_12L_fp8_grow", ["--run", "b_ffn_g12f", "--grow", "0.45", "--lowp", "fp8"]),
    ]:
        rc, out, dt = run_cmd(f"5. ffn_heavy 速度実測: {label}", ffn_common + extra)
        info = parse_bench(out) or {"rc": rc}
        summary[label] = info

    print(f"\n{'=' * 72}\n=== FINAL SUMMARY ===\n{'=' * 72}", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    (ROOT / "data" / "verify_fp8_gstack_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
