"""0.77B (ffn_heavy: 24層・FFN4608・DDG×8) + Muon+ の学習率 3 点検証スクリプト。

ローカル 5060 Ti でも Colab A100/G4 でも同じコマンドで動く。
例:
  # ローカル (jobboard 経由)
  python C:/Users/mashi/Desktop/jobboard/jobboard.py run --gpu --est 150 --name "jp-chat-1b 0.77B LR 3点検証" --owner jp-chat-1b -- ^
      tools/venv/Scripts/python.exe scripts/lr_check_076b.py --offload --batch 1 --accum 32

  # Colab A100 80GB (約25〜30分・約5単位)
  python scripts/lr_check_076b.py --batch 4 --accum 8 --tokens 15M
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def last_val(out: str) -> dict | None:
    vals = re.findall(r"検証:\s*(\{.*\})", out)
    return json.loads(vals[-1]) if vals else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lrs", default="0.01,0.02,0.03", help="Muon の学習率候補(カンマ区切り)")
    ap.add_argument("--adam-ratio", type=float, default=0.15, help="adam_lr = lr * adam_ratio")
    ap.add_argument("--tokens", default="15M", help="1条件あたりの計算トークン数(15M = 228ステップ)")
    ap.add_argument("--preset", default="ffn_heavy")
    ap.add_argument("--pattern", default="DDG" * 8)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--offload", action="store_true", help="ローカル 16GB 用 CPU オフロード")
    ap.add_argument("--lowp", default="bf16", choices=["bf16", "fp8"])
    ap.add_argument("--muon-variant", default="plus", choices=["", "plus", "vs"])
    ap.add_argument("--mix-file", default="", help="指定時は mix_arg.py 経由で配合を渡す(未指定で全データ比率)")
    ap.add_argument("--eval-batches", type=int, default=4)
    ap.add_argument("--max-mem-gb", type=float, default=0.0)
    ap.add_argument("--keep-ckpt", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "data" / "lr_check_076b.json"))
    a = ap.parse_args()

    mix_arg = []
    if a.mix_file:
        mix = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "mix_arg.py"), str(Path(a.mix_file))],
            cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True,
        ).stdout.strip()
        mix_arg = ["--mix", mix]

    lrs = [float(x) for x in a.lrs.split(",") if x.strip()]
    results = []
    for lr in lrs:
        adam_lr = round(lr * a.adam_ratio, 6)
        run_name = f"lrchk_{a.preset}_{lr:g}".replace(".", "p")
        ckpt_dir = ROOT / "ckpt" / run_name
        if ckpt_dir.exists():
            shutil.rmtree(ckpt_dir)
        cmd = [
            sys.executable, str(ROOT / "scripts" / "train.py"),
            "--run", run_name,
            "--arch", "qwen4", "--preset", a.preset, "--pattern", a.pattern,
            "--fused-ce", "--fast",
            "--batch", str(a.batch), "--accum", str(a.accum),
            "--muon-bf16", "--muon-chunk", "4", "--muon-variant", a.muon_variant,
            "--lowp", a.lowp,
            "--lr", str(lr), "--adam-lr", str(adam_lr),
            "--warmup", "0.05", "--decay", "0.2",
            "--tst", "8:0.45", "--tst-pow",
            "--tokens", a.tokens,
            "--eval-every", "100000", "--eval-batches", str(a.eval_batches),
            "--save-every", "100000", "--log-every", "20", "--seed", "0",
            *mix_arg,
        ]
        if a.offload:
            cmd.append("--offload")
        if a.max_mem_gb > 0:
            cmd += ["--max-mem-gb", str(a.max_mem_gb)]
        print(f"\n=== LR check: lr={lr}, adam_lr={adam_lr} ({run_name}) ===", flush=True)
        t0 = time.time()
        p = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, encoding="utf-8", errors="replace")
        dt = time.time() - t0
        print(p.stdout[-2500:] if len(p.stdout) > 2500 else p.stdout, flush=True)
        ev = last_val(p.stdout) or {}
        rec = dict(lr=lr, adam_lr=adam_lr, rc=p.returncode, sec=round(dt, 1),
                   val=ev.get("val"), eval=ev)
        results.append(rec)
        print("RESULT:", json.dumps({k: v for k, v in rec.items() if k != "eval"}, ensure_ascii=False), flush=True)
        if not a.keep_ckpt and ckpt_dir.exists():
            shutil.rmtree(ckpt_dir)

    best = min((r for r in results if r["rc"] == 0 and r["val"] is not None),
               key=lambda r: r["val"], default=None)
    summary = dict(preset=a.preset, pattern=a.pattern, tokens=a.tokens,
                   muon_variant=a.muon_variant, lowp=a.lowp,
                   best_lr=best["lr"] if best else None, results=results)
    out_p = Path(a.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== SUMMARY ===")
    for r in results:
        print(f"  lr={r['lr']:<6g} adam_lr={r['adam_lr']:<8g} val={r['val']}  rc={r['rc']}  ({r['sec']}s)")
    if best:
        print(f"Best LR: {best['lr']} (val={best['val']:.4f})")


if __name__ == "__main__":
    main()
