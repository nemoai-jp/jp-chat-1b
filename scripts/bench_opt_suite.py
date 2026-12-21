"""jp-chat-1b 高速化実装の GPU 数値一致テスト & 速度ベンチマーク一式。
jobboard.py run --quiet 経由で実行する想定。完了時(エラー含む)に指定の予約IDを自動解除する。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = str(ROOT / "tools" / "venv" / "Scripts" / "python.exe")
JOBBOARD = r"C:\Users\mashi\Desktop\jobboard\jobboard.py"


def run_cmd(title: str, cmd: list[str]) -> tuple[int, str]:
    print(f"\n{'=' * 72}\n=== {title}\n{'=' * 72}", flush=True)
    t0 = time.time()
    p = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    dt = time.time() - t0
    print(p.stdout, flush=True)
    print(f"--- [{title}] exit={p.returncode} ({dt:.1f}s) ---", flush=True)
    return p.returncode, p.stdout


def parse_bench(out: str) -> dict | None:
    m = re.findall(r"BENCH (\{.*\})", out)
    return json.loads(m[-1]) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resv-id", type=int, default=0, help="終了時に自動解除する jobboard 予約 ID")
    ap.add_argument("--steps", type=int, default=8, help="各ベンチのステップ数(最初の compile を除いて計測)")
    a = ap.parse_args()

    results = []
    try:
        # 1. GPU 数値一致テスト (test_fast_path.py)
        rc, _ = run_cmd("1. GPU 数値一致テスト (test_fast_path.py)", [PY, "scripts/test_fast_path.py"])
        results.append(("test_fast_path", {"ok": rc == 0}))

        # 2. FusedBagLinearCE GPU 数値一致テスト
        bag_test = (
            "import sys, torch; sys.path.insert(0, 'scripts'); import qwen4_model as qm; "
            "torch.manual_seed(0); "
            "h = torch.randn(256, 128, device='cuda', dtype=torch.bfloat16, requires_grad=True); "
            "w = torch.randn(2048, 128, device='cuda', dtype=torch.bfloat16, requires_grad=True); "
            "tc = torch.randint(0, 2048, (256, 8), device='cuda'); tc[0, 1] = tc[0, 0]; "
            "wts = (1.0 / torch.arange(1, 9, device='cuda', dtype=torch.float32)); wts /= wts.sum(); "
            "qm.FUSED_CE = False; "
            "with torch.autocast('cuda', dtype=torch.bfloat16): l0, _ = qm.chunked_bag_ce(h, w, tc, wts, chunk=128); "
            "l0.backward(); gh0, gw0 = h.grad.clone(), w.grad.clone(); h.grad = w.grad = None; "
            "qm.FUSED_CE = True; "
            "with torch.autocast('cuda', dtype=torch.bfloat16): l1, _ = qm.chunked_bag_ce(h, w, tc, wts, chunk=128); "
            "l1.backward(); gh1, gw1 = h.grad.clone(), w.grad.clone(); "
            "dl = abs(l0.item() - l1.item()); dgh = (gh0 - gh1).float().abs().max().item(); dgw = (gw0 - gw1).float().abs().max().item(); "
            "print(f'FusedBagLinearCE GPU diff: loss={dl:.4e}, dh={dgh:.4e}, dw={dgw:.4e}'); "
            "assert dl < 0.05 and dgh < 0.05 and dgw < 0.05"
        )
        rc, _ = run_cmd("2. FusedBagLinearCE GPU 数値一致テスト", [PY, "-c", bag_test])
        results.append(("fused_bag_ce_gpu", {"ok": rc == 0}))

        # 共通 v1 構成 (m1 0.76B, 65536 tok/step)
        base_common = [
            PY, "scripts/train.py",
            "--arch", "qwen4", "--preset", "m1", "--pattern", "DDGDDGDDGDDGDDGDDGDDGDDGDDGG",
            "--fused-ce", "--fast",
            "--muon-bf16", "--muon-chunk", "4", "--muon-variant", "plus",
            "--lr", "0.02", "--adam-lr", "0.003", "--tokens", "12050000000",
            "--bench", str(a.steps), "--mem-report",
        ]

        cases = [
            ("v1_tst_bf16_ckpt75 (改善後ベース: DocMask+HC+FusedBagCE)",
             ["--run", "b_tst_base", "--ckpt-act", "--ckpt-frac", "0.75", "--batch", "1", "--accum", "32", "--tst", "8:0.45", "--tst-pow"]),
            ("v1_tst_bf16_offload_ckpt0 (CPUオフロード + 再計算ゼロ)",
             ["--run", "b_tst_off0", "--offload", "--batch", "1", "--accum", "32", "--tst", "8:0.45", "--tst-pow"]),
            ("v1_tst_bf16_offload_ckpt0_seq1024 (オフロード + 再計算ゼロ + TST seq=1024)",
             ["--run", "b_tst_off0_s1024", "--offload", "--batch", "2", "--accum", "16", "--tst", "8:0.45", "--tst-pow", "--tst-seq", "1024"]),
            ("v1_tst_fp8_offload_ckpt0 (オフロード + 再計算ゼロ + compiled FP8)",
             ["--run", "b_tst_fp8", "--offload", "--lowp", "fp8", "--batch", "1", "--accum", "32", "--tst", "8:0.45", "--tst-pow"]),
            ("v1_plain_bf16_offload_ckpt0 (後半55%通常フェーズ: オフロード + 再計算ゼロ)",
             ["--run", "b_pln_off0", "--offload", "--batch", "1", "--accum", "32"]),
            ("v1_plain_fp8_offload_ckpt0 (後半55%通常フェーズ: オフロード + 再計算ゼロ + compiled FP8)",
             ["--run", "b_pln_fp8", "--offload", "--lowp", "fp8", "--batch", "1", "--accum", "32"]),
        ]

        for label, extra in cases:
            rc, out = run_cmd(label, base_common + extra)
            info = parse_bench(out)
            if rc != 0 and "--offload" in extra and "--ckpt-act" not in extra:
                # もし ckpt=0 で VRAM 超過したら ckpt-frac 0.25 でフォールバック計測
                print(f"[fallback] {label} failed (rc={rc}), retrying with --ckpt-act --ckpt-frac 0.25", flush=True)
                rc, out = run_cmd(label + " [fallback ckpt=0.25]", base_common + extra + ["--ckpt-act", "--ckpt-frac", "0.25"])
                info = parse_bench(out)
                if info:
                    info["fallback"] = "ckpt_frac=0.25"
            results.append((label, info or {"rc": rc}))

        print(f"\n{'=' * 72}\n=== SUMMARY (12.05B 計算トークン所要日数換算) ===\n{'=' * 72}", flush=True)
        for label, info in results:
            if isinstance(info, dict) and "tok_s" in info:
                days = 12_050_000_000 / info["tok_s"] / 86400
                print(f"  {info['tok_s']:6d} tok/s  ({days:4.1f} 日)  VRAM {info['mem_gb']:5.2f} GB  | {label}", flush=True)
            else:
                print(f"  {info}  | {label}", flush=True)
        (ROOT / "data" / "bench_opt_summary.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    finally:
        if a.resv_id:
            print(f"\n[cleanup] jobboard 予約 #{a.resv_id} を解除します...", flush=True)
            subprocess.run([sys.executable, JOBBOARD, "unreserve", str(a.resv_id)], check=False)


if __name__ == "__main__":
    main()
