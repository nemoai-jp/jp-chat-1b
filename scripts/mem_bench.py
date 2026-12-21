"""m1 のメモリを減らす設定を順に試して、速さとメモリを測る(2026-12-12)。scripts/train_dev.py を使う。
結果は data/mem_bench.log に追記する。GPU を占有するので jobboard の --gpu で包む。"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
BASE = ["--bench", "12", "--arch", "qwen4", "--preset", "m1", "--pattern", "DDG" * 9 + "G", "--fused-ce",
        "--fast", "--ckpt-act", "--batch", "2", "--accum", "16", "--mem-report"]
RUNS = {
    "mb_fp8": ["--lowp", "fp8"],
    "mb_fp8_mbf16": ["--lowp", "fp8", "--muon-bf16"],
    "mb_fp8_mbf16_ch4": ["--lowp", "fp8", "--muon-bf16", "--muon-chunk", "4"],
    "mb_fp8_mbf16_ch4_ck50": ["--lowp", "fp8", "--muon-bf16", "--muon-chunk", "4", "--ckpt-frac", "0.5"],
    "mb_bf16_mbf16_ch4": ["--muon-bf16", "--muon-chunk", "4"],
}
# 小さい実験(small、注意 2:1)の設定: 計算し直しを外す・1 回に流す行数を増やす。数式は同じ(batch 8 のまま)か、行数だけ変える
SMALL = ["--bench", "40", "--arch", "qwen4", "--preset", "small", "--pattern", "DDG" * 4, "--mem-report"]
SMALL_RUNS = {
    "sb_ck_b8": ["--ckpt-act", "--batch", "8"],          # 今の設定
    "sb_nock_b8": ["--batch", "8"],                      # 計算し直しなし(数式は同じ)
    "sb_nock_b4x2": ["--batch", "4", "--accum", "2"],    # 同じトークン/更新を 2 回に分けて
    "sb_nock_b16": ["--batch", "16"],                    # 1 回に倍(更新あたりのトークンも倍)
}
only = sys.argv[1:]
with open(ROOT / "data" / "mem_bench.log", "a", encoding="utf-8") as log:
    todo = [(n, SMALL + e) for n, e in SMALL_RUNS.items()] + [(n, BASE + e) for n, e in RUNS.items()]
    for name, args in todo:
        if only and name not in only:
            continue
        cmd = [PY, str(ROOT / "scripts" / "train_dev.py"), "--run", name] + args
        log.write("==== " + " ".join(cmd[1:]) + "\n")
        log.flush()
        subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
