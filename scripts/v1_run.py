"""v1 本番を起動する(手元)。同じコマンドで続きから再開する。
  python scripts/jobboard 経由: jobboard.py run --gpu --est <分> --name "jp-chat-1b v1 本番" --owner jp-chat-1b -- \
      tools/venv/Scripts/python.exe scripts/v1_run.py
  --dry: 渡す引数を表示するだけ"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
cfg = json.loads((ROOT / "configs" / "v1.json").read_text(encoding="utf-8"))
mix = subprocess.run([sys.executable, str(ROOT / "scripts" / "mix_arg.py"), str(ROOT / cfg["mix_file"])],
                     capture_output=True, text=True, encoding="utf-8", check=True).stdout.strip()
args = ["--run", cfg["run"], "--tokens", str(cfg["compute_tokens"]), *cfg["args"], "--mix", mix]
decay_mix = ""
if cfg.get("decay_mix_file"):
    decay_mix = subprocess.run([sys.executable, str(ROOT / "scripts" / "mix_arg.py"), str(ROOT / cfg["decay_mix_file"])],
                               capture_output=True, text=True, encoding="utf-8", check=True).stdout.strip()
    args += ["--decay-mix", decay_mix]
if cfg["muon_variant"]:
    args += ["--muon-variant", cfg["muon_variant"]]
extra = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []  # 試験用に足す引数
args += extra
if "--dry" in sys.argv:
    steps = cfg["compute_tokens"] // 65536
    print(" ".join("<mix_v1>" if a == mix else ("<decay_mix>" if decay_mix and a == decay_mix else a) for a in args))
    exp = float(args[args.index("--expect-tok-s") + 1]) if "--expect-tok-s" in args else 4600.0
    print(f"ステップ {steps:,}  想定 {exp:,.0f} トークン/秒なら {cfg['compute_tokens'] / exp / 86400:.1f} 日")
    sys.exit(0)
sys.exit(subprocess.run([sys.executable, str(ROOT / "scripts" / "train.py"), *args], cwd=ROOT).returncode)
