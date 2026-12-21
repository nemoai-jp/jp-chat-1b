"""data/mix_v1.json(または引数のファイル)を train.py の --mix の文字列にする。倍率 0 の名前は外す。
  python scripts/train.py ... --mix "$(python scripts/mix_arg.py)"
"""
import json
import sys
from pathlib import Path

p = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "data" / "mix_v1.json"
mix = json.loads(p.read_text(encoding="utf-8"))["mix"]
print(",".join(f"{k}:{v:g}" for k, v in mix.items() if v > 0))
