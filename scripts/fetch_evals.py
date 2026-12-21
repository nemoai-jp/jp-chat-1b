"""評価用データを Hugging Face から data/eval/<名前>/ に取る(2026-12-12)。データだけで、コードは実行しない。
取ったあと、各 README のライセンスを一覧にする(Zenodo のノートに書く)。"""
import re
import sys
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "data" / "eval"
SETS = {
    "jmmlu": "nlp-waseda/JMMLU",
    "jmmlu_ccbysa": "nlp-waseda/JMMLU_CC-BY-SA",
    "niilc": "sbintuitions/niilc-qa",
    "jsquad": "sbintuitions/JSQuAD",
    "jemhopqa": "sbintuitions/JEMHopQA",
    "jnli": "zenless-lab/jnli",
    "kuci": "zenless-lab/kuci",
    "xwinograd_ja": "polm-stability/xwinograd-ja",
    "jcm": "zenless-lab/jcommonsensemorality",
    "elyza100": "elyza/ELYZA-tasks-100",
    "ja_mt_bench": "tokyotech-llm/swallow_japanese_mt_bench",
    "ja_rp_bench": "Aratako/Japanese-RP-Bench-testdata-SFW",
}
api = HfApi()
only = sys.argv[1:]
for name, repo in SETS.items():
    if only and name not in only:
        continue
    d = EVAL / name
    try:
        files = api.list_repo_files(repo, repo_type="dataset")
        size = sum((f.size or 0) for f in api.dataset_info(repo, files_metadata=True).siblings)
        if size > 500e6:
            print(f"飛ばす(大きい {size / 1e6:.0f}MB): {repo}")
            continue
        snapshot_download(repo, repo_type="dataset", local_dir=d, allow_patterns=["*.md", "*.json", "*.jsonl", "*.parquet", "*.csv", "*.tsv", "*.txt"])
        readme = (d / "README.md").read_text(encoding="utf-8", errors="replace") if (d / "README.md").exists() else ""
        lic = re.search(r"^license:\s*(.+)$", readme, re.M)
        print(f"{name:14s} {repo:45s} {size / 1e6:7.1f}MB  license: {lic.group(1).strip() if lic else '?'}  files: {len(files)}")
    except Exception as e:  # noqa: BLE001
        print(f"失敗: {repo}: {e}")
