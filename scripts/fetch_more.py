"""データを増やす(2026-12-10 の計画)ための元データを取ってくる。

  python scripts/fetch_more.py all      # 下の3つを順に
  python scripts/fetch_more.py wiki     # 日本語 Wikipedia 2025-06(OmniAICreator/Japanese-Wikipedia-202506、CC BY-SA 4.0、7.7GB)
  python scripts/fetch_more.py kokkai   # 国会会議録(geniacllm/kokkai_v2、Apache-2.0、3.9GB)
  python scripts/fetch_more.py edu [N]  # 英語 FineWeb-Edu sample/10BT の先頭 N ファイル(ODC-By、1ファイル約 1.9GB。既定 5)

置き場は E: ドライブ。途中で止めても、もう一度打てば続きから取る(huggingface_hub が済んだファイルを飛ばす)。
"""
from __future__ import annotations

import sys
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

DEST = {
    "wiki": ("OmniAICreator/Japanese-Wikipedia-202506", Path(r"E:\jp-chat-1b-wiki\raw\202506"), None),
    "kokkai": ("geniacllm/kokkai_v2", Path(r"E:\jp-chat-1b-data\raw_more\kokkai_v2"), None),
    "edu": ("HuggingFaceFW/fineweb-edu", Path(r"E:\jp-chat-1b-data\raw_more\fineweb-edu"), "sample/10BT/"),
}


def main():
    if sys.argv[1] == "all":  # wiki → kokkai → edu の順に
        for w in ("wiki", "kokkai", "edu"):
            sys.argv[1:] = [w]
            main()
        return
    what = sys.argv[1]
    repo, dest, prefix = DEST[what]
    dest.parent.mkdir(parents=True, exist_ok=True)
    allow = None
    if prefix:
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 5
        files = sorted(f.path for f in HfApi().list_repo_tree(repo, repo_type="dataset", path_in_repo=prefix.rstrip("/"))
                       if f.path.endswith(".parquet"))
        allow = files[:n]
        print(f"{repo}: {len(files)} ファイル中 {len(allow)} を取る", flush=True)
    p = snapshot_download(repo, repo_type="dataset", local_dir=dest, allow_patterns=allow, max_workers=4)
    size = sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file())
    print(f"done {what}: {dest}  {size / 2**30:.1f} GiB", flush=True)


if __name__ == "__main__":
    main()
