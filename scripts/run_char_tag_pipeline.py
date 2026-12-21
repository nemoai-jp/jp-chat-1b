"""無検閲 27B LLM 起動 → 教師ラベリング → 軽量分類器学習 → 23 ソース一括タグ付与 を 1 本で自動実行する。
jobboard.py run --gpu で包んで起動すること:
  python C:/Users/mashi/Desktop/jobboard/jobboard.py run --gpu --name "jp-chat-1b 無検閲27Bキャラ・NSFWタグ付け" --owner jp-chat-1b --est 45 -- \
      tools/venv/Scripts/python.exe scripts/run_char_tag_pipeline.py --n 3000
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = str(ROOT / "tools" / "venv" / "Scripts" / "python.exe")
SCRIPT = str(ROOT / "scripts" / "tag_char_nsfw.py")


def wait_health(port: int, timeout: int = 300) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if json.loads(r.read()).get("status") == "ok":
                    return True
        except Exception:
            time.sleep(2)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1500, help="無検閲 27B で作成する教師ラベル数(分類器学習には 1500〜2000 件で十分)")
    ap.add_argument("--port", type=int, default=8361)
    ap.add_argument("--parallel", type=int, default=2)
    ap.add_argument("--model", default=r"E:\LLM\Qwen3.8-27B-無検閲\Huihui-Qwen3.8-27B-abliterated-Q4_K.gguf")
    ap.add_argument("--auto-swap", action="store_true", help="タグ付け後に data/text へ自動入替まで行う")
    a = ap.parse_args()

    srv_log = open(ROOT / "data" / "label" / "uncensored_tagger_server.log", "w", encoding="utf-8")
    srv = subprocess.Popen(
        [PY, SCRIPT, "server", "--model", a.model, "--port", str(a.port), "--parallel", str(a.parallel)],
        cwd=ROOT, stdout=srv_log, stderr=subprocess.STDOUT,
    )
    try:
        print(f"無検閲 27B サーバー起動待機 (port={a.port})...", flush=True)
        if not wait_health(a.port, timeout=300):
            raise SystemExit("サーバーが起動しませんでした。data/label/uncensored_tagger_server.log を確認してください")
        print("サーバー起動 OK。教師ラベリング開始...", flush=True)
        subprocess.run(
            [PY, SCRIPT, "label", "--url", f"http://127.0.0.1:{a.port}", "--n", str(a.n), "--parallel", str(a.parallel)],
            cwd=ROOT, check=True,
        )
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=30)
        except subprocess.TimeoutExpired:
            srv.kill()
        srv_log.close()
        print("無検閲 27B サーバー停止完了。", flush=True)

    # CPU のみで分類器学習 → 全 23 ソース適用
    subprocess.run([PY, SCRIPT, "train-clf"], cwd=ROOT, check=True)
    subprocess.run([PY, SCRIPT, "apply"], cwd=ROOT, check=True)
    if a.auto_swap:
        subprocess.run([PY, SCRIPT, "swap"], cwd=ROOT, check=True)
    print("全パイプライン完了! 入れ替え後に scripts/tokenize_corpus.py で対象ソースを再トークン化してください。", flush=True)


if __name__ == "__main__":
    main()
