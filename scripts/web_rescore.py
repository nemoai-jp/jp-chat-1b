"""FineWeb-2 jpn_Jpan の全 175 シャードを、選別プールと同じ分類器でもう一度採点して候補を作る(2026-12-10)。

前回のプールは 100 シャードだけで、候補(E:\\jp-chat-1b-web\\cand)も容量のため消した。
Web を増やすので、全シャードを手元だけで処理し直す(外の PC やトンネルは使わない)。
1シャードずつ取ってきて採点し、候補だけを cand に書いて、元のファイルは消す(ディスクに溜めない)。

  python scripts/web_rescore.py [並列数]      # 既定 6。済んだシャード(cand にあるもの)は飛ばす
  python scripts/web_rescore.py status

採点と足切りは scripts/pool_worker.py の process_shard と同じ(品質 2.8・文体 2.0・200 文字以上)。

取得(2026-12-11 書き換え): HF の配信は接続 1 本あたり 0.7MB/s ほどで頭打ちになる(本数にはほぼ比例して伸びる、
48 本で 33MB/s を実測)。hf_hub_download は 1 本で取るので 1 シャード(4.8GB)に 40〜80 分かかっていた。
いまは 32MB ずつに分けて CONNS 本で並列に取り、HF の公開する SHA-256 と照合する。
取得は本体のスレッドで先回りして進め、採点(別プロセス)と重ねる。
"""
from __future__ import annotations

import hashlib
import json
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

ROOT = Path(__file__).resolve().parent.parent
BASE = Path(r"E:\jp-chat-1b-web")
CAND = BASE / "cand"
RAW = BASE / "raw_tmp"
CLF = ROOT / "data" / "label" / "clf.npz"
REPO = "HuggingFaceFW/fineweb-2"
PREFIX = "data/jpn_Jpan/train"
DONE_LOG = BASE / "rescore_done.jsonl"

CONNS = 48             # 1 シャードを取る接続の数
CHUNK = 32 << 20       # 1 回の範囲取得の大きさ
PREFETCH = 2           # 採点の空きを待つシャードを、何個まで先に取っておくか


def shard_files() -> list[str]:
    from huggingface_hub import HfApi
    fs = [f.path for f in HfApi().list_repo_tree(REPO, repo_type="dataset", path_in_repo=PREFIX)
          if f.path.endswith(".parquet")]
    return sorted(fs)


def stem(path: str) -> str:
    return Path(path).stem


def fetch(path: str, dest: Path) -> str:
    """範囲指定で並列に取る。返り値は HF の SHA-256(照合は採点側で)"""
    import requests
    url = f"https://huggingface.co/datasets/{REPO}/resolve/main/{path}"
    h = requests.head(url, allow_redirects=False, timeout=60)
    h.raise_for_status()
    size = int(h.headers["x-linked-size"])
    sha = h.headers.get("x-linked-etag", "").strip('"')
    part = dest.with_suffix(".part")
    with open(part, "wb") as f:
        f.truncate(size)
    ranges = [(o, min(o + CHUNK, size) - 1) for o in range(0, size, CHUNK)]
    local = threading.local()

    def get(rg):
        a, b = rg
        pos = a
        for attempt in range(10):
            try:
                if not hasattr(local, "s"):
                    local.s = requests.Session()
                with local.s.get(url, headers={"Range": f"bytes={pos}-{b}"}, stream=True,
                                 timeout=(30, 60), allow_redirects=True) as r:
                    if r.status_code != 206:
                        raise OSError(f"HTTP {r.status_code}")
                    with open(part, "r+b") as f:
                        f.seek(pos)
                        for blk in r.iter_content(1 << 20):
                            f.write(blk)
                            pos += len(blk)
                if pos == b + 1:
                    return
                raise OSError(f"短い {pos - a}/{b - a + 1}")
            except Exception:  # noqa: BLE001 — 途中から取り直す
                time.sleep(min(30, 2 ** attempt))
        raise OSError(f"範囲 {a}-{b} を取れない")

    with ThreadPoolExecutor(CONNS) as ex:
        list(ex.map(get, ranges))
    part.replace(dest)
    return sha


def score(path: str, local: str, sha: str, dl_min: float) -> dict:
    from pool_worker import process_shard
    from web_select import LinearClf
    local = Path(local)
    t0 = time.time()
    if sha:
        hs = hashlib.sha256()
        with open(local, "rb") as f:
            while blk := f.read(16 << 20):
                hs.update(blk)
        if hs.hexdigest() != sha:
            local.unlink()
            raise OSError(f"SHA-256 が合わない({stem(path)})")
    out = CAND / f"{stem(path)}.parquet"
    res = process_shard(local, out, LinearClf(CLF), lambda *a: None)
    local.unlink()
    res.update(shard=stem(path), dl_min=dl_min, score_min=round((time.time() - t0) / 60, 1))
    return res


def main():
    if sys.argv[1:2] == ["status"]:
        done = [json.loads(l) for l in DONE_LOG.open(encoding="utf-8")] if DONE_LOG.exists() else []
        print(f"済み {len(done)} / 175  候補 {sum(d['kept'] for d in done):,} 文書  "
              f"{sum(d['chars'] for d in done) / 1e9:.1f}B 文字")
        return
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    CAND.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    todo = [f for f in shard_files() if not (CAND / f"{stem(f)}.parquet").exists()]
    print(f"残り {len(todo)} シャード、採点 {n} 並列、取得 {CONNS} 接続", flush=True)

    pending: dict = {}

    def harvest(block: bool):
        done, _ = wait(list(pending), timeout=None if block else 0, return_when=FIRST_COMPLETED)
        for fu in done:
            p = pending.pop(fu)
            try:
                r = fu.result()
            except Exception as e:  # noqa: BLE001
                print(f"失敗 {stem(p)}: {type(e).__name__}: {e}", flush=True)
                continue
            with DONE_LOG.open("a", encoding="utf-8") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"{r['shard']}: 候補 {r['kept']:,} / {r['docs']:,}  {r['chars'] / 1e9:.2f}B 文字  "
                  f"取得 {r['dl_min']} 分  採点 {r['score_min']} 分", flush=True)

    with ProcessPoolExecutor(n) as ex:
        for p in todo:
            while len(pending) >= n + PREFETCH:
                harvest(True)
            t0 = time.time()
            try:
                sha = fetch(p, RAW / f"{stem(p)}.parquet")
            except Exception as e:  # noqa: BLE001
                print(f"取得失敗 {stem(p)}: {type(e).__name__}: {e}", flush=True)
                continue
            dl = round((time.time() - t0) / 60, 1)
            pending[ex.submit(score, p, str(RAW / f"{stem(p)}.parquet"), sha, dl)] = p
            harvest(False)
        while pending:
            harvest(True)
    print("全部済み", flush=True)


if __name__ == "__main__":
    main()
