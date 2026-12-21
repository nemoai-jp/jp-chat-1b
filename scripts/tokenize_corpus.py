"""data/text/<名前>/part-*.txt を llama-tokenize でトークン化し、data/tokenized/<名前>/part-*.bin に書く。

  python scripts/tokenize_corpus.py            # 全部(済んだものは飛ばす)
  python scripts/tokenize_corpus.py rp- aozora # 名前の一部で絞る
  ふつうは tokenize_all.bat から動かす(jobboard に載せ、見る画面 http://127.0.0.1:8352/ も開く)

.bin は uint32 のトークン id の並び(語彙 102,528 は uint16 に収まらない)。
トークン化の前に text_fix.fix で文章を直し、フィルターなしでそのままトークン化する(元の .txt は書き換えない)。
文書は <s>(1) で始まり </s>(2) で終わる。llama.cpp と同じ分割になる(Python 版は遅いので使わない)。
llama.dll を各プロセスで 1 回だけ読み込んで使う(fast_tok.py)。以前は小分けごとに llama-tokenize.exe を起動していて、
時間の 7〜8 割が起動だった(2026-12-13)。TOKENIZE_FAST=0 で以前のやり方に戻せる。失敗したファイルは記録して先へ進む。

進み具合は data/tokenize_live/ に書く(tokenize_monitor.py が読んで画面に出す):
  status.json     全体の進み・データごとの進み・よく出るトークンの数
  worker-<pid>.json  各プロセスが今どのファイルの何をしているか
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TEXT = ROOT / "data" / "text"
OUT = Path(os.environ.get("TOKENIZE_OUT") or ROOT / "data" / "tokenized")
LIVE = ROOT / "data" / "tokenize_live"
GGUF = ROOT / "data" / "tokenizers" / "jpchat_v3_gguf_plamo2" / "m.gguf"
VOCAB = 102_528
sys.path.insert(0, str(Path(__file__).parent))
LLAMA_BIN = Path(r"C:\Users\mashi\Desktop\Project-Yachiyo\for-claude3\qwen4-35b-a3b\llama-b12977-cuda13.5")
from text_fix import fix  # noqa: E402


CHUNK_CHARS = 400_000


def _write_json(path: Path, obj):
  tmp = path.with_suffix(f".{os.getpid()}.tmp")
  try:
    tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    for k in range(20):
      try:
        tmp.replace(path)
        return
      except PermissionError:
        time.sleep(0.05 * (k + 1))
    print(f"注意: {path.name} を書けなかった(画面の表示が少し遅れるだけ)", flush=True)
  except OSError as e:
    print(f"注意: {path.name} を書けなかった: {e}", flush=True)


def _live(src: Path, stage: str, **kw):
  _write_json(
    LIVE / f"worker-{os.getpid()}.json",
    {"pid": os.getpid(), "file": f"{src.parent.name}/{src.name}", "stage": stage, "t": time.time(), **kw},
  )


def tokenize(src: Path, dst: Path):
  env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
  _live(src, "読み込みと文章の直し")
  with _io_lock():
    raw = src.read_bytes()
  raw = raw.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
  text = fix(raw, src.parent.name)
  del raw
  _live(src, "フィルターなし")
  n_docs = text.count("<s>")
  filt = {"docs": n_docs, "removed": 0, "judge": "disabled"}
  dst.with_suffix(".filter.json").write_text(json.dumps(filt), encoding="utf-8")
  bounds, i = [], 0
  while i < len(text):
    j = text.find("<s>", i + CHUNK_CHARS) if i + CHUNK_CHARS < len(text) else -1
    j = len(text) if j < 0 else j
    bounds.append((i, j))
    i = j
  out, n_ids, part = [], 0, None
  for k, (i, j) in enumerate(bounds, 1):
    part = text[i:j]
    parts = bounds
    if k == 1 or k % 5 == 0 or k == len(parts):
      _live(src, "トークン化", chunk=k, chunks=len(parts), tokens=n_ids)
    if _TOK is not None:
      a = _TOK.tokenize(part)
    else:
      tmp_in = dst.with_suffix(".chunk.txt")
      tmp_in.write_text(part, encoding="utf-8", newline="\n")
      r = subprocess.run(
        [str(LLAMA_BIN / "llama-tokenize.exe"), "-m", str(GGUF), "-bf", str(tmp_in), "--ids", "--no-bos", "--log-disable"],
        capture_output=True,
        env=env,
        check=True,
      )
      a = np.array(json.loads(r.stdout), dtype=np.int64)
      tmp_in.unlink()
    out.append(a)
    n_ids += len(a)
  del text, part
  ids = np.concatenate(out).astype(np.uint32) if out else np.zeros(0, dtype=np.uint32)
  del out
  n_s = int((ids == 1).sum())
  assert n_s == n_docs, f"{src}: <s> のトークン {n_s} 個と文書数 {n_docs} が合わない"
  tmp = dst.with_suffix(".tmp")
  with _io_lock():
    ids.tofile(tmp)
    tmp.replace(dst)
  _live(src, "書き出し済み", tokens=len(ids))
  return len(ids), np.bincount(ids, minlength=VOCAB).astype(np.int64), filt


def self_test():
  print("フィルターの自己確認: スキップ(フィルターなし)", flush=True)


_TOK = None
_LOCK = None


class _NoLock:
  def __enter__(self):
    return self

  def __exit__(self, *a):
    return False


def _io_lock():
  return _LOCK if _LOCK is not None else _NoLock()


FAST_DLL = ROOT / "tools" / "llama-b13146-cpu"
USE_FAST = os.environ.get("TOKENIZE_FAST", "1") != "0"


def _init_worker(lock=None):
  global _TOK, _LOCK
  _LOCK = lock
  if USE_FAST:
    from fast_tok import FastTok
    _TOK = FastTok(FAST_DLL, GGUF)


def _job(j):
  try:
    return tokenize(*j)
  except Exception as e:
    import traceback
    return {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-2000:]}


def _top(counts: np.ndarray, k: int):
  idx = np.argsort(-counts)[:k]
  return [[int(i), int(counts[i])] for i in idx if counts[i] > 0]


def main(flt):
  self_test()
  LIVE.mkdir(parents=True, exist_ok=True)
  for f in LIVE.glob("worker-*.json"):
    f.unlink()
  jobs = []
  for d in sorted(TEXT.iterdir()):
    if not d.is_dir() or (flt and not any(f in d.name for f in flt)):
      continue
    (OUT / d.name).mkdir(parents=True, exist_ok=True)
    for p in sorted(d.glob("part-*.txt")):
      dst = OUT / d.name / (p.stem + ".bin")
      if not dst.exists() or dst.stat().st_mtime < p.stat().st_mtime:
        jobs.append((p, dst))
  jobs.sort(key=lambda j: -j[0].stat().st_size)
  src_info = {}
  for p, _ in jobs:
    s = src_info.setdefault(
      p.parent.name, {"files": 0, "bytes": 0, "done_files": 0, "done_bytes": 0, "tokens": 0, "docs": 0, "removed": 0}
    )
    s["files"] += 1
    s["bytes"] += p.stat().st_size
  total_bytes = sum(s["bytes"] for s in src_info.values())
  counts_all = np.zeros(VOCAB, dtype=np.int64)
  counts_src = {n: np.zeros(VOCAB, dtype=np.int64) for n in src_info}
  status = {
    "start": time.time(),
    "jobs": len(jobs),
    "done": 0,
    "total_bytes": total_bytes,
    "done_bytes": 0,
    "tokens": 0,
    "recent": [],
    "finished": False,
  }

  def write_status():
    status["sources"] = src_info
    status["top"] = _top(counts_all, 300)
    status["top_src"] = {n: _top(c, 60) for n, c in counts_src.items() if c.any()}
    status["t"] = time.time()
    _write_json(LIVE / "status.json", status)

  write_status()
  n_thr = int(os.environ.get("TOKENIZE_THREADS") or max(1, (os.cpu_count() or 4) // 2))
  print(
    f"ファイル {len(jobs)} 個、{total_bytes / 1e9:.1f}GB を {n_thr} 並列でトークン化"
    f"({'語彙を読み込んだまま' if USE_FAST else 'llama-tokenize.exe を毎回起動'})",
    flush=True,
  )
  status["failed"] = []
  import multiprocessing as mp
  io_lock = mp.Manager().Lock() if os.environ.get("TOKENIZE_IO_LOCK", "1") != "0" else None
  with ProcessPoolExecutor(n_thr, initializer=_init_worker, initargs=(io_lock,)) as ex:
    futs = {ex.submit(_job, j): j for j in jobs}
    for fu in as_completed(futs):
      p, dst = futs[fu]
      name, size = p.parent.name, p.stat().st_size
      try:
        res = fu.result()
      except Exception as e:
        res = {"error": f"{type(e).__name__}: {e}", "trace": ""}
      if isinstance(res, dict):
        status["failed"].append({"file": f"{name}/{p.name}", "error": res["error"], "t": time.time()})
        status["done"] += 1
        status["done_bytes"] += size
        write_status()
        print(f"失敗 {name}/{p.name}: {res['error']}\n{res['trace']}", flush=True)
        continue
      n, cnt, filt = res
      s = src_info[name]
      s["done_files"] += 1
      s["done_bytes"] += size
      s["tokens"] += n
      s["docs"] += filt["docs"]
      s["removed"] += filt["removed"]
      counts_all += cnt
      counts_src[name] += cnt
      status["done"] += 1
      status["done_bytes"] += size
      status["tokens"] += n
      status["recent"] = ([{"file": f"{name}/{p.name}", "tokens": n, "removed": filt["removed"], "docs": filt["docs"], "t": time.time()}] + status["recent"])[:20]
      write_status()
      print(f"{name}/{p.name}: {n:,} トークン  外した {filt['removed']:,}/{filt['docs']:,}", flush=True)
  status["finished"] = True
  write_status()
  print("\n名前                  トークン")
  total = 0
  for d in sorted(OUT.iterdir()):
    if d.is_dir():
      n = sum(f.stat().st_size for f in d.glob("*.bin")) // 4
      total += n
      print(f"{d.name:20s} {n / 1e6:9.1f}M")
  print(f"{'合計':20s} {total / 1e6:9.1f}M")
  print("\n名前                  外した文書")
  for d in sorted(OUT.iterdir()):
    fs = [json.loads(f.read_text(encoding="utf-8")) for f in d.glob("*.filter.json")] if d.is_dir() else []
    if fs:
      n, r = sum(x["docs"] for x in fs), sum(x["removed"] for x in fs)
      print(f"{d.name:20s} {r:9,d} / {n:,}({r / max(n, 1):.1%})")
  if status["failed"]:
    print(f"\n失敗したファイル {len(status['failed'])} 個(もう一度動かすと、これだけをやり直す):")
    for x in status["failed"]:
      print(f"  {x['file']}: {x['error']}")
    sys.exit(1)


if __name__ == "__main__":
  main(sys.argv[1:])
