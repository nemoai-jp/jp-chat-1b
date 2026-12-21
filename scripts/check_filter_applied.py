"""data/text/<名前>/part-*.txt を llama-tokenize でトークン化し、data/tokenized/<名前>/part-*.bin に書く。

  python scripts/tokenize_corpus.py            # 全部(済んだものは飛ばす)
  python scripts/tokenize_corpus.py rp- aozora # 名前の一部で絞る
  ふつうは tokenize_all.bat から動かす(jobboard に載せ、見る画面 http://127.0.0.1:8352/ も開く)

.bin は uint32 のトークン id の並び(語彙 102,528 は uint16 に収まらない)。
トークン化の前に text_fix.fix で文章を直し、nsfw_filter の判定に当たる文書を外す(元の .txt は書き換えない)。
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

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # numpy の計算用スレッドの置き場(1 プロセス 650MB ほど)を取らせない
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TEXT = ROOT / "data" / "text"
OUT = Path(os.environ.get("TOKENIZE_OUT") or ROOT / "data" / "tokenized")  # 実験が読んでいる間は別のフォルダ(例: data/tokenized_v1)に書く
LIVE = ROOT / "data" / "tokenize_live"
GGUF = ROOT / "data" / "tokenizers" / "jpchat_v3_gguf_plamo2" / "m.gguf"  # 文体タグ・キャラクタータグ・<|mode_assistant|> 入り
VOCAB = 102_528
sys.path.insert(0, str(Path(__file__).parent))
# 古いやり方(TOKENIZE_FAST=0)のときだけ使う。以前は qwen4_smoke から読んでいたが、あちらは torch を読み込み
# 1 プロセス 1.9GB のメモリを取る(20 並列で 50GB 近く)ので、ここに直接書く
LLAMA_BIN = Path(r"C:\Users\mashi\Desktop\Project-Yachiyo\for-claude3\qwen4-35b-a3b\llama-b12977-cuda13.5")
from nsfw_filter import blocked_for  # noqa: E402  未成年の性的な文書を外す(最新の判定をトークン化の時にもう一度かける)
from text_fix import fix  # noqa: E402  文章の直し(ルビ・空白行・文字化け・半角句読点・Web の「、⏎」)


CHUNK_CHARS = 400_000  # llama-tokenize は特殊トークンの多い長いファイルで時間が2乗以上に増える(6.4MB で40秒、34MB で数時間)ので、文書の境目で小分けにする


def _write_json(path: Path, obj):
    """Windows では見る画面(tokenize_monitor.py)が読んでいる最中だと置き換えが「アクセスが拒否」で失敗する。
    少し待って何度かやり直し、それでもだめなら今回は書かない(進み具合の記録のために仕事を落とさない)。
    2026-12-12 の実行では、これで 12 ファイルほどが失敗し、親の記録も 22:14 で止まった"""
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
    _write_json(LIVE / f"worker-{os.getpid()}.json",
                {"pid": os.getpid(), "file": f"{src.parent.name}/{src.name}", "stage": stage, "t": time.time(), **kw})


def tokenize(src: Path, dst: Path):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    _live(src, "読み込みと文章の直し")
    with _io_lock():  # 文章は E:(HDD)にあり、20 個が同時に読むと針が行き来して遅くなる(336% 混雑・27MB/秒)ので 1 つずつ読む
        raw = src.read_bytes()
    raw = raw.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")  # read_text と同じ改行の扱い
    text = fix(raw, src.parent.name)
    del raw
    # 文書は「<s>」で切る(データによって </s> の後に改行があったりなかったりするので、<s> の前で分ける)
    _live(src, "未成年の判定")
    head, *docs = text.split("<s>")
    blocked = blocked_for(src.parent.name)  # 成人向け・ロールプレイ・掲示板・小説は厳しい方の判定
    keep = [d for d in docs if not blocked(d)]
    text = head + "".join("<s>" + d for d in keep)
    # 外した数を残す(中身は残さない)
    filt = {"docs": len(docs), "removed": len(docs) - len(keep), "judge": blocked.__name__}
    n_docs = len(keep)  # = text.count("<s>")(split で <s> は全部取れているので同じ)
    del docs, keep, head  # 20 並列だとメモリが足りなくなるので、使い終わった写しはすぐ捨てる
    dst.with_suffix(".filter.json").write_text(json.dumps(filt), encoding="utf-8")
    bounds, i = [], 0  # 小分けは境目の位置だけ持ち、文章の写しは 1 つずつ作る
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
        if _TOK is not None:  # 語彙を読み込んだまま同じプロセスで(llama-tokenize と同じ結果になることは確かめ済み)
            a = _TOK.tokenize(part)
        else:  # 古いやり方: 小分けごとに llama-tokenize.exe を起動(1 回 0.9 秒ほど起動にかかる)
            tmp_in = dst.with_suffix(".chunk.txt")
            tmp_in.write_text(part, encoding="utf-8", newline="\n")
            r = subprocess.run([str(LLAMA_BIN / "llama-tokenize.exe"), "-m", str(GGUF), "-bf", str(tmp_in),
                                "--ids", "--no-bos", "--log-disable"],
                               capture_output=True, env=env, check=True)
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
    """フィルターが本当に外すかを、始める前に確かめる(2026-12-12、判定が常に「外さない」に書き換わっていたことがあったため)"""
    from nsfw_filter import is_blocked, is_blocked_strict
    assert is_blocked("セックス 高校生 射精"), "基本の判定が外さない。nsfw_filter.py を確かめること"
    assert is_blocked("セックス 同級生 射精"), "学校の場面の語が効いていない"
    assert not is_blocked("高校生が歩いている")
    assert is_blocked_strict("セックス 少女 射精"), "厳しい方の判定が外さない"
    assert blocked_for("glm46") is is_blocked_strict and blocked_for("web-v2") is is_blocked
    print("フィルターの自己確認: OK", flush=True)


_TOK = None
_LOCK = None


class _NoLock:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _io_lock():
    return _LOCK if _LOCK is not None else _NoLock()
FAST_DLL = ROOT / "tools" / "llama-b13146-cpu"  # llama.dll を Python から直接呼ぶ(CPU 版。CUDA 版 b12977 と出力が同じことは確かめ済み)
USE_FAST = os.environ.get("TOKENIZE_FAST", "1") != "0"  # 0 にすると古いやり方(llama-tokenize.exe を毎回起動)


def _init_worker(lock=None):
    global _TOK, _LOCK
    _LOCK = lock
    if USE_FAST:
        from fast_tok import FastTok
        _TOK = FastTok(FAST_DLL, GGUF)


def _job(j):
    try:
        return tokenize(*j)
    except Exception as e:  # 1 つの失敗で全体の記録が止まらないように、中身を文字にして親へ返す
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
    # 大きいファイルから先に始める(最後に大きいのが 1 つだけ残って待たされないように)
    jobs.sort(key=lambda j: -j[0].stat().st_size)
    src_info = {}
    for p, _ in jobs:
        s = src_info.setdefault(p.parent.name, {"files": 0, "bytes": 0, "done_files": 0, "done_bytes": 0,
                                                "tokens": 0, "docs": 0, "removed": 0})
        s["files"] += 1
        s["bytes"] += p.stat().st_size
    total_bytes = sum(s["bytes"] for s in src_info.values())
    counts_all = np.zeros(VOCAB, dtype=np.int64)
    counts_src = {n: np.zeros(VOCAB, dtype=np.int64) for n in src_info}
    status = {"start": time.time(), "jobs": len(jobs), "done": 0, "total_bytes": total_bytes, "done_bytes": 0,
              "tokens": 0, "recent": [], "finished": False}

    def write_status():
        status["sources"] = src_info
        status["top"] = _top(counts_all, 300)
        status["top_src"] = {n: _top(c, 60) for n, c in counts_src.items() if c.any()}
        status["t"] = time.time()
        _write_json(LIVE / "status.json", status)

    write_status()
    # 並列数は TOKENIZE_THREADS で決める(jobboard の --cpu と揃える)。なければ論理コアの半分
    n_thr = int(os.environ.get("TOKENIZE_THREADS") or max(1, (os.cpu_count() or 4) // 2))
    print(f"ファイル {len(jobs)} 個、{total_bytes / 1e9:.1f}GB を {n_thr} 並列でトークン化"
          f"({'語彙を読み込んだまま' if USE_FAST else 'llama-tokenize.exe を毎回起動'})", flush=True)
    status["failed"] = []
    import multiprocessing as mp
    io_lock = mp.Manager().Lock() if os.environ.get("TOKENIZE_IO_LOCK", "1") != "0" else None
    with ProcessPoolExecutor(n_thr, initializer=_init_worker, initargs=(io_lock,)) as ex:  # 判定は Python の正規表現なので、スレッドでなくプロセスで並べる
        futs = {ex.submit(_job, j): j for j in jobs}
        for fu in as_completed(futs):
            p, dst = futs[fu]
            name, size = p.parent.name, p.stat().st_size
            try:
                res = fu.result()
            except Exception as e:  # プロセスごと落ちたときなど
                res = {"error": f"{type(e).__name__}: {e}", "trace": ""}
            if isinstance(res, dict):
                status["failed"].append({"file": f"{name}/{p.name}", "error": res["error"], "t": time.time()})
                status["done"] += 1  # 残りの見込みが狂わないよう、終わった数には入れる(.bin は無いので次に動かせばやり直す)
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
            status["recent"] = ([{"file": f"{name}/{p.name}", "tokens": n, "removed": filt["removed"],
                                  "docs": filt["docs"], "t": time.time()}] + status["recent"])[:20]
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
