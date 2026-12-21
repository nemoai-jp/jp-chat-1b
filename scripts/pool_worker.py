"""FineWeb 選別プールのワーカー。親(pool_server.py)から仕事をもらい、
シャードをダウンロード → 点付け → 候補を抜き出して親に送る。

別の PC で使うとき: Python 3.10 以上を入れて、このファイルを実行するだけ(ダブルクリックでも可)。
  python pool_worker.py
  - 接続先と合言葉は下の SERVER / TOKEN に書いてある(配布用のファイルは make_share で作る)
  - 足りないライブラリ(pyarrow など)は最初に自動で入れる
  - 必要なコードと分類器は親から取ってくる。作業フォルダはこのファイルの隣の pool_work

オプション(省略可):
  --procs N    同時に処理するシャードの数(既定: CPU のコア数の半分。1つにメモリ約1GB、ディスク約5GB)
  --name 名前  進捗サイトに出る名前(既定: PC の名前)
  --keep-raw   ダウンロードしたシャードを消さずに残す(既定では、候補を送ったら消す)
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

# 配布用のファイルでは、ここに接続先と合言葉が入る
SERVER = ""
TOKEN = ""

NEEDED = {"pyarrow": "pyarrow", "sklearn": "scikit-learn", "huggingface_hub": "huggingface_hub", "numpy": "numpy"}


def ensure_deps():
    import importlib.util
    missing = [pkg for mod, pkg in NEEDED.items() if importlib.util.find_spec(mod) is None]
    if missing:
        print("足りないライブラリを入れます:", " ".join(missing), flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])

REPO = "HuggingFaceFW/fineweb-2"
MIN_QUALITY, MIN_STYLE, MIN_CHARS = 2.8, 2.0, 200


class Client:
    def __init__(self, server: str, token: str):
        self.server, self.token = server.rstrip("/"), token

    def post(self, path, obj, timeout=60):
        req = urllib.request.Request(self.server + path, data=json.dumps(obj).encode(),
                                     headers={"Content-Type": "application/json", "X-Token": self.token})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())

    def get_file(self, path, dst: Path):
        req = urllib.request.Request(self.server + path, headers={"X-Token": self.token})
        with urllib.request.urlopen(req, timeout=600) as r:
            tmp = dst.with_suffix(dst.suffix + ".tmp")
            tmp.write_bytes(r.read())
            tmp.replace(dst)

    def upload(self, shard, worker, path: Path, result: dict, part_size: int = 32 << 20, on_progress=None):
        """32MB ずつ送る(Cloudflare のトンネル経由は1リクエスト100MBまで)。失敗した分割は5回まで送り直す"""
        size = path.stat().st_size
        parts = 0
        sent = 0
        with path.open("rb") as f:
            while True:
                chunk = f.read(part_size)
                if not chunk:
                    break
                for attempt in range(5):
                    try:
                        req = urllib.request.Request(
                            f"{self.server}/upload_part?shard={shard}&part={parts}", data=chunk,
                            headers={"X-Token": self.token, "Content-Type": "application/octet-stream"})
                        with urllib.request.urlopen(req, timeout=600) as r:
                            r.read()
                        break
                    except Exception:
                        if attempt == 4:
                            raise
                        time.sleep(5 * (attempt + 1))
                parts += 1
                sent += len(chunk)
                if on_progress:
                    on_progress(sent / size)
        return self.post("/upload_done", {"shard": shard, "worker": worker, "parts": parts, "size": size,
                                          "result": result}, timeout=600)


def bootstrap(c: Client, work: Path):
    """親からコードと分類器を取ってくる"""
    code = work / "code"
    code.mkdir(parents=True, exist_ok=True)
    for name in ("web_select.py", "tokenizer_jpchat.py"):
        c.get_file(f"/code?name={name}", code / name)
    c.get_file("/clf", work / "clf.npz")


def process_shard(path: Path, out: Path, models, beat):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from web_select import GENRE_JA, MAX_CHARS, NUM, author_key, emoji_bin, lines_bin, vectorizer
    try:  # numba 版(scikit-learn と同じ行列で約 7 倍速い。scripts/fast_hashvec.py)。配布先には無いので元に戻る
        from fast_hashvec import FastVectorizer
        vec = FastVectorizer()
    except ImportError:
        vec = vectorizer()
    bad ={GENRE_JA.index("広告・商品"), GENRE_JA.index("一覧・定型")}
    keys = ["id", "url", "author", "text", "chars", "lines", "emoji", "genre", *NUM]
    cols = {k: [] for k in keys}
    pf = pq.ParquetFile(path)
    n_all = kept = chars = 0
    last = 0.0
    tmp = out.with_suffix(".tmp")
    writer = None

    def flush():  # メモリに溜めずに少しずつ書く
        nonlocal writer, cols
        if not cols["id"]:
            return
        t = pa.table(cols)
        if writer is None:
            writer = pq.ParquetWriter(tmp, t.schema, compression="zstd")
        writer.write_table(t)
        cols = {k: [] for k in keys}

    for rg in range(pf.num_row_groups):
        rows = pf.read_row_group(rg, columns=["id", "url", "text"]).to_pylist()
        n_all += len(rows)
        X = vec.transform([r["text"][:MAX_CHARS] for r in rows])
        pred, g = models.predict(X)  # 係数だけの線形モデル(scikit-learn のバージョンに依存しない)
        for i, r in enumerate(rows):
            style = (pred["dialog"][i] + pred["narrative"][i] + pred["expressive"][i]) / 3
            if (pred["quality"][i] < MIN_QUALITY or style < MIN_STYLE or int(g[i]) in bad
                    or len(r["text"]) < MIN_CHARS):
                continue
            cols["id"].append(r["id"])
            cols["url"].append(r["url"])
            cols["author"].append(author_key(r["url"]))
            cols["text"].append(r["text"])
            cols["chars"].append(len(r["text"]))
            cols["lines"].append(lines_bin(r["text"]))
            cols["emoji"].append(emoji_bin(r["text"]))
            cols["genre"].append(int(g[i]))
            for k in NUM:
                cols[k].append(float(pred[k][i]))
            kept += 1
            chars += len(r["text"])
        if len(cols["id"]) >= 20000:
            flush()
        if time.time() - last > 30:
            beat((rg + 1) / pf.num_row_groups, "点付け")
            last = time.time()
    flush()
    if writer is not None:
        writer.close()
    else:  # 候補が1件もないシャード
        pq.write_table(pa.table({k: [] for k in keys}), tmp)
    tmp.replace(out)
    return {"docs": n_all, "kept": kept, "chars": chars}


def loop(server, token, wname, work: Path, delete_raw: bool):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    sys.path.insert(0, str(work / "code"))
    from huggingface_hub import hf_hub_download
    from web_select import LinearClf
    c = Client(server, token)
    models = LinearClf(work / "clf.npz")
    while True:
        try:
            job = c.post("/acquire", {"worker": wname})
        except Exception as e:
            print(f"[{wname}] 親に接続できない: {e}。30秒後に再試行", flush=True)
            time.sleep(30)
            continue
        shard = job.get("shard")
        if not shard:
            print(f"[{wname}] 仕事がもうない。終了", flush=True)
            return

        hb = Heartbeat(c, wname, shard)
        hb.start()

        def beat(progress, stage):
            hb.stage, hb.progress, hb.fn = stage, progress, None

        try:
            t0 = time.time()
            raw_dir = work / "raw" / wname.replace("#", "_")  # ワーカーごとに分ける(途中のファイルの大きさを測るため)
            total = file_size(job["file"])
            hb.stage, hb.fn = "ダウンロード", lambda: downloaded_bytes(raw_dir) / total if total else 0.0
            path = Path(hf_hub_download(REPO, job["file"], repo_type="dataset", local_dir=raw_dir))
            t1 = time.time()
            out = work / "out" / f"{shard}.parquet"
            out.parent.mkdir(parents=True, exist_ok=True)
            res = process_shard(path, out, models, beat)
            res.update(download_s=round(t1 - t0), score_s=round(time.time() - t1))
            hb.stage, hb.fn = "送信", None
            c.upload(shard, wname, out, res, on_progress=lambda x: setattr(hb, "progress", x))
            out.unlink()  # 送ったので作業フォルダの候補は不要
            if delete_raw:
                path.unlink()
            print(f"[{wname}] {shard}: 候補 {res['kept']:,} / {res['docs']:,}", flush=True)
        except Exception as e:
            print(f"[{wname}] {shard}: 失敗 {type(e).__name__} {e}", flush=True)
            try:
                c.post("/fail", {"worker": wname, "shard": shard, "error": f"{type(e).__name__}: {e}"})
            except Exception:
                pass
            time.sleep(10)
        finally:
            hb.stop.set()


class Heartbeat(threading.Thread):
    """ダウンロード・点付け・送信のどの段階でも、30秒ごとに親へ進み具合を送る"""

    def __init__(self, c, wname, shard):
        super().__init__(daemon=True)
        self.c, self.wname, self.shard = c, wname, shard
        self.stage, self.progress, self.fn = "ダウンロード", 0.0, None
        self.stop = threading.Event()

    def run(self):
        while not self.stop.is_set():
            try:
                p = self.fn() if self.fn else self.progress
                self.c.post("/heartbeat", {"worker": self.wname, "shard": self.shard,
                                           "progress": max(0.0, min(1.0, p)), "stage": self.stage}, timeout=30)
            except Exception:
                pass
            self.stop.wait(30)


def file_size(fname: str) -> int:
    try:
        from huggingface_hub import HfApi
        info = HfApi().get_paths_info(REPO, [fname], repo_type="dataset")
        return int(info[0].size or 0)
    except Exception:
        return 0


def downloaded_bytes(raw_dir: Path) -> int:
    """hf_hub_download が書いている途中のファイル(.incomplete、名前はハッシュ)の大きさの合計"""
    n = 0
    for f in (raw_dir / ".cache").rglob("*.incomplete"):
        try:
            n += f.stat().st_size
        except OSError:
            pass
    return n


def make_share(url: str):
    """接続先と合言葉を書き込んだ配布用のファイルを、プロジェクト直下の share/ に作る(親の PC で実行)"""
    here = Path(__file__).resolve()
    token = (here.parent.parent / "data" / "web" / "pool_token.txt").read_text(encoding="utf-8").strip()
    src = here.read_text(encoding="utf-8")
    src = src.replace('SERVER = ""\n', f'SERVER = "{url.rstrip("/")}"\n', 1)
    src = src.replace('TOKEN = ""\n', f'TOKEN = "{token}"\n', 1)
    out = here.parent.parent / "share" / "pool_worker.py"
    out.parent.mkdir(exist_ok=True)
    out.write_text(src, encoding="utf-8")
    print(f"作成: {out}(接続先 {url})")


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "make_share":
        make_share(sys.argv[2])
        return
    # Jupyter などに貼り付けて動かすときは __file__ が無いので、いまのフォルダを基準にする
    here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
    local_root = here.parent / "data" / "web"  # 親と同じ PC(リポジトリの中)で動かすとき
    p = argparse.ArgumentParser()
    p.add_argument("--server", default=SERVER or "http://127.0.0.1:8370")
    p.add_argument("--token", default=TOKEN, help="省略時は data/web/pool_token.txt(親と同じ PC のとき)")
    p.add_argument("--name", default=socket.gethostname())
    p.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    p.add_argument("--work", default="", help="作業フォルダ(省略時はこのファイルの隣の pool_work)")
    p.add_argument("--keep-raw", action="store_true", help="ダウンロードしたシャードを消さない")
    p.add_argument("--no-pause", action="store_true", help="終わっても窓を閉じるまで待たない")
    a, _ = p.parse_known_args()  # Jupyter が付ける -f …json などは無視する
    try:
        ensure_deps()
        token = a.token or (local_root / "pool_token.txt").read_text(encoding="utf-8").strip()
        if a.work:
            work = Path(a.work)
        elif (local_root / "pool_token.txt").exists() and not TOKEN:
            work = local_root / "pool_work"
        else:
            work = here / "pool_work"
        work.mkdir(parents=True, exist_ok=True)
        bootstrap(Client(a.server, token), work)
        delete_raw = not a.keep_raw
        print(f"ワーカー {a.name}: {a.procs} 並列、接続先 {a.server}、作業フォルダ {work}、"
              f"処理後にシャードを消す: {delete_raw}", flush=True)
        # Linux(Colab・Kaggle・Jupyter など)は fork で起動する。ノートブックに貼った関数もそのまま子に渡る
        ctx = mp.get_context("fork") if hasattr(os, "fork") else mp.get_context()
        procs = [ctx.Process(target=loop, args=(a.server, token, f"{a.name}#{i}", work, delete_raw))
                 for i in range(a.procs)]
        for pr in procs:
            pr.start()
            time.sleep(5)  # ダウンロードの開始を少しずらす
        for pr in procs:
            pr.join()
        print("すべて終わりました。", flush=True)
    except Exception as e:
        print(f"エラー: {type(e).__name__}: {e}", flush=True)
    finally:
        if os.name == "nt" and not a.no_pause and sys.stdin and sys.stdin.isatty():
            input("Enter で閉じます")


if __name__ == "__main__":
    main()
