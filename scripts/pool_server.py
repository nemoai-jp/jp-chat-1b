"""FineWeb 選別プールの親。仕事(シャード)を配り、候補を受け取り、進捗サイトを出す。

  python scripts/pool_server.py --shards 40                 # この PC だけ(127.0.0.1)
  python scripts/pool_server.py --shards 40 --host 0.0.0.0  # LAN の別の PC からも接続できる

進捗サイト: http://<この PC>:8370/
ワーカーの接続: scripts/pool_worker.py(合言葉は data/web/pool_token.txt)
状態は data/web/pool_state.json に保存。再起動しても続きから。候補は data/web/cand/ に置く。
"""
from __future__ import annotations

import argparse
import json
import secrets
import shutil
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "data" / "web"
CAND = Path(r"E:\jp-chat-1b-web\cand")  # 候補は量が多いので E: に置く(2026-12-09 ユーザーの指示)
STATE = WEB / "pool_state.json"
TOKEN_FILE = WEB / "pool_token.txt"
CLF = ROOT / "data" / "label" / "clf.npz"  # 係数だけの版(ワーカーの scikit-learn のバージョンに依存しない)
CODE = [Path(__file__).parent / n for n in ("web_select.py", "tokenizer_jpchat.py", "pool_worker.py")]
LEASE = 20 * 60         # この時間、進捗の連絡がなければ別のワーカーに回す(ワーカーは30秒ごとに連絡する)
HEARTBEAT_STALE = 600   # 進捗の連絡が途切れたとみなす秒数
REPO = "HuggingFaceFW/fineweb-2"
PREFIX = "data/jpn_Jpan/train/"


class Pool:
    def __init__(self, n_shards: int):
        self.lock = threading.Lock()
        if STATE.exists():
            self.s = json.loads(STATE.read_text(encoding="utf-8"))
        else:
            self.s = {"jobs": {}, "workers": {}, "started": time.time()}
        from huggingface_hub import HfApi
        files = sorted(x.rfilename for x in HfApi().dataset_info(REPO).siblings
                       if x.rfilename.startswith(PREFIX) and x.rfilename.endswith(".parquet"))[:n_shards]
        for f in files:
            name = Path(f).stem
            j = self.s["jobs"].setdefault(name, {"file": f, "status": "pending", "attempts": 0})
            cand = CAND / f"{name}.parquet"
            if cand.exists() and (j["status"] != "done" or not j.get("result")):
                import pyarrow.parquet as pq
                chars = pq.read_table(cand, columns=["chars"]).column(0).to_pylist()
                j.update(status="done", worker=j.get("worker") or "(以前の実行)",
                         result={"docs": 0, "kept": len(chars), "chars": sum(chars)})
        self.save()

    def save(self):
        tmp = STATE.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.s, ensure_ascii=False), encoding="utf-8")
        tmp.replace(STATE)

    def _expire(self):
        now = time.time()
        for j in self.s["jobs"].values():
            if j["status"] == "running" and now - j.get("updated", 0) > LEASE:
                j["status"] = "pending"

    def acquire(self, worker: str):
        with self.lock:
            self._expire()
            self.s["workers"].setdefault(worker, {"done": 0, "first_seen": time.time()})["last_seen"] = time.time()
            for name, j in sorted(self.s["jobs"].items()):  # 同じ名前のワーカーが戻ってきたら、やりかけを渡し直す
                if j["status"] == "running" and j.get("worker") == worker:
                    j.update(started=time.time(), updated=time.time(), progress=0.0, stage="ダウンロード")
                    self.save()
                    return {"shard": name, "file": j["file"]}
            for name, j in sorted(self.s["jobs"].items()):
                if j["status"] == "pending" or (j["status"] == "failed" and j["attempts"] < 3):
                    j.update(status="running", worker=worker, started=time.time(), updated=time.time(),
                             progress=0.0, stage="ダウンロード", attempts=j["attempts"] + 1)
                    self.save()
                    return {"shard": name, "file": j["file"]}
            return {"shard": None}

    def heartbeat(self, worker, shard, progress, stage):
        with self.lock:
            self.s["workers"].setdefault(worker, {"done": 0, "first_seen": time.time()})["last_seen"] = time.time()
            j = self.s["jobs"].get(shard)
            if j and j["status"] == "running" and j.get("worker") == worker:
                j.update(progress=progress, stage=stage, updated=time.time())

    def complete(self, worker, shard, result):
        with self.lock:
            j = self.s["jobs"][shard]
            j.update(status="done", worker=worker, finished=time.time(), result=result, progress=1.0, stage="完了")
            w = self.s["workers"].setdefault(worker, {"done": 0, "first_seen": time.time()})
            w["done"] += 1
            w["last_seen"] = time.time()
            self.save()

    def fail(self, worker, shard, err):
        with self.lock:
            j = self.s["jobs"].get(shard)
            if j:
                j.update(status="failed", error=err[:300], updated=time.time(), worker=worker)
                self.save()

    def status(self):
        with self.lock:
            self._expire()
            now = time.time()
            jobs = self.s["jobs"]
            done = [j for j in jobs.values() if j["status"] == "done"]
            res = [j["result"] for j in done if j.get("result")]
            recent = [j for j in done if j.get("finished") and now - j["finished"] < 3600]
            per_hour = len(recent)
            remaining = sum(1 for j in jobs.values() if j["status"] != "done")
            workers = []
            for name, w in self.s["workers"].items():
                cur = [{"shard": k, "progress": j.get("progress", 0), "stage": j.get("stage", "")}
                       for k, j in jobs.items() if j["status"] == "running" and j.get("worker") == name]
                workers.append({"name": name, "done": w["done"], "running": cur,
                                "alive": now - w.get("last_seen", 0) < HEARTBEAT_STALE,
                                "last_seen_s": int(now - w.get("last_seen", 0))})
            return {
                "now": now, "started": self.s["started"],
                "total": len(jobs), "done": len(done), "remaining": remaining,
                "running": sum(1 for j in jobs.values() if j["status"] == "running"),
                "failed": sum(1 for j in jobs.values() if j["status"] == "failed"),
                "docs": sum(r["docs"] for r in res), "kept": sum(r["kept"] for r in res),
                "chars": sum(r["chars"] for r in res),
                "per_hour": per_hour,
                "eta_h": (remaining / per_hour) if per_hour else None,
                "workers": sorted(workers, key=lambda w: w["name"]),
                "jobs": [{"shard": k, "status": j["status"], "worker": j.get("worker"),
                          "progress": j.get("progress", 0), "stage": j.get("stage", ""),
                          "kept": (j.get("result") or {}).get("kept"), "error": j.get("error")}
                         for k, j in sorted(jobs.items())],
            }


TEXT = ROOT / "data" / "text"
TOK = ROOT / "data" / "tokenized"


def tok_status():
    """トークン化の進み具合(data/text/<名前>/part-*.txt と data/tokenized/<名前>/part-*.bin を比べる)"""
    now = time.time()
    out = []
    for d in sorted(TEXT.iterdir()):
        if not d.is_dir():
            continue
        parts = sorted(d.glob("part-*.txt"))
        done, tokens, recent, first = 0, 0, 0, None
        for t in parts:
            b = TOK / d.name / (t.stem + ".bin")
            if b.exists() and b.stat().st_mtime >= t.stat().st_mtime:
                st = b.stat()
                done += 1
                tokens += st.st_size // 4
                recent += now - st.st_mtime < 600
                first = st.st_mtime if first is None else min(first, st.st_mtime)
        per_min = recent / 10
        left = len(parts) - done
        out.append({"name": d.name, "parts": len(parts), "done": done, "tokens": tokens,
                    "est_tokens": int(tokens / done * len(parts)) if done else None,
                    "per_min": per_min, "eta_min": (left / per_min) if per_min and left else (0 if not left else None)})
    return {"now": now, "dirs": out}


CKPT = ROOT / "ckpt"
SYNTH = ROOT / "data" / "synth"
TASKS = ROOT / "data" / "tasks.json"  # 作業の一覧(Claude が更新する)


def _parse_tokens(x: str) -> int:
    m = {"K": 1e3, "M": 1e6, "B": 1e9}
    return int(float(x[:-1]) * m[x[-1].upper()]) if x[-1].upper() in m else int(float(x))


def exp_status():
    """ckpt/<実験>/ の args.json と log.jsonl から、学習の進み具合を出す"""
    now = time.time()
    runs = []
    for d in sorted(CKPT.iterdir()) if CKPT.exists() else []:
        args, log = d / "args.json", d / "log.jsonl"
        if not args.exists():
            continue
        a = json.loads(args.read_text(encoding="utf-8"))
        total = max(1, _parse_tokens(a["tokens"]) // (a["batch"] * a["seq"] * a.get("accum", 1)))
        last, val = None, None
        if log.exists():
            for line in log.open(encoding="utf-8"):
                r = json.loads(line)
                if "loss" in r:
                    last = r
                elif any(k.startswith("val") for k in r):
                    val = r
        step = (last or {}).get("step", 0)
        tps = (last or {}).get("tok_s")
        tok_per_step = a["batch"] * a["seq"] * a.get("accum", 1)
        running = log.exists() and now - log.stat().st_mtime < 300 and step < total
        done = bool(val and val.get("step") == total)
        runs.append({
            "name": d.name, "step": step, "total": total, "running": running, "done": done,
            "loss": (last or {}).get("loss"), "tok_s": tps,
            "eta_min": ((total - step) * tok_per_step / tps / 60) if running and tps else None,
            "val": {k: v for k, v in (val or {}).items() if k in ("val", "val@1", "val@2", "val/web@1",
                                                                   "val/aozora@1", "val/rpd-filtered@1")},
            "updated": log.stat().st_mtime if log.exists() else None,
            "extra": {k: a[k] for k in ("loop_kd", "hard", "ple_drop", "mtp", "lr") if a.get(k)},
        })
    return {"now": now, "runs": runs}


def synth_status():
    out = []
    if SYNTH.exists():
        for d in sorted(SYNTH.iterdir()):
            if d.is_dir():
                files = list(d.glob("*.jsonl"))
                n = chars = 0
                for f in files:
                    for line in f.open(encoding="utf-8"):
                        n += 1
                        chars += len(line)
                latest = max((f.stat().st_mtime for f in files), default=None)
                out.append({"task": d.name, "rows": n, "chars": chars, "updated": latest})
    return {"now": time.time(), "tasks": out}


def tasks_status():
    if TASKS.exists():
        return json.loads(TASKS.read_text(encoding="utf-8"))
    return {"updated": None, "tasks": []}


def make_handler(pool: Pool, token: str):
    page_path = Path(__file__).parent / "pool_dashboard.html"

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            b = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def _authed(self):
            if self.headers.get("X-Token") != token:
                self._json({"error": "合言葉が違う"}, 403)
                return False
            return True

        def _file(self, path: Path, ctype="application/octet-stream"):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(path.stat().st_size))
            self.end_headers()
            with path.open("rb") as f:
                shutil.copyfileobj(f, self.wfile)

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == "/":
                page = page_path.read_bytes()  # 毎回読む(サーバーを止めずにページを直せる)
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page)))
                self.end_headers()
                self.wfile.write(page)
            elif u.path == "/status":
                self._json(pool.status())
            elif u.path == "/tok":
                self._json(tok_status())
            elif u.path == "/exp":
                self._json(exp_status())
            elif u.path == "/synth":
                self._json(synth_status())
            elif u.path == "/tasks":
                self._json(tasks_status())
            elif u.path == "/clf":
                if self._authed():
                    self._file(CLF)
            elif u.path == "/code":
                if self._authed():
                    name = parse_qs(u.query).get("name", [""])[0]
                    match = [p for p in CODE if p.name == name]
                    if match:
                        self._file(match[0], "text/plain; charset=utf-8")
                    else:
                        self._json({"error": "ない"}, 404)
            else:
                self._json({"error": "ない"}, 404)

        def do_POST(self):
            if not self._authed():
                return
            u = urlparse(self.path)
            n = int(self.headers.get("Content-Length", "0"))
            if u.path == "/upload":
                q = parse_qs(u.query)
                shard, worker = q["shard"][0], q["worker"][0]
                result = json.loads(self.headers.get("X-Result", "{}"))
                CAND.mkdir(parents=True, exist_ok=True)
                tmp = CAND / f"{shard}.upload"
                with tmp.open("wb") as f:
                    left = n
                    while left > 0:
                        chunk = self.rfile.read(min(left, 1 << 20))
                        if not chunk:
                            break
                        f.write(chunk)
                        left -= len(chunk)
                if left:
                    tmp.unlink(missing_ok=True)
                    self._json({"error": "途中で切れた"}, 400)
                    return
                tmp.replace(CAND / f"{shard}.parquet")
                pool.complete(worker, shard, result)
                self._json({"ok": True})
                return
            if u.path == "/upload_part":  # Cloudflare 経由は1リクエスト100MBまでなので分けて受け取る
                q = parse_qs(u.query)
                shard, part = q["shard"][0], int(q["part"][0])
                if not shard.replace("_", "").isalnum():
                    self._json({"error": "名前が変"}, 400)
                    return
                CAND.mkdir(parents=True, exist_ok=True)
                data = self.rfile.read(n)
                if len(data) != n:
                    self._json({"error": "途中で切れた"}, 400)
                    return
                (CAND / f"{shard}.part{part:04d}").write_bytes(data)
                self._json({"ok": True})
                return
            body = json.loads(self.rfile.read(n) or b"{}")
            if u.path == "/upload_done":
                shard, worker, parts = body["shard"], body["worker"], int(body["parts"])
                files = [CAND / f"{shard}.part{i:04d}" for i in range(parts)]
                if not all(f.exists() for f in files) or sum(f.stat().st_size for f in files) != body["size"]:
                    self._json({"error": "分割の一部が足りない"}, 400)
                    return
                tmp = CAND / f"{shard}.upload"
                with tmp.open("wb") as out:
                    for f in files:
                        out.write(f.read_bytes())
                tmp.replace(CAND / f"{shard}.parquet")
                for f in files:
                    f.unlink()
                pool.complete(worker, shard, body["result"])
                self._json({"ok": True})
            elif u.path == "/acquire":
                self._json(pool.acquire(body["worker"]))
            elif u.path == "/heartbeat":
                pool.heartbeat(body["worker"], body["shard"], body.get("progress", 0), body.get("stage", ""))
                self._json({"ok": True})
            elif u.path == "/fail":
                pool.fail(body["worker"], body["shard"], body.get("error", ""))
                self._json({"ok": True})
            else:
                self._json({"error": "ない"}, 404)

    return H


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shards", type=int, default=40)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8370)
    a = p.parse_args()
    WEB.mkdir(parents=True, exist_ok=True)
    if not TOKEN_FILE.exists():
        TOKEN_FILE.write_text(secrets.token_urlsafe(16), encoding="utf-8")
    token = TOKEN_FILE.read_text(encoding="utf-8").strip()
    pool = Pool(a.shards)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(pool, token))
    print(f"プールの親: http://{a.host}:{a.port}/  シャード {len(pool.s['jobs'])}  合言葉は {TOKEN_FILE}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
