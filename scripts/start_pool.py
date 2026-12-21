"""FineWeb 選別プールを一式起動する。ダブルクリックで動く(引数はいらない)。

  1. 親(仕事の割り当て・進捗サイト、ポート 8370)
  2. Cloudflare のクイックトンネル(外の PC から接続するための URL)
  3. 配布用ワーカー C:\\Users\\mashi\\Desktop\\jp-chat-1b\\share\\pool_worker.py を、その URL で作り直す
  4. この PC のワーカー
  5. 進捗サイトをブラウザで開く

すでに動いているものは使い回す(二重に起動しない)。この窓を閉じるか Ctrl+C で、ここで起動したものを止める。
設定は下の定数で変える。
"""
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

# ---------------------------------------------------------------- 設定
SHARDS = 100         # FineWeb-2 日本語の先頭から何シャード処理するか
LOCAL_PROCS = 10     # この PC で同時に処理するシャードの数(1つにメモリ約1GB)
WORKER_NAME = "this-pc"
PORT = 8370
USE_TUNNEL = True    # 外の PC から接続できるようにするか
CLOUDFLARED = "cloudflared"  # PATH に無ければフルパスで

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
WEB = ROOT / "data" / "web"
SHARE = ROOT / "share" / "pool_worker.py"
LOCAL = f"http://127.0.0.1:{PORT}"


def status(url=LOCAL, timeout=5):
    try:
        with urllib.request.urlopen(url + "/status", timeout=timeout) as r:
            return json.loads(r.read())
    except Exception:
        return None


def share_url():
    """いまの配布用ファイルに書いてある接続先"""
    if SHARE.exists():
        m = re.search(r'^SERVER = "(.+)"$', SHARE.read_text(encoding="utf-8"), re.M)
        if m:
            return m.group(1)
    return None


def main():
    WEB.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    started = []

    # 1. 親
    if status():
        print("親: すでに動いている")
    else:
        log = open(WEB / "pool_server.log", "a", encoding="utf-8")
        started.append(subprocess.Popen([sys.executable, str(SCRIPTS / "pool_server.py"), "--shards", str(SHARDS),
                                         "--port", str(PORT)], stdout=log, stderr=subprocess.STDOUT, env=env))
        for _ in range(120):
            if status():
                break
            time.sleep(1)
        else:
            raise SystemExit("親が起動しない(C:\\Users\\mashi\\Desktop\\jp-chat-1b\\data\\web\\pool_server.log を見てください)")
        print("親: 起動した")

    # 2. トンネル
    url = None
    if USE_TUNNEL:
        old = share_url()
        if old and old.startswith("https://") and status(old, timeout=15):
            url = old
            print(f"トンネル: すでに動いている {url}")
        else:
            tlog_path = WEB / "tunnel.log"
            tlog = open(tlog_path, "w", encoding="utf-8")
            started.append(subprocess.Popen([CLOUDFLARED, "tunnel", "--url", f"http://localhost:{PORT}"],
                                            stdout=tlog, stderr=subprocess.STDOUT))
            for _ in range(60):
                m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", tlog_path.read_text(encoding="utf-8",
                                                                                            errors="ignore"))
                if m:
                    url = m.group(0)
                    break
                time.sleep(1)
            if not url:
                raise SystemExit("トンネルの URL が取れない(C:\\Users\\mashi\\Desktop\\jp-chat-1b\\data\\web\\tunnel.log)")
            for _ in range(60):  # 外から届くようになるまで少しかかる
                if status(url, timeout=10):
                    break
                time.sleep(3)
            print(f"トンネル: 起動した {url}")
        # 3. 配布用ワーカー
        subprocess.run([sys.executable, str(SCRIPTS / "pool_worker.py"), "make_share", url], env=env, check=True)

    # 4. この PC のワーカー
    s = status()
    alive = [w for w in s["workers"] if w["name"].startswith(WORKER_NAME + "#") and w["alive"]]
    if alive:
        print(f"この PC のワーカー: すでに {len(alive)} 本動いている")
    else:
        wlog = open(WEB / "pool_worker_local.log", "a", encoding="utf-8")
        started.append(subprocess.Popen([sys.executable, str(SCRIPTS / "pool_worker.py"), "--name", WORKER_NAME,
                                         "--procs", str(LOCAL_PROCS), "--no-pause"],
                                        stdout=wlog, stderr=subprocess.STDOUT, env=env))
        print(f"この PC のワーカー: {LOCAL_PROCS} 本起動した")

    # 5. 進捗サイト
    webbrowser.open(LOCAL + "/")
    print()
    print(f"進捗サイト(この PC): {LOCAL}/")
    if url:
        print(f"進捗サイト(外から):  {url}/")
        print(f"外の PC に渡すファイル: {SHARE}")
    print()
    if not started:
        input("ここで新しく起動したものはありません。Enter で閉じます")
        return
    print("この窓を閉じるか Ctrl+C で、ここで起動したものを止めます。")
    try:
        while True:
            time.sleep(60)
            s = status()
            if s:
                print(f"{time.strftime('%H:%M')}  完了 {s['done']}/{s['total']}  処理中 {s['running']}  "
                      f"候補 {s['kept']:,} 文書", flush=True)
                if s["done"] == s["total"]:
                    print("すべてのシャードが終わりました。")
                    break
    except KeyboardInterrupt:
        pass
    finally:
        for p in started:
            p.terminate()


if __name__ == "__main__":
    try:
        main()
    except SystemExit as e:
        print(e)
        input("Enter で閉じます")
