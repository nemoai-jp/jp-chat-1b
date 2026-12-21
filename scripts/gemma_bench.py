"""合成用 Gemma(gemma.bat と同じ設定、ポート 8360)の速度を、並列数と MTP 先読みの有無で測る。

  python scripts/gemma_bench.py

8100 には触れない。サーバーは条件ごとに起動して、測り終えたら止める。
"""
import json
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

YACHIYO_LLM = Path(r"C:\Users\mashi\Desktop\Project-Yachiyo\LLM\llama.cpp")
SERVER = YACHIYO_LLM / "llama.cpp" / "build" / "bin" / "Release" / "llama-server.exe"
MODEL = YACHIYO_LLM / "models" / "gemma4" / "gemma-4-12B-it-qat-UD-Q4_K_XL.gguf"
DRAFT = YACHIYO_LLM / "models" / "gemma4" / "MTP" / "mtp-gemma-4-12B-it-Q4_0.gguf"
PORT = 8360
CTX_PER_SLOT = 4096

PROMPTS = [
    "大学生の幼なじみ二人が、雨の日の帰り道で久しぶりに話す場面を、セリフ中心で書いてください。",
    "猫カフェで働く店員と常連客の、何気ない会話を10往復ほど書いてください。",
    "ゲーム好きの兄妹が、新作ゲームの発売日について言い合う場面を書いてください。",
    "おばあちゃんが孫に、昔の夏祭りの思い出を語る独白を書いてください。",
]


def server_args(parallel: int, mtp: bool) -> list[str]:
    a = [str(SERVER), "--model", str(MODEL)]
    if mtp:
        a += ["--model-draft", str(DRAFT), "--spec-type", "draft-mtp", "--spec-draft-n-max", "4"]
    a += ["--n-gpu-layers", "99", "--ctx-size", str(CTX_PER_SLOT * parallel), "--parallel", str(parallel),
          "--flash-attn", "on", "--cache-type-k", "q4_0", "--cache-type-v", "q4_0",
          "--temp", "1.2", "--top-p", "0.95", "--top-k", "64", "--jinja", "--reasoning-budget", "0",
          "--cache-prompt", "--fit", "off", "--threads", "12", "--threads-batch", "12",
          "--host", "127.0.0.1", "--port", str(PORT)]
    return a


def wait_health(timeout=300):
    t = time.time()
    while time.time() - t < timeout:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if json.loads(r.read()).get("status") == "ok":
                    return True
        except Exception:
            time.sleep(2)
    return False


def gen(prompt: str, n: int = 400) -> int:
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": n,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())["usage"]["completion_tokens"]


def bench(parallel: int, mtp: bool):
    log = open(Path(__file__).resolve().parent.parent / "data" / "label" / f"gemma_bench_p{parallel}_{int(mtp)}.log", "w")
    srv = subprocess.Popen(server_args(parallel, mtp), stdout=log, stderr=subprocess.STDOUT)
    try:
        if not wait_health():
            print(f"並列 {parallel:2d} MTP {mtp}: 起動しない(ログ参照)", flush=True)
            return
        gen("こんにちは", 8)  # 温める
        jobs = [PROMPTS[i % len(PROMPTS)] for i in range(parallel * 2)]
        t = time.time()
        with ThreadPoolExecutor(parallel) as ex:
            toks = sum(ex.map(gen, jobs))
        dt = time.time() - t
        print(f"並列 {parallel:2d}  MTP {'あり' if mtp else 'なし'}: {toks / dt:7.1f} トークン/秒"
              f"(1日 {toks / dt * 86400 / 1e6:5.1f}M)", flush=True)
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=30)
        except subprocess.TimeoutExpired:
            srv.kill()
        time.sleep(3)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:  # 例: 24,32,48 nomtp
        mtp = "nomtp" not in sys.argv
        for p in map(int, sys.argv[1].split(",")):
            bench(p, mtp)
    else:
        for mtp in (True, False):
            for p in (1, 4, 8, 16):
                bench(p, mtp)
