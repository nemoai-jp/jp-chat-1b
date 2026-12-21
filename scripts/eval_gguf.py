"""GGUF を llama.cpp で直接評価する(2026-12-12)。評価のやり方を固定して、私たちのモデルと既存の小型モデルを同じ物差しで比べる。
スマホで動かすのと同じ GGUF を、llama.rn 0.13.0 相当の llama.cpp(b13146、CPU)でそのまま採点する。

選択問題(llama-perplexity --multiple-choice。各選択肢の「1 トークンあたりの対数確率の平均」が最大のものを答えにする。
llama.cpp は「問題文 + 半角空白 + 選択肢」をつなげる。この形は変えない):
  jcqa    JCommonsenseQA 検証 1,119 問(5 択、常識)            CC BY-SA 4.0
  jmmlu   JMMLU(CC BY-SA 版)各科目 20 問まで(4 択、知識)    CC BY-SA 4.0(日本史・世界史は研究と評価のみ)
  kuci    KUCI テスト 1,000 問(4 択、出来事の続き)
  xwino   XWinograd 日本語 全問(2 択、代名詞の解決)          CC BY 4.0
  jnli    JNLI テスト 全問(3 択、含意・中立・矛盾)            CC BY-SA 4.0
  jcm     JCommonsenseMorality テスト 1,000 問(2 択、道徳)
生成(llama-server を 8351 番で一時的に立てる。貪欲、改行で止める):
  niilc   NIILC テスト 198 問(百科の質問、完全一致)          CC BY-SA 4.0
  jsquad  JSQuAD 検証 500 問(読解、文字 F1)                  CC BY-SA 4.0
  jemhop  JEMHopQA v1.1 検証 120 問(2 段の推論、完全一致)    CC BY-SA 4.0
例題(shots)は学習用から固定の乱数で選び、全モデルで同じものを使う。

  python scripts/eval_gguf.py <gguf> [...] [--suite all|mc|gen|jcqa,niilc,...] [--shots 0,3] [--limit 30] [--threads 4]
結果は data/eval/results.jsonl に追記(--limit を付けた試しは書かない)。生成の答えは data/eval/preds/ に残す。
"""
import argparse
import json
import os
import random
import re
import struct
import subprocess
import time
import unicodedata
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "data" / "eval"
BINS = {"b13146": ROOT / "tools" / "llama-b13146-cpu", "b12292": ROOT / "tools" / "llama-b12292-cpu"}
PORT = 8351
MC = ["jcqa", "jmmlu", "kuci", "xwino", "jnli", "jcm"]
GEN = ["niilc", "jsquad", "jemhop"]


def pq(*p):
    return pd.read_parquet(EVAL.joinpath(*p))


# ---------------------------------------------------------------- 選択問題のデータ: (問題文, 選択肢, 正解の番号) の並びと、例題 (問題文, 正解)

def mc_jcqa():
    d = pq("jcqa", "data", "validation-00000-of-00001.parquet")
    tr = pq("jcqa", "data", "train-00000-of-00001.parquet")
    ex = [(f"質問: {r.question}\n答え:", r[f"choice{r.label}"]) for _, r in tr.iterrows()]
    return [(f"質問: {r.question}\n答え:", [r[f"choice{i}"] for i in range(5)], int(r.label)) for _, r in d.iterrows()], ex


def mc_jmmlu():
    rows = []
    for f in sorted(f for f in (EVAL / "jmmlu_ccbysa" / "x").rglob("test/*.csv") if not f.name.startswith("._")):
        d = pd.read_csv(f, header=None, encoding="utf-8-sig").dropna()
        d = d.sample(min(20, len(d)), random_state=0)
        for r in d.itertuples(index=False):
            ans = str(r[5]).strip()
            if ans not in "ABCD" or not ans:
                continue
            rows.append((f"問題: {r[0]}\n答え:", [str(x) for x in r[1:5]], "ABCD".index(ans)))
    return rows, None  # 例題は科目ごとに違うので使わない(0-shot のみ)


def mc_kuci():
    d = pq("kuci", "data", "test-00000-of-00001.parquet").sample(1000, random_state=0)
    tr = pq("kuci", "data", "train-00000-of-00001.parquet")
    j = lambda s: s.replace(" ", "")  # noqa: E731  (形態素の区切りの空白を消す)
    ex = [(j(r.context), j(r[f"choice{r.label}"])) for _, r in tr.iterrows()]
    return [(j(r.context), [j(r[f"choice{i}"]) for i in range(4)], int(r.label)) for _, r in d.iterrows()], ex


def mc_xwino():
    rows = []
    for line in (EVAL / "xwinograd_ja" / "test" / "xwinograd-ja.json").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        a, b = r["sentence1"], r["sentence2"]
        k = 0
        while k < min(len(a), len(b)) and a[k] == b[k]:
            k += 1
        if k == 0 or k == len(a) or k == len(b):
            continue
        rows.append((a[:k], [a[k:], b[k:]], int(r["answer"]) - 1))
    return rows, None


JNLI_ANS = ["含意", "中立", "矛盾"]


def mc_jnli():
    d = pq("jnli", "data", "test-00000-of-00001.parquet")
    tr = pq("jnli", "data", "train-00000-of-00001.parquet")
    f = lambda r: f"前提: {r.premise}\n仮説: {r.hypothesis}\n関係:"  # noqa: E731
    ex = [(f(r), JNLI_ANS[r.label]) for _, r in tr.iterrows()]
    return [(f(r), JNLI_ANS, int(r.label)) for _, r in d.iterrows()], ex


JCM_ANS = ["問題ない", "間違っている"]


def mc_jcm():
    d = pq("jcm", "data", "test-00000-of-00001.parquet").sample(1000, random_state=0)
    tr = pq("jcm", "data", "train-00000-of-00001.parquet")
    f = lambda r: f"行い: {r.question}\nこの行いは道徳的に"  # noqa: E731
    ex = [(f(r), JCM_ANS[r.label]) for _, r in tr.iterrows()]
    return [(f(r), JCM_ANS, int(r.label)) for _, r in d.iterrows()], ex


def s(x: str) -> bytes:
    b = x.encode("utf-8")
    return struct.pack("<I", len(b)) + b


def build_mc(task: str, shots: int) -> Path | None:
    out = EVAL / "bin" / f"{task}_{shots}shot.bin"
    rows, ex = globals()[f"mc_{task}"]()
    if shots and ex is None:
        return None
    if out.exists():
        return out
    out.parent.mkdir(exist_ok=True)
    prefix = "".join(f"{q} {a}\n\n" for q, a in random.Random(0).sample(ex, shots)) if shots else ""
    tasks = []
    for q, ans, lab in rows:
        t = s(prefix + q) + struct.pack("<I", len(ans)) + b"".join(s(str(a)) for a in ans)
        t += struct.pack(f"<{len(ans)}i", *[int(i == lab) for i in range(len(ans))]) + struct.pack("<I", 0)
        tasks.append(t)
    pos, p = [], 4 + 4 * len(tasks)
    for t in tasks:
        pos.append(p)
        p += len(t)
    out.write_bytes(struct.pack("<I", len(tasks)) + struct.pack(f"<{len(pos)}I", *pos) + b"".join(tasks))
    return out


def run_mc(gguf: Path, task: str, shots: int, a):
    data = build_mc(task, shots)
    if data is None:
        return None, None
    n = struct.unpack("<I", data.read_bytes()[:4])[0]
    cmd = [str(BINS[a.bin] / "llama-perplexity.exe"), "-m", str(gguf), "-bf", str(data), "--multiple-choice",
           "-t", str(a.threads), "-c", "4096", "-b", "4096", "-np", "8"]
    if a.limit:
        cmd += ["--multiple-choice-tasks", str(a.limit)]
    r = subprocess.run(cmd, capture_output=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    txt = r.stdout.decode("utf-8", "replace") + r.stderr.decode("utf-8", "replace")
    m = re.search(r"Final result:\s*([\d.]+)\s*\+/-\s*([\d.]+)", txt)
    if not m:
        raise RuntimeError(f"結果が読めない: {gguf} {task}\n{txt[-1500:]}")
    return dict(score=float(m.group(1)), stderr=float(m.group(2)), n=a.limit or n, metric="acc"), None


# ---------------------------------------------------------------- 生成

def norm(x: str) -> str:
    x = unicodedata.normalize("NFKC", str(x)).strip()
    return re.sub(r"[\s、。,.!?「」『』()]", "", x)


def char_f1(pred: str, gold: str) -> float:
    p, g = list(norm(pred)), list(norm(gold))
    if not p or not g:
        return float(p == g)
    c = sum((Counter(p) & Counter(g)).values())
    if c == 0:
        return 0.0
    pr, rc = c / len(p), c / len(g)
    return 2 * pr * rc / (pr + rc)


def gen_niilc():
    d = pq("niilc", "data", "test-00000-of-00001.parquet")
    ex = pq("niilc", "data", "validation-00000-of-00001.parquet")
    f = lambda r: f"質問: {r.question}\n答え:"  # noqa: E731
    return [(f(r), list(r.answers)) for _, r in d.iterrows()], [(f(r), r.answers[0]) for _, r in ex.iterrows()], "em"


def gen_jsquad():
    d = pq("jsquad", "data", "validation-00000-of-00001.parquet").sample(500, random_state=0)
    tr = pq("jsquad", "data", "train-00000-of-00001.parquet").sample(200, random_state=0)
    f = lambda r: f"文章: {r.context.split('[SEP]')[-1].strip()}\n質問: {r.question}\n答え:"  # noqa: E731
    return ([(f(r), list(r.answers["text"])) for _, r in d.iterrows()],
            [(f(r), r.answers["text"][0]) for _, r in tr.iterrows()], "f1")


def gen_jemhop():
    d = pq("jemhopqa", "v1.1", "validation-00000-of-00001.parquet")
    tr = pq("jemhopqa", "v1.1", "train-00000-of-00001.parquet")
    f = lambda r: f"質問: {r.question}\n答え:"  # noqa: E731
    return [(f(r), [r.answer]) for _, r in d.iterrows()], [(f(r), r.answer) for _, r in tr.iterrows()], "em"


class Server:
    def __init__(self, gguf: Path, a):
        self.p = subprocess.Popen([str(BINS[a.bin] / "llama-server.exe"), "-m", str(gguf), "--port", str(PORT),
                                   "--host", "127.0.0.1", "-t", str(a.threads), "-c", "16384", "-np", "4"],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                  env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
        for _ in range(300):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)
                return
            except Exception:  # noqa: BLE001
                if self.p.poll() is not None:
                    break
                time.sleep(1)
        self.close()
        raise RuntimeError("llama-server が立たない")

    def complete(self, prompt: str) -> str:
        body = json.dumps(dict(prompt=prompt, n_predict=48, temperature=0, stop=["\n"], cache_prompt=True)).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}/completion", body, {"Content-Type": "application/json"})
        return json.loads(urllib.request.urlopen(req, timeout=600).read())["content"]

    def close(self):
        if self.p.poll() is None:
            self.p.terminate()
            self.p.wait()


def run_gen(srv: Server, task: str, shots: int, a):
    rows, ex, metric = globals()[f"gen_{task}"]()
    prefix = "".join(f"{q} {ans}\n\n" for q, ans in random.Random(0).sample(ex, shots)) if shots else ""
    rows = rows[:a.limit] if a.limit else rows
    with ThreadPoolExecutor(4) as pool:
        preds = list(pool.map(lambda r: srv.complete(prefix + r[0]), rows))
    if metric == "em":
        sc = [max(float(norm(p) == norm(g)) for g in golds) for p, (_, golds) in zip(preds, rows)]
    else:
        sc = [max(char_f1(p, g) for g in golds) for p, (_, golds) in zip(preds, rows)]
    return (dict(score=round(100 * sum(sc) / len(sc), 2), n=len(rows), metric=metric),
            [dict(q=r[0], gold=[str(x) for x in r[1]], pred=p) for r, p in zip(rows, preds)])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("gguf", nargs="+")
    p.add_argument("--suite", default="all", help="all / mc / gen / 項目名をコンマで")
    p.add_argument("--shots", default="0,3", help="例 0,3")
    p.add_argument("--limit", type=int, default=0, help="試しに各項目 N 問だけ(結果は保存しない)")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--bin", default="b13146", choices=list(BINS))
    a = p.parse_args()
    tasks = MC + GEN if a.suite == "all" else MC if a.suite == "mc" else GEN if a.suite == "gen" else a.suite.split(",")
    shots = [int(x) for x in a.shots.split(",")]
    for g in map(Path, a.gguf):
        name = g.name.removesuffix(".gguf")
        srv = Server(g, a) if any(t in GEN for t in tasks) else None
        try:
            for t in tasks:
                for k in shots:
                    t0 = time.time()
                    res, preds = run_mc(g, t, k, a) if t in MC else run_gen(srv, t, k, a)
                    if res is None:
                        continue
                    row = dict(model=name, task=t, shots=k, **res, sec=round(time.time() - t0), bin=a.bin,
                               date=time.strftime("%Y-%m-%d %H:%M"))
                    print(json.dumps(row, ensure_ascii=False), flush=True)
                    if not a.limit:
                        with open(EVAL / "results.jsonl", "a", encoding="utf-8") as f:
                            f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        if preds:
                            d = EVAL / "preds" / f"{t}_{k}shot"
                            d.mkdir(parents=True, exist_ok=True)
                            (d / f"{name}.json").write_text(json.dumps(preds, ensure_ascii=False, indent=0), encoding="utf-8")
        finally:
            if srv:
                srv.close()


if __name__ == "__main__":
    main()
