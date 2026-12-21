"""tiny の比較実験をまとめて順番に回し、最後の検証損失を表にする。

  python scripts/run_exp.py exp0          # 幅 256 / 512 × 学習率4通り(μP の確認)
  python scripts/run_exp.py exp0 --report # 表だけ出す
  python scripts/run_exp.py exp1          # ループの自己蒸留・難しいトークン(仕上げだけ)・PLE dropout

各実験は ckpt/<実験名>_<条件>/ に保存。途中で止めても、済んだ条件は飛ばし、途中の条件は続きから。
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = str(ROOT / "tools" / "venv" / "Scripts" / "python.exe")


def exp0():
    runs = {}
    for preset, extra in [("tiny", ["--batch", "8"]), ("small", ["--batch", "4", "--accum", "2"])]:
        for lr in [0.005, 0.01, 0.02, 0.04]:
            runs[f"exp0_{preset}_lr{lr}"] = ["--arch", "qwen4", "--preset", preset, "--lr", str(lr),
                                             "--adam-lr", f"{lr * 0.15:.5f}", "--tokens", "20M",
                                             "--eval-every", "100000", "--eval-batches", "8",
                                             "--save-every", "300"] + extra
    return runs


def all_sources():
    """比較実験で使うデータ。data/exp_sources.json があればその一覧に固定する
    (2ch・小説などを足したとき、途中の実験から配合が変わって比べられなくなったため。2026-12-10)"""
    names = sorted(d.name for d in (ROOT / "data" / "tokenized").iterdir() if d.is_dir() and any(d.glob("*.bin")))
    fixed = ROOT / "data" / "exp_sources.json"
    if fixed.exists():
        keep = set(json.loads(fixed.read_text(encoding="utf-8"))["sources"])
        names = [n for n in names if n in keep]
    return names


def exp1():
    """土台: Qwen4 tiny + PLE + ループ(層 2..5 を 1周/2周)。Web が約半分の配合。
    下げる区間(最後の 20%)は高品質の配合(Web を減らし、未選別の rpd-original を外す)で全条件共通"""
    srcs = all_sources()
    mix = ",".join(f"{n}:{0.07 if n == 'web' else 1}" for n in srcs)
    dmix = ",".join(f"{n}:{0.01 if n == 'web' else 1}" for n in srcs if n != "rpd-original")
    base = ["--arch", "qwen4", "--preset", "tiny", "--ple-vocab", "4099", "--loop", "2:6", "--loop-n", "1,2",
            "--tokens", "50M", "--mix", mix, "--decay-mix", dmix, "--eval-every", "100000",
            "--eval-batches", "8", "--save-every", "300",
            "--ckpt-act"]  # 14.5GB だと画面表示の分とあわせて VRAM からあふれ、10倍遅くなった
    return {
        "exp1_base": base,
        "exp1_loopkd": base + ["--loop-kd", "1.0"],
        "exp1_hard": base + ["--hard", "1:3"],
        "exp1_pledrop": base + ["--ple-drop", "0.1"],
    }


ARCH_MIN = 90  # 構造の比較: 1条件あたりの学習時間(分)。速い構造ほど多くのトークンを読む
BUDGET = ROOT / "ckpt" / "arch_budget.json"


def src_tokens(n: str) -> int:
    return sum(f.stat().st_size for f in (ROOT / "data" / "tokenized" / n).glob("*.bin")) // 4


def arch_base():
    """small(512×12)、Web が半分の配合(未選別の rpd-original は外す)。学習率は exp0 の最良(0.02)"""
    srcs = [n for n in all_sources() if n != "rpd-original"]
    other = sum(src_tokens(n) for n in srcs if n != "web")
    w = other / src_tokens("web")
    mix = ",".join(f"{n}:{w:.4f}" if n == "web" else f"{n}:1" for n in srcs)
    guard = ["--sources-file", str(ROOT / "data" / "exp_sources.json"), "--max-mem-gb", str(MAX_MEM_GB)]
    ref = b_speed()
    if ref:
        guard += ["--expect-tok-s", str(ref)]
    return ["--preset", "small", "--lr", "0.02", "--adam-lr", "0.003", "--batch", "8", "--ckpt-act",
            "--mix", mix, "--eval-every", "100000", "--eval-batches", "8", "--save-every", "500"] + guard


MAX_MEM_GB = 14.5  # これを超えると 16GB の GPU から共有メモリにあふれて極端に遅くなる


def b_speed():
    """基準(B)の速さ。点検の基準に使う"""
    bud = json.loads(BUDGET.read_text(encoding="utf-8")) if BUDGET.exists() else {}
    return bud.get("arch_B_qwen4", {}).get("tok_s")


def noise():
    """ばらつきの大きさ: B と同じ設定で乱数の種だけ変える。B との差より小さい差は引き分けとみなす"""
    bud = json.loads(BUDGET.read_text(encoding="utf-8"))
    b = arch_base() + ["--arch", "qwen4", "--tokens", str(bud["arch_B_qwen4"]["tokens"])]
    return {"arch_B_qwen4": None, "arch_B_qwen4_seed1": b + ["--seed", "1"]}


def hc():
    """ハイパーコネクションの道の数(2026-12-11)。B は 4 本、A(Qwen3.5)は HC なし(どちらも済み)。
    2 本は読み書きのデータが半分で、llama.cpp の qwen4exp でも動く(1 本は不可)"""
    b = arch_base()
    return {"arch_B_qwen4": None, "arch_A_qwen35": None, "hc_2": b + ["--arch", "qwen4", "--hc", "2"]}


def layout():
    """本家の llama.cpp(qwen4exp)のままで変えられる「GDN と全体の注意の並び」(2026-12-11、v1 の範囲)。
    B は DDDGDDDGDDDG(3:1、12 層に注意 3)。割合(注意 2 層 / 4 層)と、注意を置く深さ(浅め / 深め)を比べる。
    日本語に合わせた注意の配分(v2 の研究テーマ)のうち、v1 で試せる部分"""
    b = arch_base() + ["--arch", "qwen4"]
    return {"arch_B_qwen4": None,
            "lay_ratio5": b + ["--pattern", "DDDDDGDDDDDG"],   # 注意 2 層(5:1)
            "lay_ratio2": b + ["--pattern", "DDGDDGDDGDDG"],   # 注意 4 層(2:1)
            "lay_shallow": b + ["--pattern", "DGDDGDDGDDDD"],  # 注意 3 層を浅めに
            "lay_deep": b + ["--pattern", "DDDDDDGDDGDG"]}     # 注意 3 層を深めに(最後の層も注意)


def arch():
    """A〜D を先に回し、A〜D で一番よいものに MTP(E)、さらにループと自己蒸留(F)を足す"""
    b = arch_base()
    runs = {
        "arch_A_qwen35": b + ["--arch", "qwen35"],
        "arch_B_qwen4": b + ["--arch", "qwen4"],
        "arch_C_ple4k": b + ["--arch", "qwen4", "--ple-vocab", "4099"],
        "arch_D_ple65k": b + ["--arch", "qwen4", "--ple-vocab", "65537"],
    }
    done = {r: final_val(r) for r in runs}
    if all(done.values()):
        best = min(done, key=lambda r: done[r]["val"])
        print(f"A〜D の最良: {best}", flush=True)
        e = runs[best] + ["--mtp", "0.3"]
        runs["arch_E_mtp"] = e
        runs["arch_F_loopkd"] = e + ["--loop", "3:9", "--loop-n", "1,2", "--loop-kd", "1.0"]
    return runs


def fast():
    """速く学ぶ方法の比較: B(Qwen4)と同じトークン数で、蒸留(先生 0.5B / 1B)と低精度(FP8 / NVFP4)。
    蒸留はトークンあたりの賢さを、FP8 は同じ学び方で損失が悪くならないかを見る(速さは m1 で別に測る)"""
    bud = json.loads(BUDGET.read_text(encoding="utf-8"))
    b = arch_base() + ["--arch", "qwen4", "--tokens", str(bud["arch_B_qwen4"]["tokens"])]
    return {
        "arch_B_qwen4": None,  # 比べる相手(済み)
        # 蒸留(fast_kd05 / fast_kd1b / fast_kd05_a09)はやめた(2026-12-10)。先生を毎回動かすと
        # 4.2k tok/s(B は約 15k)で、同じ時間では 1/4 弱しか読めない。トークンあたり 3.6 倍以上
        # 良くならないと勝てないので見込みがない。fast_kd05 は 400 ステップで止めた
        "fast_fp8": b + ["--lowp", "fp8"],
        # NVFP4 は torchao の逆伝播が確率的丸め(cvt.rs)を使い、sm_120 では ptxas が通らないので外した
    }


def mix():
    """層の種類の組み合わせ(Qwen4 と LFM3 の混ぜ方)。B と同じ 90 分(トークン数はベンチの速さ × 90 分)。
    small は 12 層。C=短い畳み込み D=GDN S=窓の注意(256) G=全体の注意。B は DDDGDDDGDDDG
      L      : LFM3 そのもの(HC なし、サンドイッチ正規化)。LFM3 の比率(C 54% / S 21% / G 25%)を 12 層に
      L_hc   : L の並びに HC(Qwen4 の残差)を足す。HC の効き目を分けて見る
      M1     : 畳み込み中心に GDN を少し(C5 D2 S2 G3)
      M2     : GDN 中心に畳み込みと窓を少し(C3 D6 S1 G2)"""
    b = arch_base()
    return {
        "arch_B_qwen4": None,
        "mix_L": b + ["--arch", "qwen35", "--pattern", "CCGCSCGCSCGC", "--sandwich"],
        "mix_L_hc": b + ["--arch", "qwen4", "--pattern", "CCGCSCGCSCGC"],
        "mix_M1": b + ["--arch", "qwen4", "--pattern", "CDCGCSDCGCSG"],
        "mix_M2": b + ["--arch", "qwen4", "--pattern", "CDDGCDDSCDDG"],
    }


def moe():
    """MoE と密の比較(B と同じ 90 分)。small(d=512、12 層、密の MLP の幅 1536)。
    どれも 1 トークンが使う MLP の幅は密と同じ 1536(= 専門家の幅 × k + 共有の幅)。全体の重みは 4 倍前後
      moe_e16k2 : 16 専門家から 2 個(幅 384)+ 共有 768
      moe_e32k4 : 32 専門家から 4 個(幅 192)+ 共有 768(細かく分ける)
      moe_e16k2_ns: 共有なし、16 から 4 個(幅 384)
    推論の強さ(MoE は暗記に強く推論に弱いという報告)は、検証の損失のほかに会話・アシスタントの損失で見る"""
    # 8 行 × 1 回では GPU のメモリからあふれて(共有メモリに 2.3GB)とても遅くなったので、
    # 4 行 × 2 回ためる(1 ステップのトークン数は B と同じ)。2026-12-10
    b = arch_base() + ["--arch", "qwen4", "--batch", "4", "--accum", "2"]
    return {
        "arch_B_qwen4": None,
        "moe_e16k2":b + ["--moe", "16:2:384:768"],
        "moe_e32k4": b + ["--moe", "32:4:192:768"],
        "moe_e16k4_ns": b + ["--moe", "16:4:384:0"],
    }


def tst():
    """Token Superposition(TST)。B と同じ計算量(同じステップ数)で、袋の段階は s 倍のデータを読む"""
    bud = json.loads(BUDGET.read_text(encoding="utf-8"))
    b = arch_base() + ["--arch", "qwen4", "--tokens", str(bud["arch_B_qwen4"]["tokens"])]
    return {
        "arch_B_qwen4": None,
        "tst_s4": b + ["--tst", "4:0.3"],
        "tst_s6": b + ["--tst", "6:0.3"],
        "tst_s8_pow": b + ["--tst", "8:0.3", "--tst-pow"],
    }


def tst2():
    """TST の続き(2026-12-12)。並びは注意 2:1、計算量は lay_ratio2 と同じ(基準 3.9977)。
    袋を大きく(12・16)、袋の段階を長く(45%・60%: 読む量 4.2 倍・5.2 倍)。予算 7000 円で 500 億トークン読む計画の確かめ"""
    bud = json.loads(BUDGET.read_text(encoding="utf-8"))
    b = arch_base() + ["--arch", "qwen4", "--pattern", "DDG" * 4, "--tokens", str(bud["lay_ratio2"]["tokens"]), "--tst-pow"]
    return {"tst_r2_s8": b + ["--tst", "8:0.3"],
            "tst_r2_s12": b + ["--tst", "12:0.3"],
            "tst_r2_s16": b + ["--tst", "16:0.3"],
            "tst_r2_s8_f45": b + ["--tst", "8:0.45"],
            "tst_r2_s8_f60": b + ["--tst", "8:0.6"]}


def tst3():
    """TST を新しいデータ(2026-12-13 にトークン化し直したもの、v1 の配合)で比べ直す。
    検証データも作り直したので、前の値(lay_ratio2 の 3.9977 など)とは比べない。基準(TST なし)も流し直す。
    計算量は lay_ratio2 と同じに固定(読むトークン数で決める)ので、IME に譲って遅くなっても結果は変わらない。
    --yield-gpu 0.2: ほかの GPU の仕事がいる間は計算を 2 割に抑える"""
    bud = json.loads(BUDGET.read_text(encoding="utf-8"))
    b = arch_base()
    i = b.index("--sources-file")  # 新しいデータ(laws・wiki-full-v2)を使うので、古いデータの一覧での点検は外す
    del b[i:i + 2]
    i = b.index("--mix")
    b[i + 1] = subprocess.run([sys.executable, str(ROOT / "scripts" / "mix_arg.py")], capture_output=True,
                              text=True, encoding="utf-8", check=True).stdout.strip()
    b += ["--arch", "qwen4", "--pattern", "DDG" * 4, "--tokens", str(bud["lay_ratio2"]["tokens"]), "--yield-gpu", "0.2"]
    t = b + ["--tst-pow"]
    return {"v1d_base": b,
            "v1d_s8": t + ["--tst", "8:0.3"],
            "v1d_s12": t + ["--tst", "12:0.3"],
            "v1d_s16": t + ["--tst", "16:0.3"],
            "v1d_s8_f45": t + ["--tst", "8:0.45"],
            "v1d_s8_f60": t + ["--tst", "8:0.6"]}


def muonv():
    """Muon の改良版を、v1 に決めた形(TST 袋 8・段階 45%)で比べる。基準は済んだ v1d_s8_f45(検証 4.2681)"""
    b = tst3()["v1d_s8_f45"]
    return {"mv_plus": b + ["--muon-variant", "plus"], "mv_vs": b + ["--muon-variant", "vs"]}


OTHER_JOBS = ("forum_2ch.py", "novels23m.py", "tokenize_corpus.py")


def pause_others():
    """速さを測る間だけ、並行して動くデータ処理(とその子プロセス)を止める。測ったあとで再開する"""
    import psutil
    paused = []
    for q in psutil.process_iter(["cmdline"]):
        try:
            if any(j in " ".join(q.info["cmdline"] or []) for j in OTHER_JOBS):
                for x in [q] + q.children(recursive=True):
                    x.suspend()
                    paused.append(x)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    if paused:
        print(f"速さを測る間、データ処理 {len(paused)} プロセスを一時停止", flush=True)
    return paused


JOBBOARD = Path("C:/Users/mashi/Desktop/jobboard")


def jobboard_quiet(on: bool):
    """掲示板(jobboard)に速さの測定中だと知らせる: 自分を含む仕事を「測定」にし、--pausable の仕事を止める。
    測り終えたら元に戻す。掲示板が無くても学習は止めない"""
    try:
        import psutil
        if str(JOBBOARD) not in sys.path:
            sys.path.insert(0, str(JOBBOARD))
        import jobboard
        con = jobboard.connect()
        mine = {psutil.Process().pid} | {x.pid for x in psutil.Process().parents()}
        with jobboard.tx(con):
            for r in con.execute("SELECT * FROM jobs WHERE state='running' AND gpu IN ('excl','quiet')").fetchall():
                if r["pid"] in mine:
                    con.execute("UPDATE jobs SET gpu=? WHERE id=?", ("quiet" if on else "excl", r["id"]))
            jobboard.set_paused(con, -1, on)
        jobboard.write_board(con)
    except Exception as ex:  # noqa: BLE001
        print(f"jobboard: {ex}", flush=True)


def budget_tokens(run: str, args: list[str]) -> str:
    """同じ学習時間にそろえる: 速さを測って ARCH_MIN 分で読めるトークン数にする(一度決めたら固定)"""
    bud = json.loads(BUDGET.read_text(encoding="utf-8")) if BUDGET.exists() else {}
    if run not in bud:
        paused = pause_others()
        jobboard_quiet(True)
        try:
            r = subprocess.run([PY, str(ROOT / "scripts" / "train.py"), "--run", run, "--bench", "40"] + args,
                               env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"},
                               capture_output=True, text=True, encoding="utf-8")
        finally:
            jobboard_quiet(False)
            for q in paused:
                try:
                    q.resume()
                except Exception:
                    pass
        line = [l for l in r.stdout.splitlines() if l.startswith("BENCH ")]
        if not line:
            raise RuntimeError("速さを測れなかった: " + r.stdout[-1500:] + r.stderr[-1500:])
        b = json.loads(line[0][6:])
        ref = b_speed()
        if b["mem_gb"] > MAX_MEM_GB or (ref and b["tok_s"] < 0.25 * ref):
            # 予算に書かない(直したあとで測り直せるように)
            raise RuntimeError(f"速さ {b['tok_s']:,} トークン/秒(B は {ref:,})、メモリ {b['mem_gb']}GB。"
                               f"メモリからあふれているか、遅すぎる")
        b["tokens"] = int(b["tok_s"] * ARCH_MIN * 60)
        bud[run] = b
        BUDGET.write_text(json.dumps(bud, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"速さ {run}: {b['tok_s']:,} トークン/秒、{b['mem_gb']}GB → {b['tokens'] / 1e6:.0f}M トークン", flush=True)
    return str(bud[run]["tokens"])


def shape():
    """同じ大きさで形を変える(2026-12-12)。並びは注意 2:1。基準は layout の lay_ratio2(3.9977)。
    スマホの速さは同じ大きさならほぼ同じ(data/phone_sweep.jsonl)なので、損失だけで選ぶ。"""
    b = arch_base() + ["--arch", "qwen4"]
    def pre(name):
        i = b.index("--preset"); return b[:i + 1] + [name] + b[i + 2:]
    return {"shape_deep": pre("s_deep") + ["--pattern", "DDG" * 7],
            "shape_ffn": pre("s_ffn") + ["--pattern", "DDG" * 3]}


EXPS = {"hc": hc, "layout": layout, "shape": shape, "exp0": exp0, "exp1": exp1, "arch": arch, "fast": fast, "mix": mix, "moe": moe, "tst": tst, "tst2": tst2, "tst3": tst3, "muonv": muonv,
        "noise": noise}


def final_val(run: str):
    log = ROOT / "ckpt" / run / "log.jsonl"
    if not log.exists():
        return None
    vals = [json.loads(l) for l in log.open(encoding="utf-8") if '"val' in l]
    return vals[-1] if vals else None


def finished(run: str) -> bool:
    args = ROOT / "ckpt" / run / "args.json"
    v = final_val(run)
    return v is not None and args.exists()


ARCH_KEYS = [("val", "平均"), ("val/web", "Web"), ("val/aozora", "青空"), ("val/rpd-filtered", "会話"),
             ("val/nsfw-syosetsu", "成人小説"), ("val/wiki-pop-top", "作品知識"), ("val/asst-magpie", "アシスタント")]


def report_arch(runs):
    """ループありの条件は1周(本番で動かす形)の値を使う"""
    bud = json.loads(BUDGET.read_text(encoding="utf-8")) if BUDGET.exists() else {}
    rows = {}
    for r in runs:
        v = final_val(r) or {}
        rows[r] = {k: v.get(k + "@1", v.get(k)) for k, _ in ARCH_KEYS}
    print(f"{'条件':18s}{'トークン':>9s}" + "".join(f"{t:>8s}" for _, t in ARCH_KEYS))
    for r, v in rows.items():
        tok = f"{bud[r]['tokens'] / 1e6:.0f}M" if r in bud else "-"
        print(f"{r:18s}{tok:>9s}" + "".join(f"{v[k]:8.4f}" if v[k] is not None else f"{'-':>8s}"
                                            for k, _ in ARCH_KEYS))


def report(runs):
    if any(r.startswith(("arch_", "fast_", "mix_", "moe_", "tst_")) for r in runs):
        return report_arch(runs)
    keys = [("val", "検証(平均)"), ("val@1", "1周"), ("val@2", "2周"), ("val/web@1", "Web 1周"),
            ("val/aozora@1", "青空 1周"), ("val/rpd-filtered@1", "会話 1周")]
    rows = {r: final_val(r) for r in runs}
    keys = [(k, t) for k, t in keys if any(v and k in v for v in rows.values())]
    print(f"{'条件':24s}" + "".join(f"{t:>10s}" for _, t in keys))
    for r, v in rows.items():
        print(f"{r:24s}" + "".join(f"{v[k]:10.4f}" if v and k in v else f"{'-':>10s}" for k, _ in keys))


if __name__ == "__main__":
    name = sys.argv[1]
    runs = EXPS[name]()
    if "--report" not in sys.argv:
        while True:  # arch は A〜D が済むと E・F が増えるので、増えなくなるまで回す
            for r, args in runs.items():
                if args is None or finished(r):
                    print(f"済み: {r}", flush=True)
                    continue
                if name in ("arch", "mix", "moe", "hc", "layout", "shape"):
                    try:
                        args = args + ["--tokens", budget_tokens(r, args)]
                    except RuntimeError as e:  # 1 本がおかしくても、ほかの条件は回す
                        print(f"飛ばした {r}: {e}", flush=True)
                        continue
                print(f"== {r}", flush=True)
                rc = subprocess.run([PY, str(ROOT / "scripts" / "train.py"), "--run", r] + args,
                                    env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"},
                                    check=False).returncode
                if rc != 0:
                    print(f"失敗 {r}: 終了コード {rc}(3 は点検で止めたもの)", flush=True)
            more = EXPS[name]()
            if set(more) == set(runs):
                break
            runs = more
    report(runs)
