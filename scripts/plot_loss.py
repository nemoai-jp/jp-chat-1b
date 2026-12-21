"""学習ログ (ckpt/<run>/log.jsonl) から Loss・カテゴリ別 Val・勾配ノルム・速度のグラフ PNG を生成する。

使い方:
  # 今すぐ 1 回描画 -> ckpt/v1/loss.png
  tools/venv/Scripts/python.exe scripts/plot_loss.py

  # 別ランを指定
  tools/venv/Scripts/python.exe scripts/plot_loss.py --run v1 --out ckpt/v1/loss.png

  # 60 秒ごとに自動更新 (別ウィンドウで放置監視用)
  tools/venv/Scripts/python.exe scripts/plot_loss.py --watch 60
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

# Windows 日本語フォント設定 (豆腐防止)
plt.rcParams["font.sans-serif"] = ["Yu Gothic", "Meiryo", "MS Gothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def ema(xs: list[float], alpha: float = 0.08) -> np.ndarray:
    arr = np.asarray(xs, dtype=np.float64)
    if len(arr) == 0:
        return arr
    out = np.empty_like(arr)
    out[0] = arr[0]
    for i in range(1, len(arr)):
        out[i] = alpha * arr[i] + (1.0 - alpha) * out[i - 1]
    return out


def load_log(path: Path):
    train_rows, val_rows = [], []
    if not path.exists():
        return train_rows, val_rows
    with path.open(encoding="utf-8", errors="replace") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            try:
                r = json.loads(ln)
            except Exception:
                continue
            if "loss" in r:
                train_rows.append(r)
            elif "val" in r or any(k.startswith("val/") for k in r):
                val_rows.append(r)
    return train_rows, val_rows


def plot_once(run_dir: Path, out_path: Path) -> bool:
    log_path = run_dir / "log.jsonl"
    train_rows, val_rows = load_log(log_path)
    if not train_rows:
        print(f"ログが空です: {log_path}")
        return False

    args = {}
    args_p = run_dir / "args.json"
    if args_p.exists():
        try:
            args = json.loads(args_p.read_text(encoding="utf-8"))
        except Exception:
            pass

    steps = np.array([r["step"] for r in train_rows], dtype=np.int64)
    losses = [r["loss"] for r in train_rows]
    gnorms = [r.get("gnorm", np.nan) for r in train_rows]
    lrs = [r.get("lr_mult", np.nan) for r in train_rows]
    tps = [r.get("tok_s", np.nan) for r in train_rows]
    mems = [r.get("mem_gb", np.nan) for r in train_rows]

    last = train_rows[-1]
    cur_step = int(last["step"])
    cur_tok = last.get("tokens", 0)
    cur_dtok = last.get("data_tokens", cur_tok)

    # 総ステップ数とフェーズ境界を推定
    total_steps = None
    try:
        tok_str = str(args.get("tokens", ""))
        m_mul = {"K": 1e3, "M": 1e6, "B": 1e9}
        tot_tok = int(float(tok_str[:-1]) * m_mul[tok_str[-1].upper()]) if tok_str and tok_str[-1].upper() in m_mul else int(float(tok_str))
        tps_step = int(args.get("batch", 1)) * int(args.get("seq", 2048)) * int(args.get("accum", 32))
        total_steps = max(1, tot_tok // tps_step)
    except Exception:
        pass

    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5), dpi=130)
    fig.patch.set_facecolor("#0f1117")
    for ax in axes.flat:
        ax.set_facecolor("#161922")
        ax.tick_params(colors="#d0d4dc", labelsize=9)
        ax.grid(True, color="#2a2f3d", linestyle="--", linewidth=0.6, alpha=0.8)
        for sp in ax.spines.values():
            sp.set_color("#343a4a")

    # タイトル構築
    pct_s = f" ({cur_step / total_steps * 100:.2f}%)" if total_steps else ""
    recent_tps = np.nanmedian(tps[-min(30, len(tps)):])
    eta_s = ""
    if total_steps and recent_tps > 0:
        rem_tok = max(0, (total_steps - cur_step) * (cur_tok / max(1, cur_step)))
        eta_days = rem_tok / recent_tps / 86400
        eta_s = f" | 現速換算残り {eta_days:.1f}日"
    last_val_s = f" | 最新Val {val_rows[-1]['val']:.4f}" if val_rows and "val" in val_rows[-1] else ""
    fig.suptitle(
        f"jp-chat-1b ({run_dir.name})  step {cur_step:,}{pct_s}  |  計算 {cur_tok/1e6:.1f}M / 読込 {cur_dtok/1e9:.2f}B tok"
        f"  |  最新Loss {last['loss']:.4f}{last_val_s}  |  {recent_tps:,.0f} tok/s{eta_s}",
        color="#f0f4f8", fontsize=12, fontweight="bold", y=0.975,
    )

    # 1. Train Loss & Val Loss
    ax = axes[0, 0]
    ax.plot(steps, losses, color="#4ea1f3", alpha=0.28, linewidth=1.0, label="Train Loss (生)")
    ax.plot(steps, ema(losses, 0.08), color="#58b8ff", linewidth=2.0, label="Train Loss (EMA)")
    if val_rows:
        vs = [r["step"] for r in val_rows if "val" in r]
        vv = [r["val"] for r in val_rows if "val" in r]
        if vs:
            ax.plot(vs, vv, "o-", color="#ff6b6b", markersize=5.5, linewidth=1.8, label="Val Loss (平均)")
            for sx, sy in list(zip(vs, vv))[-3:]:
                ax.annotate(f"{sy:.3f}", (sx, sy), textcoords="offset points", xytext=(0, 7),
                            ha="center", color="#ff9999", fontsize=8)
    # フェーズ境界線 (表示範囲内にある場合のみ)
    if total_steps:
        xmax = max(steps[-1] * 1.05, 100)
        wu_s = int(total_steps * float(args.get("warmup", 0.02)))
        gr_s = int(total_steps * float(args.get("grow", 0.0)))
        dc_s = int(total_steps * (1.0 - float(args.get("decay", 0.2))))
        for xline, lbl, col in [(wu_s, "warmup完", "#888"), (gr_s, "TST完+G_stack", "#f5a623"), (dc_s, "decay開始", "#bd93f9")]:
            if 0 < xline <= xmax:
                ax.axvline(xline, color=col, linestyle=":", linewidth=1.3, alpha=0.85)
                ax.text(xline, ax.get_ylim()[1], f" {lbl}", color=col, fontsize=8, va="top")
    ax.set_title("Train / Val Loss", color="#e6eaf0", fontsize=11)
    ax.set_xlabel("Step", color="#b0b8c4", fontsize=9)
    ax.set_ylabel("Cross-Entropy Loss", color="#b0b8c4", fontsize=9)
    ax.legend(facecolor="#1c202c", edgecolor="#343a4a", labelcolor="#e6eaf0", fontsize=8.5)

    # 2. 主要ドメイン別 Val Loss
    ax = axes[0, 1]
    DOMAINS = [
        ("val/web-v2", "Web", "#66c2a5"),
        ("val/novels-narou", "なろう小説", "#fc8d62"),
        ("val/asst-calm3", "アシスタント", "#8da0cb"),
        ("val/rp-sfw-dsv3", "RP(SFW)", "#e78ac3"),
        ("val/rp-nsfw-dsv3", "RP(NSFW)", "#ff6b6b"),
        ("val/wiki-full-v2", "Wikipedia", "#a6d854"),
        ("val/2ch", "2ch", "#ffd92f"),
    ]
    plotted_dom = False
    if val_rows:
        for key, lbl, col in DOMAINS:
            xs = [r["step"] for r in val_rows if key in r]
            ys = [r[key] for r in val_rows if key in r]
            if xs:
                ax.plot(xs, ys, "o-", color=col, markersize=4, linewidth=1.5, label=f"{lbl} ({ys[-1]:.2f})")
                plotted_dom = True
    if not plotted_dom:
        ax.text(0.5, 0.5, "Val 記録待ち (最初の eval で表示)", ha="center", va="center",
                transform=ax.transAxes, color="#8a92a4", fontsize=10)
    else:
        ax.legend(facecolor="#1c202c", edgecolor="#343a4a", labelcolor="#e6eaf0", fontsize=8, ncol=2)
    ax.set_title("カテゴリ別 Val Loss", color="#e6eaf0", fontsize=11)
    ax.set_xlabel("Step", color="#b0b8c4", fontsize=9)
    ax.set_ylabel("Val Loss", color="#b0b8c4", fontsize=9)

    # 3. 勾配ノルム (gnorm) & 学習率倍率 (lr_mult)
    ax = axes[1, 0]
    g_arr = np.array(gnorms, dtype=np.float64)
    # step 1 の初期スパイクで潰れないよう 99% タイルで上限調整
    valid_g = g_arr[np.isfinite(g_arr)]
    ax.plot(steps, g_arr, color="#f7b955", alpha=0.35, linewidth=1.0, label="gnorm (生)")
    ax.plot(steps, ema(np.nan_to_num(g_arr, nan=0.0), 0.1), color="#ffbe55", linewidth=1.8, label="gnorm (EMA)")
    if len(valid_g) > 5:
        ymax = max(1.0, float(np.percentile(valid_g[1:], 98)) * 1.4)
        ax.set_ylim(0, ymax)
    ax.set_title("勾配ノルム (gnorm) & 学習率倍率 (lr_mult)", color="#e6eaf0", fontsize=11)
    ax.set_xlabel("Step", color="#b0b8c4", fontsize=9)
    ax.set_ylabel("gnorm", color="#ffbe55", fontsize=9)
    ax2 = ax.twinx()
    ax2.plot(steps, lrs, color="#7ee787", linewidth=1.6, linestyle="--", label="lr_mult")
    ax2.set_ylabel("lr_mult", color="#7ee787", fontsize=9)
    ax2.tick_params(axis="y", colors="#7ee787", labelsize=9)
    ax2.set_ylim(-0.05, 1.1)
    for sp in ax2.spines.values():
        sp.set_color("#343a4a")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, facecolor="#1c202c", edgecolor="#343a4a", labelcolor="#e6eaf0", fontsize=8.5)

    # 4. 速度 (tok/s) & VRAM (GB)
    ax = axes[1, 1]
    ax.plot(steps, tps, color="#56d4dd", alpha=0.45, linewidth=1.0, label="tok/s (生)")
    ax.plot(steps, ema(np.nan_to_num(tps, nan=0.0), 0.12), color="#56d4dd", linewidth=2.0, label="tok/s (EMA)")
    ax.set_title("学習速度 (tok/s) & 最大 VRAM (GB)", color="#e6eaf0", fontsize=11)
    ax.set_xlabel("Step", color="#b0b8c4", fontsize=9)
    ax.set_ylabel("tok/s", color="#56d4dd", fontsize=9)
    ax2 = ax.twinx()
    ax2.plot(steps, mems, color="#d2a8ff", linewidth=1.6, label="VRAM (GB)")
    ax2.set_ylabel("VRAM (GB)", color="#d2a8ff", fontsize=9)
    ax2.tick_params(axis="y", colors="#d2a8ff", labelsize=9)
    ax2.set_ylim(0, 16.5)
    for sp in ax2.spines.values():
        sp.set_color("#343a4a")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, facecolor="#1c202c", edgecolor="#343a4a", labelcolor="#e6eaf0", fontsize=8.5)

    plt.tight_layout(rect=(0, 0, 1, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.png")
    fig.savefig(tmp, dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)
    tmp.replace(out_path)
    print(f"保存完了: {out_path} (step {cur_step:,}, train={len(train_rows)}点, val={len(val_rows)}点)", flush=True)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="v1")
    ap.add_argument("--out", default="", help="出力 PNG パス(省略で ckpt/<run>/loss.png)")
    ap.add_argument("--watch", type=int, default=0, help="指定秒数ごとに自動再描画する(0 で 1 回のみ)")
    a = ap.parse_args()
    run_dir = ROOT / "ckpt" / a.run
    out_path = Path(a.out) if a.out else run_dir / "loss.png"
    while True:
        plot_once(run_dir, out_path)
        if a.watch <= 0:
            break
        time.sleep(a.watch)


if __name__ == "__main__":
    main()
