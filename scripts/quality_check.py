"""データの質の点検(2026-12-11)。データの種類ごとに文書を無作為に抜き出し、指標を数え、目で見るページを作る。

  python scripts/quality_check.py            # 全部
  python scripts/quality_check.py 2ch web    # 名前の一部で絞る
出力:
  data/quality/summary.json   種類ごとの指標
  data/quality/index.html     種類を選んで、無作為の見本と、引っかかった文書を読むページ

指標(文書ごと。<|...|> のタグは外して数える):
  chars     文字数
  ja        日本語の文字(ひらがな・カタカナ・漢字)の割合(空白を除く)
  hira      日本語の文字のうちひらがなの割合(自然な文章は 0.3〜0.6。低いと一覧・見出し・名詞の羅列)
  zlib      圧縮率(圧縮後 / 元)。低いほど同じ言い回しの繰り返しが多い
  dupline   同じ行が繰り返されている割合
  url       URL の数(1,000 文字あたり)
  moji      文字化けらしい文字(U+FFFD、縺・繧 などの Shift_JIS 化け)の数
引っかかり(flags): 繰り返し(zlib<0.2 か dupline>0.3)、日本語が少ない(ja<0.5、英語のデータは除く)、
  羅列(hira<0.15、200 文字以上)、URL が多い(>3/千字)、文字化け(moji>0)、短すぎ(<30 字)
同じ種類の中の完全な重複(空白を除いて同じ)の割合も出す。
"""
from __future__ import annotations

import hashlib
import html
import json
import random
import re
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEXT = ROOT / "data" / "text"
OUT = ROOT / "data" / "quality"
N_SAMPLE = 2000      # 種類ごとに数える文書の数
N_SHOW = 25          # ページに載せる無作為の見本
N_FLAG_SHOW = 15     # ページに載せる、引っかかった文書
SHOW_CHARS = 1500
ENGLISH = ("en-edu",)

TAG = re.compile(r"<\|[a-z0-9_]+\|>")
URL = re.compile(r"https?://\S+")
MOJI = re.compile(r"[\ufffd縺繧繝譁驕蜿荳]")  # 下で置き換える
# U+FFFD(壊れたバイト)と、Shift_JIS 化けに多い字の 2 連続(「縺れ合い」のような正しい 1 字は数えない)
MOJI = re.compile("�|[縺繧繝譁驕蜿荳][縺繧繝譁驕蜿荳ゅ↑縲]")
HIRA = re.compile(r"[\u3041-\u309f]")
KATA = re.compile(r"[\u30a0-\u30ff\uff66-\uff9f]")
KANJI = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")


def sample_docs(d: Path, n: int, rng: random.Random) -> list[str]:
    parts = sorted(d.glob("part-*.txt"))
    if not parts:
        return []
    pick = rng.sample(parts, min(len(parts), 6))
    docs: list[str] = []
    for p in pick:
        raw = p.read_text(encoding="utf-8", errors="replace")
        # 文書は <s> で始まる(</s> は会話の発言ごとの区切りにも使うので、区切りには使わない)
        for chunk in raw.split("<s>"):
            for doc in chunk.split("<|next_doc|>"):
                if doc.strip():
                    docs.append(doc)
    rng.shuffle(docs)
    return docs[:n]


def metrics(doc: str, english: bool) -> dict:
    t = TAG.sub("", doc).strip()
    ns = re.sub(r"\s", "", t)
    n = max(1, len(ns))
    hira, kata, kanji = len(HIRA.findall(ns)), len(KATA.findall(ns)), len(KANJI.findall(ns))
    jp = hira + kata + kanji
    b = t.encode("utf-8")
    lines = [l.strip() for l in t.splitlines() if l.strip()]
    dupl = 1 - len(set(lines)) / len(lines) if len(lines) >= 4 else 0.0
    m = dict(chars=len(t), ja=jp / n, hira=hira / max(1, jp), zlib=len(zlib.compress(b)) / max(1, len(b)),
             dupline=dupl, url=len(URL.findall(t)) * 1000 / max(1, len(t)), moji=len(MOJI.findall(t)))
    f = []
    if m["chars"] >= 200 and (m["zlib"] < 0.2 or m["dupline"] > 0.3):
        f.append("繰り返し")
    if not english and m["ja"] < 0.5 and m["chars"] >= 50:
        f.append("日本語が少ない")
    if not english and m["chars"] >= 200 and m["hira"] < 0.15:
        f.append("羅列")
    if m["url"] > 3:
        f.append("URL が多い")
    if m["moji"] > 0:
        f.append("文字化け")
    if m["chars"] < 30:
        f.append("短すぎ")
    m["flags"] = f
    m["tags"] = TAG.findall(doc)[:8]
    return m


def q(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(len(v) * p))] if v else 0


def main():
    flt = sys.argv[1:]
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    summary, pages = {}, {}
    for d in sorted(TEXT.iterdir()):
        if not d.is_dir() or (flt and not any(f in d.name for f in flt)):
            continue
        docs = sample_docs(d, N_SAMPLE, rng)
        if not docs:
            continue
        eng = d.name in ENGLISH
        ms = [metrics(x, eng) for x in docs]
        keys = [hashlib.md5(re.sub(r"\s", "", TAG.sub("", x)).encode()).hexdigest() for x in docs]
        flag_count: dict[str, int] = {}
        for m in ms:
            for f in m["flags"]:
                flag_count[f] = flag_count.get(f, 0) + 1
        s = dict(n=len(ms), dup=1 - len(set(keys)) / len(keys),
                 chars_med=q([m["chars"] for m in ms], 0.5), chars_p90=q([m["chars"] for m in ms], 0.9),
                 ja=sum(m["ja"] for m in ms) / len(ms), hira=sum(m["hira"] for m in ms) / len(ms),
                 zlib=sum(m["zlib"] for m in ms) / len(ms),
                 flagged=sum(1 for m in ms if m["flags"]) / len(ms),
                 flags={k: v / len(ms) for k, v in sorted(flag_count.items(), key=lambda kv: -kv[1])})
        summary[d.name] = s
        show = list(range(min(N_SHOW, len(docs))))
        flagged = [i for i, m in enumerate(ms) if m["flags"] and i not in show][:N_FLAG_SHOW]
        pages[d.name] = [dict(text=docs[i][:SHOW_CHARS], more=len(docs[i]) > SHOW_CHARS,
                              m={k: (round(v, 3) if isinstance(v, float) else v) for k, v in ms[i].items()},
                              kind="無作為") for i in show]
        pages[d.name] += [dict(text=docs[i][:SHOW_CHARS], more=len(docs[i]) > SHOW_CHARS,
                               m={k: (round(v, 3) if isinstance(v, float) else v) for k, v in ms[i].items()},
                               kind="引っかかり") for i in flagged]
        fl = "、".join(f"{k} {v * 100:.0f}%" for k, v in list(s["flags"].items())[:3])
        print(f"{d.name:20s} 中央 {s['chars_med']:6,d} 字  日本語 {s['ja']:.2f}  ひらがな {s['hira']:.2f}  "
              f"圧縮 {s['zlib']:.2f}  重複 {s['dup'] * 100:4.1f}%  引っかかり {s['flagged'] * 100:4.1f}%  {fl}",
              flush=True)
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    write_html(summary, pages)
    print(f"\nページ: {OUT / 'index.html'}")


def write_html(summary: dict, pages: dict):
    rows = []
    for n, s in summary.items():
        fl = "、".join(f"{k} {v * 100:.0f}%" for k, v in list(s["flags"].items())[:3])
        bad = " class=warn" if s["flagged"] > 0.2 or s["dup"] > 0.05 else ""
        rows.append(f"<tr{bad} data-n='{html.escape(n)}'><td><a href='#' onclick=\"show('{html.escape(n)}');return false\">"
                    f"{html.escape(n)}</a></td><td>{s['chars_med']:,}</td><td>{s['ja']:.2f}</td><td>{s['hira']:.2f}</td>"
                    f"<td>{s['zlib']:.2f}</td><td>{s['dup'] * 100:.1f}%</td><td>{s['flagged'] * 100:.1f}%</td>"
                    f"<td>{html.escape(fl)}</td></tr>")
    data = json.dumps(pages, ensure_ascii=False).replace("</", "<\\/")
    page = f"""<!doctype html><html lang=ja><meta charset=utf-8><title>データの質の点検</title>
<style>
body{{font-family:system-ui,'Yu Gothic UI',sans-serif;margin:0;display:flex;height:100vh;color:#222}}
#l{{width:46%;overflow:auto;border-right:1px solid #ddd;padding:12px}}#r{{flex:1;overflow:auto;padding:12px}}
table{{border-collapse:collapse;font-size:13px;width:100%}}td,th{{border-bottom:1px solid #eee;padding:4px 6px;text-align:right}}
td:first-child,td:last-child,th:first-child,th:last-child{{text-align:left}}tr.warn td{{background:#fff4e5}}
tr.sel td{{background:#e6f0ff}}.doc{{border:1px solid #ddd;border-radius:6px;margin:10px 0;padding:8px}}
.doc pre{{white-space:pre-wrap;word-break:break-all;font-family:inherit;font-size:13px;margin:6px 0 0}}
.k{{font-size:12px;color:#666}}.f{{color:#b45309;font-weight:600}}.kind{{font-size:11px;padding:1px 6px;border-radius:8px;background:#eee}}
.kind.flag{{background:#fde68a}}h2{{margin:4px 0 8px;font-size:18px}}p.note{{font-size:12px;color:#666}}
</style>
<div id=l><h2>データの質の点検</h2>
<p class=note>種類ごとに最大 {N_SAMPLE:,} 文書を無作為に抜いて数えた。日本語=日本語の文字の割合、ひらがな=日本語の文字のうちひらがなの割合(自然な文は 0.3〜0.6)、
圧縮=圧縮率(低いほど繰り返し)、重複=同じ種類の中の完全な重複。オレンジは引っかかり 20% 超か重複 5% 超。名前を押すと見本が右に出る。</p>
<table><tr><th>種類</th><th>中央の長さ</th><th>日本語</th><th>ひらがな</th><th>圧縮</th><th>重複</th><th>引っかかり</th><th>多い引っかかり</th></tr>
{''.join(rows)}</table></div><div id=r><p class=note>左の名前を押してください。</p></div>
<script>
const P={data};
function esc(s){{return s.replace(/[&<>]/g,c=>({{'&':'&amp;','<':'&lt;','>':'&gt;'}})[c])}}
function show(n){{document.querySelectorAll('tr').forEach(t=>t.classList.toggle('sel',t.dataset.n===n));
 const r=document.getElementById('r');let h='<h2>'+esc(n)+'</h2>';
 for(const d of P[n]){{const m=d.m;
  h+='<div class=doc><span class="kind'+(d.kind==='引っかかり'?' flag':'')+'">'+d.kind+'</span> '
   +'<span class=k>'+m.chars.toLocaleString()+' 字 / 日本語 '+m.ja+' / ひらがな '+m.hira+' / 圧縮 '+m.zlib+(m.tags.length?' / '+esc(m.tags.join(' ')):'')+'</span>'
   +(m.flags.length?' <span class=f>'+m.flags.join('、')+'</span>':'')
   +'<pre>'+esc(d.text)+(d.more?'\\n……(続きは省略)':'')+'</pre></div>'}}
 r.innerHTML=h;r.scrollTop=0}}
</script></html>"""
    (OUT / "index.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
