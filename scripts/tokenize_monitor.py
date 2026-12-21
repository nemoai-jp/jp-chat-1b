"""トークン化の進み具合を見る画面(http://127.0.0.1:8352/)。tokenize_corpus.py が data/tokenize_live/ に書くものを読んで出す。
  python scripts/tokenize_monitor.py
画面: 全体の進み・残り時間、各プロセスが今何をしているか、データごとの進みと外した文書の数、よく出るトークン(全体・データ別)
"""
import json
import re
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LIVE = ROOT / "data" / "tokenize_live"
GGUF = ROOT / "data" / "tokenizers" / "jpchat_v3_gguf_plamo2" / "m.gguf"
PORT = 8352
sys.path.insert(0, str(ROOT / "tools" / "llama.cpp-src" / "gguf-py"))
import gguf  # noqa: E402

BYTE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")


def load_vocab():
    rd = gguf.GGUFReader(str(GGUF))
    f = rd.fields["tokenizer.ggml.tokens"]
    out = []
    for i in f.data:
        t = bytes(f.parts[i]).decode("utf-8", "replace")
        m = BYTE.match(t)
        if m:
            b = int(m.group(1), 16)
            t = {10: "\n", 9: "\t", 13: "␍", 32: " "}.get(b) or (chr(b) if 32 < b < 127 else f"<0x{b:02X}>")
        out.append(t.replace("\n", "⏎").replace(" ", "␣").replace("　", "□").replace("\t", "⇥"))
    return out


VOC = load_vocab()


def state():
    st = {}
    p = LIVE / "status.json"
    if p.exists():
        try:
            st = json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            st = {}
    workers = []
    for f in sorted(LIVE.glob("worker-*.json")):
        try:
            w = json.loads(f.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        w["age"] = time.time() - w.get("t", 0)
        workers.append(w)
    st["workers"] = workers
    dec = lambda lst: [[i, VOC[i] if i < len(VOC) else f"#{i}", c] for i, c in lst]  # noqa: E731
    if "top" in st:
        st["top"] = dec(st["top"])
    if "top_src" in st:
        st["top_src"] = {k: dec(v) for k, v in st["top_src"].items()}
    st["now"] = time.time()
    return st


PAGE = """<!doctype html><html lang="ja"><meta charset="utf-8"><title>トークン化の進み具合</title>
<style>
body{font-family:'Yu Gothic UI','Meiryo',sans-serif;margin:16px;background:#fafafa;color:#222}
h1{font-size:20px;margin:0 0 8px} h2{font-size:15px;margin:18px 0 6px;border-bottom:1px solid #ccc}
.bar{height:22px;background:#e3e3e3;border-radius:4px;overflow:hidden;width:100%;max-width:900px}
.bar>div{height:100%;background:#3b82f6}
.small{height:8px;max-width:160px;display:inline-block;vertical-align:middle}
.kpi{display:flex;gap:24px;flex-wrap:wrap;margin:8px 0}.kpi div{background:#fff;border:1px solid #ddd;border-radius:6px;padding:6px 12px}
.kpi b{display:block;font-size:18px}
table{border-collapse:collapse;font-size:13px;background:#fff}td,th{border:1px solid #ddd;padding:3px 8px;text-align:right}
td.l,th.l{text-align:left} .tok{font-family:Consolas,'MS Gothic',monospace;background:#f1f5f9;padding:0 4px;border-radius:3px}
.cols{display:flex;gap:24px;flex-wrap:wrap;align-items:flex-start}
.muted{color:#888}.done{color:#16a34a}
</style>
<h1>トークン化の進み具合</h1><div id="msg" class="muted">読み込み中…</div>
<div class="bar"><div id="pb" style="width:0"></div></div>
<div class="kpi" id="kpi"></div>
<h2>今やっていること(プロセスごと)</h2><table id="wk"></table>
<div class="cols">
 <div><h2>データごと</h2><table id="src"></table></div>
 <div><h2>よく出るトークン <select id="sel"></select></h2><table id="top"></table></div>
</div>
<h2>最近終わったファイル</h2><table id="rec"></table>
<script>
const f=n=>n.toLocaleString('ja-JP'); const M=n=>(n/1e6).toFixed(1)+'M'; const G=n=>(n/1e9).toFixed(2)+'GB';
const hm=s=>{if(!isFinite(s)||s<0)return '-';s=Math.round(s);const h=Math.floor(s/3600),m=Math.floor(s%3600/60);return h?`${h}時間${m}分`:`${m}分${s%60}秒`};
const esc=s=>String(s).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
let sel='全体';
document.getElementById('sel').onchange=e=>{sel=e.target.value;tick()};
async function tick(){
 let s; try{s=await (await fetch('/status')).json()}catch(e){document.getElementById('msg').textContent='画面のサーバーにつながらない';return}
 if(!s.jobs){document.getElementById('msg').textContent='まだ始まっていない(tokenize_all.bat を実行すると始まる)';return}
 const el=s.now-s.start, fr=s.done_bytes/Math.max(1,s.total_bytes), eta=fr>0?el*(1-fr)/fr:NaN;
 document.getElementById('msg').innerHTML=s.finished?'<span class="done">完了</span>':`進行中(最終更新 ${hm(s.now-s.t)}前)`;
 document.getElementById('pb').style.width=(fr*100).toFixed(1)+'%';
 document.getElementById('kpi').innerHTML=
  `<div>進み<b>${(fr*100).toFixed(1)}%</b></div><div>ファイル<b>${f(s.done)} / ${f(s.jobs)}</b></div>`+
  `<div>文章<b>${G(s.done_bytes)} / ${G(s.total_bytes)}</b></div><div>トークン<b>${M(s.tokens)}</b></div>`+
  `<div>経過<b>${hm(el)}</b></div><div>残りの見込み<b>${s.finished?'-':hm(eta)}</b></div>`+
  `<div>速さ<b>${(s.done_bytes/1e6/Math.max(1,el)).toFixed(1)} MB/秒</b></div>`+
  `<div>失敗<b${(s.failed||[]).length?' style="color:#dc2626"':''}>${(s.failed||[]).length}</b></div>`+
  ((s.failed||[]).length?`<div style="flex-basis:100%;font-size:12px;color:#dc2626">${(s.failed||[]).slice(-5).map(x=>esc(x.file+': '+x.error)).join('<br>')}</div>`:'');
 document.getElementById('wk').innerHTML='<tr><th class="l">プロセス</th><th class="l">ファイル</th><th class="l">段階</th><th>小分け</th><th>経過</th></tr>'+
  s.workers.filter(w=>w.stage!=='書き出し済み'||w.age<5).map(w=>`<tr><td>${w.pid}</td><td class="l">${esc(w.file)}</td><td class="l">${esc(w.stage)}</td>`+
  `<td>${w.chunks?`<div class="bar small"><div style="width:${100*w.chunk/w.chunks}%"></div></div> ${w.chunk}/${w.chunks}`:''}</td><td>${hm(w.age)}</td></tr>`).join('');
 const srcs=Object.entries(s.sources||{}).sort((a,b)=>b[1].bytes-a[1].bytes);
 document.getElementById('src').innerHTML='<tr><th class="l">データ</th><th>進み</th><th>ファイル</th><th>トークン</th><th>外した文書</th></tr>'+
  srcs.map(([n,v])=>`<tr><td class="l">${esc(n)}</td><td><div class="bar small"><div style="width:${100*v.done_bytes/Math.max(1,v.bytes)}%"></div></div></td>`+
  `<td>${v.done_files}/${v.files}</td><td>${M(v.tokens)}</td><td>${v.docs?`${f(v.removed)} (${(100*v.removed/v.docs).toFixed(1)}%)`:'-'}</td></tr>`).join('');
 const opts=['全体',...Object.keys(s.top_src||{}).sort()]; const se=document.getElementById('sel');
 if(se.options.length!==opts.length){se.innerHTML=opts.map(o=>`<option${o===sel?' selected':''}>${esc(o)}</option>`).join('')}
 const top=sel==='全体'?(s.top||[]):((s.top_src||{})[sel]||[]); const tot=top.reduce((a,x)=>a+x[2],0)||1;
 const base=sel==='全体'?s.tokens:((s.sources||{})[sel]||{}).tokens||1;
 document.getElementById('top').innerHTML='<tr><th>順位</th><th class="l">トークン</th><th>id</th><th>回数</th><th>割合</th></tr>'+
  top.slice(0,sel==='全体'?100:60).map((x,i)=>`<tr><td>${i+1}</td><td class="l"><span class="tok">${esc(x[1])}</span></td><td>${x[0]}</td><td>${f(x[2])}</td><td>${(100*x[2]/Math.max(1,base)).toFixed(2)}%</td></tr>`).join('');
 document.getElementById('rec').innerHTML='<tr><th class="l">ファイル</th><th>トークン</th><th>外した文書</th><th>終わった時刻</th></tr>'+
  (s.recent||[]).map(r=>`<tr><td class="l">${esc(r.file)}</td><td>${f(r.tokens)}</td><td>${f(r.removed)} / ${f(r.docs)}</td><td>${new Date(r.t*1000).toLocaleTimeString('ja-JP')}</td></tr>`).join('');
}
tick(); setInterval(tick,2000);
</script></html>"""


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/status"):
            body, ct = json.dumps(state(), ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8"
        else:
            body, ct = PAGE.encode("utf-8"), "text/html; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", ct)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    LIVE.mkdir(parents=True, exist_ok=True)
    print(f"トークン化の進み具合: http://127.0.0.1:{PORT}/", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
