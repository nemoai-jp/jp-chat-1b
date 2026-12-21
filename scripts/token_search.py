"""トークンの検索画面(http://127.0.0.1:8354/)。語彙を文字や id で探し、トークン化済みデータでの出現回数を出す。
クリックしたトークンを含む文章を、ページ方式で全文表示する。
  python scripts/token_search.py
読むのは data/tokenized/*/*.bin と data/text/*/*.txt だけで、何も書き換えない。トークン化の途中でも使える。
"""
import html
import json
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from nsfw_filter import blocked_for  # noqa: E402
from text_fix import fix  # noqa: E402
from tokenize_monitor import VOC  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TOK = ROOT / "data" / "tokenized"
TEXT = ROOT / "data" / "text"
PORT = 8354
LIMIT = 200

lock = threading.Lock()
seen: dict[str, float] = {}
per_src: dict[str, np.ndarray] = {}
info = {"done": 0, "files": 0}
doc_cache: dict[tuple[str, str], dict] = {}


def scan():
  while True:
    files = sorted(TOK.glob("*/*.bin"))
    info["files"] = len(files)
    changed = [f for f in files if str(f) in seen and seen[str(f)] != f.stat().st_mtime]
    if changed:
      for name in {f.parent.name for f in changed}:
        with lock:
          per_src.pop(name, None)
        for k in [k for k in seen if Path(k).parent.name == name]:
          del seen[k]
    for f in files:
      key = str(f)
      if key in seen:
        continue
      try:
        t = f.stat().st_mtime
        c = np.bincount(np.fromfile(f, dtype=np.uint32), minlength=len(VOC))[:len(VOC)]
      except OSError:
        continue
      with lock:
        per_src[f.parent.name] = per_src.get(f.parent.name, np.zeros(len(VOC), dtype=np.int64)) + c
      seen[key] = t
      info["done"] = len(seen)
    info["done"] = len(seen)
    time.sleep(60)


def search(q: str, mode: str, src: str):
  with lock:
    if src:
      counts = per_src.get(src, np.zeros(len(VOC), dtype=np.int64))
    else:
      counts = sum(per_src.values()) if per_src else np.zeros(len(VOC), dtype=np.int64)
    sources = sorted(per_src)
  total = int(counts.sum())
  key = q.replace(" ", "␣").replace("　", "□").replace("\n", "⏎")
  if mode == "id":
    ids = [int(q)] if q.isdigit() and int(q) < len(VOC) else []
  elif mode == "exact":
    ids = [i for i, t in enumerate(VOC) if t == key]
  elif mode == "prefix":
    ids = [i for i, t in enumerate(VOC) if key and t.startswith(key)]
  else:
    ids = [i for i, t in enumerate(VOC) if key and key in t]
  ids.sort(key=lambda i: -counts[i])
  rows = [[i, VOC[i], int(counts[i])] for i in ids[:LIMIT]]
  return {"rows": rows, "hits": len(ids), "tokens": total, "sources": sources, **info}


def by_source(i: int):
  with lock:
    rows = [[n, int(c[i]), int(c.sum())] for n, c in per_src.items() if 0 <= i < len(VOC)]
  return sorted([r for r in rows if r[1]], key=lambda r: -r[1])


SHOW = {"␣": " ", "□": "　", "⏎": "\n", "⇥": "\t", "▁": " "}
SCAN_SECONDS = 15      # 1 回の表示で文書を探す時間の上限(超えたら、そこまでの結果を返し、続きは次の要求で探す)
MAX_DOC_CHARS = 200_000  # 1 文書の表示の上限(長い小説で画面が固まらないように)
docs_lock = threading.Lock()  # 文書探しは同時に 1 つだけ(同じファイルを何度も読まない)


def _needle_from_token(tok_id: int, fallback_q: str) -> str:
  """トークンの表示用の印(␣ □ ⏎ ⇥)を元の文字に戻す。<0xE3> のようなバイトのトークンは文字列で探せないので空"""
  if 0 <= tok_id < len(VOC):
    tok = VOC[tok_id]
    if re.fullmatch(r"<0x[0-9A-F]{2}>", tok):
      return ""
    return "".join(SHOW.get(c, c) for c in tok)
  return "".join(SHOW.get(c, c) for c in fallback_q)


def _text_files(src: str, tok_id: int) -> list[Path]:
  """data/text のファイル。全データのときは、そのトークンが多いデータから順に並べ、1 回も出ないデータは飛ばす"""
  if not TEXT.exists():
    return []
  dirs = [d for d in TEXT.iterdir() if d.is_dir() and (not src or d.name == src)]
  if not src and 0 <= tok_id < len(VOC):
    with lock:
      cnt = {n: int(c[tok_id]) for n, c in per_src.items()}
    if cnt:
      dirs = [d for d in dirs if cnt.get(d.name, 0) > 0]
      dirs.sort(key=lambda d: -cnt.get(d.name, 0))
  out = []
  for d in dirs:
    out += sorted(d.glob("part-*.txt"))
  return out


def _docs_of(f: Path):
  """ファイルを読み、文章の直しをかけ、学習から外す判定に当たる文書を除いた (番号, 本文) を返す"""
  judge = blocked_for(f.parent.name)
  fixed = fix(f.read_text(encoding="utf-8"), f.parent.name)
  for idx, raw in enumerate(fixed.split("<s>")[1:], 1):
    if judge(raw):
      continue  # 学習に入らない文書は出さない(tokenize_corpus.py と同じ判定)
    yield idx, raw.split("</s>")[0].strip()


def _scan_more(st: dict, want: int):
  """st の続きから、当たった文書が want 件になるか、時間の上限まで探す。覚えるのは場所だけ"""
  t0 = time.time()
  while len(st["hits"]) < want and st["next"] < len(st["files"]) and time.time() - t0 < SCAN_SECONDS:
    f = st["files"][st["next"]]
    try:
      for idx, body in _docs_of(f):
        if st["needle"] in body:
          st["hits"].append((str(f), idx))
    except OSError:
      pass
    st["next"] += 1
  st["done"] = st["next"] >= len(st["files"])


def _load_doc(path: str, idx: int) -> str:
  f = Path(path)
  for i, body in _docs_of(f):
    if i == idx:
      return body
  return ""


def find_docs(tok_id: int, q: str, src: str, page: int, size: int):
  needle = _needle_from_token(tok_id, q)
  page = max(1, page)
  size = max(1, min(50, size))
  ckey = (needle, src)
  with docs_lock:
    st = doc_cache.get(ckey)
    from_cache = st is not None
    if st is None:
      st = {"needle": needle, "files": _text_files(src, tok_id) if needle else [], "next": 0, "hits": [], "done": False}
      doc_cache[ckey] = st
    _scan_more(st, page * size + 1)
    hits = st["hits"]
    total = len(hits)
    pages = max(1, (total + size - 1) // size)
    page = min(page, pages)
    sel = hits[(page - 1) * size: page * size]
    items = []
    by_file: dict[str, list[int]] = {}
    for p, i in sel:
      by_file.setdefault(p, []).append(i)
    texts = {}
    for p, idxs in by_file.items():  # 同じファイルの文書はまとめて 1 回で読む
      want = set(idxs)
      for i, body in _docs_of(Path(p)):
        if i in want:
          texts[(p, i)] = body
    for p, i in sel:
      body = texts.get((p, i), "")
      cut = len(body) > MAX_DOC_CHARS
      items.append({"src": Path(p).parent.name, "file": Path(p).name, "doc_no": i,
                    "text": body[:MAX_DOC_CHARS] + ("\n…(長いので途中まで)" if cut else "")})
    return {
      "tok_id": tok_id,
      "token_str": VOC[tok_id] if 0 <= tok_id < len(VOC) else "",
      "needle": needle,
      "page": page,
      "size": size,
      "total": total,
      "complete": st["done"],
      "scanned": st["next"],
      "files": len(st["files"]),
      "pages": pages,
      "has_more": page * size < total or not st["done"],
      "cached": from_cache,
      "cache_keys": len(doc_cache),
      "items": items,
    }


def clear_cache():
  with docs_lock:
    n = len(doc_cache)
    doc_cache.clear()
  return {"cleared": n}


def _highlight_html(text: str, needle: str) -> str:
  if not needle:
    return html.escape(text)
  pat = re.compile(re.escape(needle))
  parts = []
  last = 0
  for m in pat.finditer(text):
    parts.append(html.escape(text[last:m.start()]))
    parts.append(f"<mark>{html.escape(m.group(0))}</mark>")
    last = m.end()
  parts.append(html.escape(text[last:]))
  return "".join(parts)


PAGE = """<!doctype html><html lang="ja"><meta charset="utf-8"><title>トークン検索</title>
<style>
body{font-family:'Yu Gothic UI','Meiryo',sans-serif;margin:16px;background:#fafafa;color:#222}
h1{font-size:20px;margin:0 0 8px} h2{font-size:16px;margin:18px 0 8px}
input,select,button{font-size:14px;padding:4px 8px}
button{cursor:pointer}
table{border-collapse:collapse;font-size:13px;background:#fff}td,th{border:1px solid #ddd;padding:3px 8px;text-align:right}
td.l,th.l{text-align:left} tr.r{cursor:pointer} tr.r:hover{background:#eef4ff} tr.sel{background:#dbeafe}
.tok{font-family:Consolas,'MS Gothic',monospace;background:#f1f5f9;padding:0 4px;border-radius:3px}
.cols{display:flex;gap:24px;flex-wrap:wrap;align-items:flex-start;margin-top:10px}.muted{color:#888}
.pager{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:10px 0}
.doc-card{background:#fff;border:1px solid #ddd;border-radius:6px;padding:10px 12px;margin-bottom:10px}
.doc-meta{font-size:12px;color:#555;margin-bottom:6px;font-family:Consolas,'MS Gothic',monospace}
.doc-body{white-space:pre-wrap;word-break:break-word;font-size:13px;line-height:1.6;margin:0}
mark{background:#fde047;padding:0 2px;border-radius:2px}
</style>
<h1>トークン検索</h1>
<input id="q" placeholder="文字か id を入力" size="30" autofocus>
<select id="mode"><option value="part">含む</option><option value="prefix">始まる</option><option value="exact">完全一致</option><option value="id">id</option></select>
<select id="src"><option value="">全データ</option></select>
<button id="clear-cache-btn" type="button">キャッシュクリア</button>
<div id="msg" class="muted"></div>
<div class="cols"><table id="res"></table><table id="det"></table></div>

<div id="docs-sec" style="display:none">
  <h2 id="docs-title">該当する文章(全文)</h2>
  <div class="pager">
    <button id="prev-btn">前へ</button>
    <span id="page-info">1 / 1 ページ</span>
    <button id="next-btn">次へ</button>
    <label>件数:
      <select id="page-size">
        <option value="10" selected>10</option>
        <option value="25">25</option>
        <option value="50">50</option>
      </select>
    </label>
    <span id="docs-count" class="muted"></span>
    <span id="cache-badge" class="muted"></span>
  </div>
  <div id="docs-list"></div>
</div>

<script>
const $=id=>document.getElementById(id), f=n=>n.toLocaleString('ja-JP');
const esc=s=>String(s).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
const hl=(text,needle)=>{
  if(!needle)return esc(text);
  return text.split(needle).map(part=>esc(part)).join('<mark>'+esc(needle)+'</mark>');
};

let timer, curTokId=null, curPage=1;

async function run(){
 const s=await (await fetch('/search?'+new URLSearchParams({q:$('q').value,mode:$('mode').value,src:$('src').value}))).json();
 if($('src').options.length!==s.sources.length+1){const v=$('src').value;
  $('src').innerHTML='<option value="">全データ</option>'+s.sources.map(n=>`<option>${esc(n)}</option>`).join('');$('src').value=v}
 $('msg').textContent=`数え終わったファイル ${f(s.done)} / ${f(s.files)}、当たった語彙 ${f(s.hits)}(多い順に ${s.rows.length} 件)`;
 $('res').innerHTML='<tr><th class="l">トークン</th><th>id</th><th>回数</th><th>100万トークンあたり</th></tr>'+
  s.rows.map(r=>`<tr class="r${curTokId===r[0]?' sel':''}" data-id="${r[0]}"><td class="l"><span class="tok">${esc(r[1])}</span></td><td>${r[0]}</td><td>${f(r[2])}</td><td>${(r[2]*1e6/Math.max(1,s.tokens)).toFixed(2)}</td></tr>`).join('');
 $('det').innerHTML='';
}

async function loadDocs(page=1){
 if(curTokId===null)return;
 curPage=page;
 const size=parseInt($('page-size').value,10)||10;
 const params=new URLSearchParams({
  id:String(curTokId),
  q:$('q').value,
  src:$('src').value,
  page:String(curPage),
  size:String(size)
 });
 $('docs-sec').style.display='block';
 $('docs-list').innerHTML='<div class="muted">探しています…(1 回最長 15 秒。大きいファイルだとそれより少し長くかかる)</div>';
 let d;
 try{d=await (await fetch('/docs?'+params)).json()}
 catch(e){$('docs-list').innerHTML='<div class="muted">文章を取れなかった(検索画面のサーバーの窓にエラーが出ていないか見てください)</div>';return}
 curPage=d.page;
 $('docs-title').textContent=`該当する文章(全文) — トークン: ${d.token_str} (id: ${d.tok_id}) / 検索語: ${d.needle}`;
 $('page-info').textContent=`${f(d.page)} / ${f(d.pages)} ページ`;
 $('prev-btn').disabled=d.page<=1;
 $('next-btn').disabled=!d.has_more;
 $('docs-count').textContent=d.complete?`全 ${f(d.total)} 件`:`${f(d.total)} 件以上(${f(d.scanned)} / ${f(d.files)} ファイルを探した。「次へ」で続きを探す)`;
 $('cache-badge').textContent=d.cached?`(続きから探した / ${d.cache_keys} 件保持)`:`(新しく探した / ${d.cache_keys} 件保持)`;
 if(!d.needle)$('docs-list').innerHTML='<div class="muted">このトークンはバイトの一部なので、文字では探せない</div>';
 if(d.needle)$('docs-list').innerHTML=d.items.length
  ? d.items.map(it=>`<div class="doc-card"><div class="doc-meta">${esc(it.src)} / ${esc(it.file)} #${it.doc_no}</div><pre class="doc-body">${hl(it.text,d.needle)}</pre></div>`).join('')
  : '<div class="muted">該当する文章が見つからなかったよっ</div>';
}

$('clear-cache-btn').onclick=async()=>{
 const r=await (await fetch('/cache/clear',{method:'POST'})).json();
 $('cache-badge').textContent=`(キャッシュを ${r.cleared} 件クリアしたよっ)`;
 if(curTokId!==null)await loadDocs(1);
};

$('res').onclick=async e=>{
 const tr=e.target.closest('tr.r'); if(!tr)return;
 curTokId=parseInt(tr.dataset.id,10);
 document.querySelectorAll('#res tr.r').forEach(x=>x.classList.toggle('sel',x===tr));
 const d=await (await fetch('/token?id='+tr.dataset.id)).json();
 $('det').innerHTML='<tr><th class="l">データ別(id '+tr.dataset.id+')</th><th>回数</th><th>100万トークンあたり</th></tr>'+
  d.map(r=>`<tr><td class="l">${esc(r[0])}</td><td>${f(r[1])}</td><td>${(r[1]*1e6/Math.max(1,r[2])).toFixed(2)}</td></tr>`).join('');
 await loadDocs(1);
};

$('prev-btn').onclick=()=>loadDocs(curPage-1);
$('next-btn').onclick=()=>loadDocs(curPage+1);
$('page-size').onchange=()=>loadDocs(1);

const later=()=>{clearTimeout(timer);timer=setTimeout(run,300)};
$('q').oninput=later; $('mode').onchange=run; $('src').onchange=()=>{run();if(curTokId!==null)loadDocs(1);}; run();
</script></html>"""


class H(BaseHTTPRequestHandler):
  def do_GET(self):
    u = urlparse(self.path)
    a = {k: v[0] for k, v in parse_qs(u.query).items()}
    if u.path == "/search":
      r = search(a.get("q", ""), a.get("mode", "part"), a.get("src", ""))
      body, ct = json.dumps(r, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8"
    elif u.path == "/token":
      i = a.get("id", "")
      body = json.dumps(by_source(int(i)) if i.isdigit() else []).encode("utf-8")
      ct = "application/json; charset=utf-8"
    elif u.path == "/docs":
      tok_id = int(a["id"]) if a.get("id", "").isdigit() else -1
      page = int(a["page"]) if a.get("page", "").isdigit() else 1
      size = int(a["size"]) if a.get("size", "").isdigit() else 10
      r = find_docs(tok_id, a.get("q", ""), a.get("src", ""), page, size)
      body, ct = json.dumps(r, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8"
    else:
      body, ct = PAGE.encode("utf-8"), "text/html; charset=utf-8"
    self.send_response(200)
    self.send_header("Content-Type", ct)
    self.send_header("Cache-Control", "no-store")
    self.end_headers()
    self.wfile.write(body)

  def do_POST(self):
    u = urlparse(self.path)
    if u.path == "/cache/clear":
      r = clear_cache()
      body = json.dumps(r, ensure_ascii=False).encode("utf-8")
      self.send_response(200)
      self.send_header("Content-Type", "application/json; charset=utf-8")
      self.send_header("Cache-Control", "no-store")
      self.end_headers()
      self.wfile.write(body)
    else:
      self.send_response(404)
      self.end_headers()

  def log_message(self, *a):
    pass


if __name__ == "__main__":
  threading.Thread(target=scan, daemon=True).start()
  print(f"トークン検索: http://127.0.0.1:{PORT}/", flush=True)
  ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
