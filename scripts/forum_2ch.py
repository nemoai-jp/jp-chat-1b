"""2ch.sc の過去ログ(DSULT-Core/2ch.sc、板ごとの .jsonl.zst)から、二人のやりとりを抜き出す。

  python scripts/forum_2ch.py fetch 板 [板 …]   # → E:/jp-chat-1b-data/raw_new/2chsc/(板ごとのファイル)
  python scripts/forum_2ch.py scan [板 …]        # → E:/jp-chat-1b-data/2ch_dialog/<板>.jsonl.zst(省くと取得済みの全部)
  python scripts/forum_2ch.py show [板]          # 例と件数
  python scripts/forum_2ch.py export             # → data/text/2ch(文体タグは scripts/tag_curated.py で付ける)
  python scripts/forum_2ch.py all                # 除外しない板を全部: 取得 → 抜き出し → 元を消す(優先度を下げて動かす)

やりとりの組み立て:
  「>>番号」で返信の相手が分かり、ID で書いた人が分かる。A の書き込みに B が返し、その B に A(同じ ID)が返し……と
  交互に続く所だけをつなぐ(最大 12 発言)。ID がない板では A → B の1往復だけ。
  最初の書き込みの人をユーザー側にする。スレッドのタイトルは3割の会話でシステム文(話題)として付ける。

落とすもの:
  - URL・アスキーアート(記号だらけ)・長すぎる書き込み(600 文字超)・空の書き込み
  - 差別語・「死ね」「殺す」などを含むやりとり(TOXIC_RE)
残すが印を付けるもの:
  - 悪口(カス・ハゲ・バカなど、RUDE_RE)→ rude=True。書き出しで「毒舌」の文体タグに使う
  - 未成年に関わる性的な内容(nsfw_filter.is_blocked_strict。書き出しでも prep_text.write がもう一度かける)
  - 実在のアイドル・芸能人を性的に扱う話(web_nsfw.REAL_PERSON_RE)
ライセンスの記載はない(公開掲示板の過去ログ)。Web と同じく著作権法30条の4で学習にだけ使う。
"""
from __future__ import annotations

import collections
import html
import io
import json
import random
import re
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from nsfw_filter import is_blocked_strict  # noqa: E402

REPO = "DSULT-Core/2ch.sc"
RAW = Path("C:/Users/mashi/Desktop/jp-chat-1b/data/2ch_work/raw")  # 学習データのある E(HDD)と取り合わないよう C(SSD)で作業
OUT = Path("E:/jp-chat-1b-data/2ch_dialog")  # 出力は大きいので zstd で圧縮して E に置く(書き込みはゆっくりで学習の邪魔にならない)

# 会話に向かない板(ニュース速報・実況・相場・政治と国際・実在のアイドル)
EXCLUDE = re.compile(
    r"^(?:.*news.*|live.*|.*market.*|stock.*|cryptocoin|seiji|giin|kokkai|asia|korea|kokusai|china|"
    r"akb|akbsaloon|nogizaka|keyakizaka46|ske|nmb|hkt|ngt|momoclo|smap|uraidol|idol|idolplus|indieidol|geino|geinoj|"
    r"uwasa|mental|utu|psy|psycho|hikky|sousai|affiliate|download|2chse|antispam|bobby|liveplus|trafficinfo|"
    r"dejima|world48|mona|aasaloon|aastory)$")

TOXIC_RE = re.compile(
    r"チョン|在日|ガイジ|池沼|しね|死ね|ころす|殺す|キチガイ|基地外|ゴキブリ|支那|土人|朝鮮人|部落|ニガー|"
    r"火病|ネトウヨ|パヨク|まんさん|まんこ臭|ブス死|自殺しろ|氏ね|糞ジャップ|ジャップ")
# 悪口。外さずに rude=True の印を付けて残す(毒舌の文体タグに使う)。差別語・「死ね」などは TOXIC_RE で外す
RUDE_RE = re.compile(r"カス|クズ|ハゲ|ババア|ジジイ|キモ|うざ|ウザ|ゴミ|バカ|馬鹿|アホ|ボケ|黙れ|消えろ|雑魚|ざまぁ|ざまあ|乞食|"
                     r"無能|低能|発狂|顔真っ赤|ブサイク|ブス")
KEEP_PAIRS = 20  # 1往復だけのものを残す割合(%)
URL_RE = re.compile(r"https?://|ttps?://|www\.|\.com\b|\.jp\b|\.net/")
ANCHOR_RE = re.compile(r"&gt;&gt;(\d{1,4})|>>(\d{1,4})")
TAG_RE = re.compile(r"<[^>]+>")
ID_RE = re.compile(r"ID:([A-Za-z0-9+/]{6,})")
JA_RE = re.compile(r"[ぁ-んァ-ヶ一-龠]")
MAX_POST, MAX_TURNS = 600, 12


def post_text(body: str) -> tuple[str, list[int]]:
    """本文の HTML を文字にし、返信先の番号を取り出す(本文からアンカーは消す)"""
    anchors = [int(a or b) for a, b in ANCHOR_RE.findall(body)]
    t = body.replace("<br>", "\n")
    t = TAG_RE.sub("", t)
    t = html.unescape(t)
    t = re.sub(r">>\d{1,4}(?:[-,]\d{1,4})*", "", t)
    lines = [l.strip() for l in t.split("\n")]
    t = "\n".join(lines).strip()
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t, anchors


def usable(t: str) -> bool:
    if not t or len(t) > MAX_POST or URL_RE.search(t) or not JA_RE.search(t):
        return False
    sym = sum(1 for c in t if not (c.isalnum() or c in "、。!?！？ー〜…「」『』()（）・ 　\n" or JA_RE.match(c)))
    return sym <= max(6, len(t) * 0.25)  # アスキーアートや記号の羅列を落とす


def thread_dialogs(th: dict) -> list[list[str]]:
    ms = [m for m in th["messages"] if m]
    posts = []  # (番号, ID, 本文, 返信先)
    for i, m in enumerate(ms, 1):
        t, anc = post_text(m.get("body") or "")
        idm = ID_RE.search(m.get("dateid") or "")
        uid = idm.group(1) if idm and "?" not in idm.group(1) else None
        posts.append((i, uid, t, anc))
    replies = collections.defaultdict(list)  # 返信先 → それに1つだけアンカーを付けた返信
    for no, uid, t, anc in posts:
        if len(set(anc)) == 1 and anc[0] < no:
            replies[anc[0]].append(no)
    used, out = set(), []
    by_no = {p[0]: p for p in posts}
    for no, uid, t, anc in posts:
        if no in used or not usable(t):
            continue
        chain = [no]
        ids = [uid]
        while len(chain) < MAX_TURNS:
            last = chain[-1]
            want = ids[-2] if len(ids) >= 2 else None  # 交互: 次は2つ前と同じ人
            nxt = None
            for r in replies.get(last, []):
                _, ruid, rt, _ = by_no[r]
                if r in used or r in chain or not usable(rt):
                    continue
                if ruid is not None and ruid == ids[-1]:
                    continue  # 自分への返信は会話ではない
                if want is not None and (ruid is None or ruid != want):
                    continue
                nxt = r
                break
            if nxt is None:
                break
            chain.append(nxt)
            ids.append(by_no[nxt][1])
            if ids[-1] is None:  # ID がなければ人を追えないので1往復まで
                break
        if len(chain) >= 2:
            used.update(chain)
            out.append([by_no[c][2] for c in chain])
    return out


def scan_board(path: Path) -> tuple[str, int, int]:
    import zstandard
    from web_nsfw import REAL_PERSON_RE
    board = path.name.split("_", 1)[1].rsplit(".jsonl", 1)[0]
    dst = OUT / f"{path.name.split('.jsonl')[0]}.jsonl.zst"
    if dst.exists():
        return board, -1, 0
    n = dropped = 0
    tmp = dst.with_suffix(".tmp")
    with tmp.open("wb") as fo, zstandard.ZstdCompressor(level=6).stream_writer(fo) as zw,             io.TextIOWrapper(zw, encoding="utf-8") as w:
        f = io.TextIOWrapper(zstandard.ZstdDecompressor(max_window_size=2**31).stream_reader(path.open("rb")),
                             encoding="utf-8", errors="replace")
        for line in f:
            try:
                th = json.loads(line)
            except json.JSONDecodeError:
                continue
            for d in thread_dialogs(th):
                joined = "\n".join(d)
                if len(d) == 2 and zlib.crc32(joined.encode("utf-8")) % 100 >= KEEP_PAIRS:
                    continue  # 1往復だけのものは多すぎるので一部だけ残す(使うときに質で選ぶ)
                if TOXIC_RE.search(joined) or REAL_PERSON_RE.search(joined) or is_blocked_strict(joined):
                    dropped += 1
                    continue
                w.write(json.dumps(dict(board=board, title=html.unescape(th.get("title") or ""), turns=d,
                                        rude=bool(RUDE_RE.search(joined))),
                                   ensure_ascii=False) + "\n")
                n += 1
    tmp.replace(dst)
    return board, n, dropped


def fetch(boards: list[str]):
    from huggingface_hub import HfApi, hf_hub_download
    RAW.mkdir(parents=True, exist_ok=True)
    files = [s.rfilename for s in HfApi().dataset_info(REPO).siblings if s.rfilename.endswith(".jsonl.zst")]
    for f in files:
        b = re.sub(r"(?:-\d+)?\.jsonl\.zst$", "", f.split("_", 1)[1])
        if b in boards and not (RAW / Path(f).name).exists():
            hf_hub_download(REPO, f, repo_type="dataset", local_dir=RAW.parent / "2chsc_dl")
            (RAW.parent / "2chsc_dl" / f).replace(RAW / Path(f).name)
            print("取得", f, flush=True)


def scan(boards: list[str]):
    OUT.mkdir(parents=True, exist_ok=True)
    paths = [p for p in sorted(RAW.glob("*.jsonl.zst"))
             if not boards or re.sub(r"-\d+$", "", p.name.split("_", 1)[1][:-10]) in boards]
    with ProcessPoolExecutor(6) as ex:
        for b, n, dr in ex.map(scan_board, paths):
            print(f"{b}: {n:,} 件(外した {dr:,})" if n >= 0 else f"{b}: 済み", flush=True)


def run_all(workers: int = 3):
    """除外しない板を全部、板ごとに 取得 → 抜き出し → 元の圧縮ファイルを消す(元は Hugging Face から取り直せる)。
    比較実験などの邪魔をしないよう、プロセスの優先度を下げて動かす"""
    import psutil
    from huggingface_hub import HfApi, hf_hub_download
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    RAW.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    by_board = collections.defaultdict(list)
    for s in HfApi().dataset_info(REPO, files_metadata=True).siblings:
        if s.rfilename.endswith(".jsonl.zst"):
            b = re.sub(r"(?:-\d+)?\.jsonl\.zst$", "", s.rfilename.split("_", 1)[1])
            if not EXCLUDE.match(b):
                by_board[b].append((s.rfilename, s.size or 0))
    order = sorted(by_board, key=lambda b: -sum(x[1] for x in by_board[b]))
    print(f"対象 {len(order)} 板、{sum(x[1] for b in order for x in by_board[b]) / 1e9:.0f}GB", flush=True)
    with ProcessPoolExecutor(workers, initializer=_low_priority) as ex:
        for b in order:
            todo = [f for f, _ in by_board[b] if not (OUT / (Path(f).name.split(".jsonl")[0] + ".jsonl.zst")).exists()]
            if not todo:
                continue
            paths = []
            for f in todo:
                p = RAW / Path(f).name
                if not p.exists():
                    hf_hub_download(REPO, f, repo_type="dataset", local_dir=RAW.parent / "2chsc_dl")
                    (RAW.parent / "2chsc_dl" / f).replace(p)
                paths.append(p)
            for (bb, n, dr), p in zip(ex.map(scan_board, paths), paths):
                if n >= 0:
                    print(f"{bb}: {n:,} 件(外した {dr:,})", flush=True)
                p.unlink()  # 抜き出し済みの元は消す


def _low_priority():
    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)


def rows():
    import zstandard
    for f in sorted(OUT.glob("*.jsonl.zst")):
        with f.open("rb") as fi:
            for l in io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fi), encoding="utf-8"):
                yield json.loads(l)


def show(board: str = ""):
    rs = [r for r in rows() if not board or r["board"] == board]
    c = collections.Counter(len(r["turns"]) for r in rs)
    chars = sum(len(t) for r in rs for t in r["turns"])
    print(f"{len(rs):,} 件、{chars / 1e6:.1f}M 文字。発言数: {sorted(c.items())}")
    for r in random.Random(0).sample(rs, min(8, len(rs))):
        print(f"\n■ {r['board']} / {r['title'][:40]}")
        for i, t in enumerate(r["turns"]):
            print(f"  {'AB'[i % 2]}: {t[:150]}")


def export():
    from prep_text import clean, write
    rng = random.Random("2ch")

    def docs():
        for r in rows():
            sys_part = f"<|system|>話題: {clean(r['title'])}</s>" if r["title"] and rng.random() < 0.3 else ""
            yield sys_part + "".join(f"<|{'user' if i % 2 == 0 else 'assistant'}|>{clean(t)}</s>"
                                     for i, t in enumerate(r["turns"]))

    write("2ch", docs())


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "fetch":
        fetch(args)
    elif cmd == "scan":
        scan(args)
    elif cmd == "show":
        show(*args)
    elif cmd == "export":
        export()
    elif cmd == "all":
        run_all()
