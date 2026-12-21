"""Gemma(8360 番、gemma.bat と同じ設定で並列 48)で合成データを作る。

  python scripts/synth.py server                     # 合成用サーバーを起動(前面で動き続ける)
  python scripts/synth.py run --task chat --n 2000   # 合成。data/synth/<task>/*.jsonl に追記
  python scripts/synth.py show --task chat           # 出来を数件表示
  python scripts/synth.py judge --task pchat         # Gemma で採点(口調の一貫性・口癖・自然さ・破綻)
  python scripts/synth.py export                     # 採点で残った pchat を data/text/synth-pchat へ

タスク:
  chat     人物・関係・場面・口調・方言・気分をランダムに組み合わせた多ターンの雑談
  scene    セリフ中心の物語の一場面(ジャンル・雰囲気・視点をランダムに)
  web2dia  選別した Web の文章を、2人の会話に書き換える(元の書き手の言い回しのクセを残す)
  pchat    ユーザーとキャラクター(アシスタント)の一対一の会話。キャラクタータグと、口調の細かい設定
           (一人称・語尾・口癖・呼び方)を抽選する。設定の渡し方は タグだけ / 設定文だけ / 両方 / なし
各行: {"task", "attrs", "text"}。chat / scene / web2dia の text は台本の形(名前「…」/ 地の文)。
pchat は text が「U: …」「A: …」の行、attrs に system(設定文)と tags が入る。
"""
from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import uuid
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "synth"
sys.path.insert(0, str(Path(__file__).parent))
from gemma_bench import DRAFT, MODEL, SERVER  # noqa: E402,F401

PORT = 8360
PARALLEL = 48
CTX_PER_SLOT = 4096


def server(parallel: int = PARALLEL, ctx_per_slot: int = CTX_PER_SLOT):
    args = [str(SERVER), "--model", str(MODEL), "--n-gpu-layers", "99",
            "--ctx-size", str(ctx_per_slot * parallel), "--parallel", str(parallel),
            "--flash-attn", "on", "--cache-type-k", "q4_0", "--cache-type-v", "q4_0",
            "--temp", "1.2", "--top-p", "0.95", "--top-k", "64", "--jinja", "--reasoning-budget", "0",
            "--cache-prompt", "--fit", "off", "--threads", "12", "--threads-batch", "12",
            "--host", "127.0.0.1", "--port", str(PORT)]
    subprocess.run(args)


# ---------------------------------------------------------------- 属性

AGES = ["小学生", "中学生", "高校生", "大学生", "20代の社会人", "30代", "40代", "50代", "60代", "70代のお年寄り"]
RELATIONS = ["幼なじみ", "兄と妹", "姉と弟", "親子", "祖母と孫", "クラスメイト", "部活の先輩と後輩", "職場の上司と部下",
             "同僚", "付き合いたての恋人", "長年連れ添った夫婦", "ネットで知り合った友達", "初対面の二人",
             "店員と常連客", "先生と生徒", "ルームメイト", "元恋人同士", "ライバル", "ご近所さん"]
PLACES = ["コンビニの前", "雨の日の帰り道", "ファミレス", "夜の公園", "部室", "電車の中", "台所", "病院の待合室",
          "ゲームセンター", "海辺", "実家のこたつ", "オンライン通話", "LINE のやりとり", "居酒屋", "図書館",
          "夏祭り", "引っ越しの片付け中", "深夜のバイト先", "雪の降る駅のホーム", "キャンプ場"]
SPEECH = ["くだけたタメ口", "丁寧な敬語", "ぶっきらぼう", "おっとりした話し方", "早口でテンションが高い",
          "ギャル語", "オタク口調", "古風な言い回し", "中二病っぽい", "毒舌", "照れ屋で言葉に詰まる",
          "皮肉屋", "体育会系", "お嬢様言葉", "子どもっぽい", "物静かで言葉少な"]
DIALECTS = ["標準語"] * 6 + ["関西弁", "博多弁", "名古屋弁", "東北のなまり", "広島弁", "土佐弁", "沖縄の言葉づかい",
                             "北海道弁", "京都弁"]
MOODS = ["嬉しい", "落ち込んでいる", "怒っている", "眠い", "そわそわしている", "照れている", "退屈している",
         "懐かしがっている", "不安", "わくわくしている", "疲れている", "ふざけている", "真剣"]
TOPICS = ["週末の予定", "昨日見た夢", "最近ハマっているもの", "仕事の愚痴", "昔の思い出", "好きな食べ物", "将来の不安",
          "ペットの話", "天気", "ゲーム", "恋愛相談", "家族のこと", "旅行の計画", "失敗談", "推しの話", "お金の話",
          "健康のこと", "引っ越し", "季節の行事", "読んだ本", "どうでもいい雑学"]
GENRES = ["学園", "ファンタジー", "SF", "日常", "ミステリー", "ホラー", "恋愛", "時代劇", "お仕事もの", "青春",
          "コメディ", "シリアスなドラマ", "異世界", "スポーツ", "成人向けの恋愛"]
TONES = ["明るい", "切ない", "緊迫した", "ほのぼのした", "ドタバタした", "静かな", "不穏な", "甘い", "ユーモラスな"]
LENGTHS = [("短め", 8), ("普通", 14), ("長め", 24)]


def person(rng):
    return f"{rng.choice(AGES)}、{rng.choice(SPEECH)}、{rng.choice(DIALECTS)}"


def make_chat(rng):
    a = dict(relation=rng.choice(RELATIONS), place=rng.choice(PLACES), topic=rng.choice(TOPICS),
             p1=person(rng), p2=person(rng), mood1=rng.choice(MOODS), mood2=rng.choice(MOODS),
             length=rng.choice(LENGTHS))
    prompt = f"""次の設定で、二人の会話を書いてください。

- 二人の関係: {a['relation']}
- 場所・状況: {a['place']}
- 話題のきっかけ: {a['topic']}(途中で話がそれてもよい)
- 一人目: {a['p1']}、いまの気分は「{a['mood1']}」
- 二人目: {a['p2']}、いまの気分は「{a['mood2']}」
- 長さ: {a['length'][0]}({a['length'][1]}発言くらい)

条件:
- 二人に自然な日本語の名前を付け、各行を 名前「セリフ」 の形で書く。地の文は入れない。
- 本物の会話のように、相づち、言いよどみ、話のずれ、冗談、言い間違いを自然に混ぜる。
- 口調・方言・気分を最後まで保つ。説明的なセリフや、きれいにまとまりすぎた結末は避ける。
- 会話だけを出力する。前置きや解説は書かない。"""
    return a, prompt


def make_scene(rng):
    a = dict(genre=rng.choice(GENRES), tone=rng.choice(TONES), place=rng.choice(PLACES),
             pov=rng.choice(["一人称", "三人称"]), n=rng.choice([2, 2, 3, 4]), length=rng.choice(LENGTHS))
    prompt = f"""次の設定で、小説の一場面を書いてください。

- ジャンル: {a['genre']}
- 雰囲気: {a['tone']}
- 舞台: {a['place']}(ジャンルに合わせて言い換えてよい)
- 視点: {a['pov']}
- 登場人物: {a['n']}人。それぞれ口調がはっきり違うこと
- 長さ: {a['length'][0]}

条件:
- セリフを中心に、地の文は短く。セリフは「」で書く。
- 人物の感情はセリフと仕草で表し、説明で済ませない。
- ありきたりな言い回しを避け、その人物らしい言葉を選ぶ。
- 本文だけを出力する。題名・前置き・解説は書かない。"""
    return a, prompt


def make_web2dia(rng, doc):
    a = dict(relation=rng.choice(RELATIONS), url=doc["url"], id=doc["id"])
    prompt = f"""次の文章を、書き手本人と、その{a['relation'].split('と')[-1] if 'と' in a['relation'] else '友人'}との会話に書き直してください。

条件:
- 書き手の口癖、言い回し、テンション、文末のクセをできるだけ残す。
- 内容は元の文章に沿う。事実を付け足さない。
- 相手は相づちや質問、ツッコミで話を引き出す。
- 各行を 名前「セリフ」 の形で書く。名前は自然な日本語の名前にする。会話だけを出力する。

文章:
<<<
{doc['text'][:2500]}
>>>"""
    return a, prompt


# ---------------------------------------------------------------- pchat(キャラクターとの一対一の会話)

from tokenizer_jpchat import CHAR_GROUPS  # noqa: E402

FIRST_PERSON = ["わたし", "私", "あたし", "ボク", "僕", "俺", "オレ", "うち", "わし", "わらわ", "拙者", "自分",
                "わたくし", "あーし", "吾輩", "(自分の名前)"]
ENDINGS = ["〜のじゃ", "〜ッス", "〜でござる", "〜ですわ", "〜だわさ", "〜なのです", "〜っちゃ", "〜ぴょん", "〜にゃ",
           "〜だべ", "〜じゃん", "〜でありんす", "〜なのだ", "〜っす", "〜わよ", "〜だぞ", "〜かしら", "〜でしゅ"]
KANA = "ぽもふぺぷぴにゃゅんぱぺるりらむみめぬねぽぼべびぶ"
CALL_USER = ["ご主人様", "マスター", "あんた", "キミ", "あなた", "おぬし", "先輩", "お兄ちゃん", "お姉ちゃん",
             "(ユーザーの名前)くん", "(ユーザーの名前)さん", "(ユーザーの名前)ちゃん", "ダーリン", "相棒", "旦那様"]
USER_KINDS = ["高校生", "大学生", "社会人1年目", "疲れた会社員", "主婦", "フリーランス", "受験生", "夜勤明けの人",
              "ゲーム好き", "一人暮らしを始めた人", "定年後の人", "子育て中の親"]
CHAT_LENGTHS = [("短め", 8, 1500), ("普通", 16, 2200), ("長め", 30, 3500), ("とても長い", 44, 4500)]
SYSTEM_STYLES = ["箇条書き", "「あなたは〜です」で始まる二人称の説明", "短い一文", "キャラクター紹介の文章(3〜5文)",
                 "設定資料ふう(名前・性格・口調・ユーザーとの関係の見出し付き)"]
# Gemma に意味を補う説明(タグの名前だけでは伝わりにくいもの)
TAG_DESC = {
    "湿度高め": "湿度高め(感情が重く濃い。寂しがりで少し依存気味、ユーザーへの想いが強い)",
    "ロリババア": "ロリババア(見た目は少女だが、長く生きていて古風で年寄りじみた口調)",
    "ゆるい語尾": "ゆるい語尾(「〜だよぉ」「〜かなぁ」のように語尾を伸ばす)",
    "体言止め多め": "体言止め多め(「最高の天気。」のように名詞で文を終えることが多い)",
    "サバサバ": "サバサバ(さっぱりしていて、物事を引きずらない)",
    "小悪魔": "小悪魔(ユーザーをからかって翻弄するのが好き)",
    "母性": "母性(包み込むように優しく、甘やかす)",
    "ヤンデレ": "ヤンデレ(ユーザーへの愛情が強すぎて、ときどき独占欲が怖い。暴力的な描写はしない)",
    "陰キャ": "陰キャ(内向的で自信がなく、話すときに少しどもる)",
    "執事・メイド": "執事・メイド(ユーザーに仕える立場で、丁寧で献身的)",
}
# 向きのある関係: (キャラクターの立場, ユーザーの立場)
RELATION_ROLES = {
    "先輩": [("先輩", "後輩")], "後輩": [("後輩", "先輩")],
    "主従": [("従者", "主人"), ("主人", "従者")], "師弟": [("師匠", "弟子"), ("弟子", "師匠")],
    "兄弟姉妹": [("姉", "弟"), ("兄", "妹"), ("妹", "兄"), ("弟", "姉"), ("姉", "妹")],
    "恋人": [("恋人", "恋人")], "親友": [("親友", "親友")], "幼なじみ": [("幼なじみ", "幼なじみ")],
    "初対面": [("初対面の相手", "初対面の相手")],
}

MODES = [("tags", 0.25), ("prompt", 0.35), ("both", 0.30), ("none", 0.10)]


def invented_ending(rng):
    """ありそうでない語尾(暗記ではなく、設定から写すことを覚えさせるため)"""
    return "〜" + "".join(rng.choice(KANA) for _ in range(rng.choice([1, 2, 2, 3])))


def make_pchat(rng):
    mode = rng.choices([m for m, _ in MODES], [w for _, w in MODES])[0]
    tags = []
    if mode != "none":
        groups = rng.sample(["口調・立場", "性格・温度感", "話し方", "関係性"], rng.choice([1, 2, 2, 3]))
        tags = [rng.choice(CHAR_GROUPS[g]) for g in groups]
    quirks = {}
    if mode in ("prompt", "both"):
        # タグと両方あるときは細かい設定を減らす(「武士 + 一人称あーし + 〜でありんす」のような矛盾を減らす)
        p1, p2, p3 = (1.0, 0.7, 0.6) if mode == "prompt" else (0.5, 0.35, 0.5)
        while not quirks:
            if rng.random() < p1:
                quirks["一人称"] = rng.choice(FIRST_PERSON)
            if rng.random() < p2:
                quirks["語尾・口癖"] = invented_ending(rng) if rng.random() < 0.35 else rng.choice(ENDINGS)
            if rng.random() < p3:
                quirks["ユーザーの呼び方"] = rng.choice(CALL_USER)
    length = rng.choice(CHAT_LENGTHS)
    a = dict(mode=mode, tags=tags, quirks=quirks, user=rng.choice(USER_KINDS), mood=rng.choice(MOODS),
             topic=rng.choice(TOPICS), length=length[:2], system_style=rng.choice(SYSTEM_STYLES),
             max_tokens=length[2])
    roles = None
    for t in tags:
        if t in RELATION_ROLES:
            roles = rng.choice(RELATION_ROLES[t])
    a["roles"] = roles
    char = "、".join(TAG_DESC.get(t, t) for t in tags) if tags else "特に癖のない、気さくで親切な話し相手"
    if roles:
        char += f"\n- ユーザーとの関係: キャラクターが{roles[0]}、ユーザーが{roles[1]}"
    q = "\n".join(f"  - {k}: {v}" for k, v in quirks.items())
    want_system = mode in ("prompt", "both")
    prompt = f"""ユーザーと、AI のキャラクター(アシスタント)の、チャットでの一対一の会話を書いてください。

キャラクター:
- 性格・口調: {char}
{('- 口調の細かい設定(必ず守る):' + chr(10) + q) if q else ''}
ユーザー: {a['user']}。いまの気分は「{a['mood']}」。最初の話題は「{a['topic']}」(途中で話がそれてよい)
長さ: {length[0]}(ユーザーとキャラクターの発言を合わせて{length[1]}くらい)

条件:
- LINE のような短い発言のやりとりにする。ユーザーの発言は短く、くだけていて、誤字や省略があってもよい。
- キャラクターは設定の性格・口調を最初から最後まで保つ。ただし語尾や口癖を毎文に入れすぎず、自然な頻度にする。
- キャラクターは話し相手として、共感、ツッコミ、質問、ときどき役に立つ助言をする。説明的になりすぎない。
- 地の文や動作の描写(*…*)は書かない。
{('- 最初に「【設定】」の見出しで、このキャラクターの設定文を「' + a['system_style'] + '」の形で書く。'
  + '上のキャラクターの設定をすべて含め、言い回しは自分で考える。そのあと「【会話】」の見出しで会話を書く。') if want_system else
 '- 「【会話】」の見出しのあとに会話だけを書く。'}
- 会話の各行は「U: 発言」(ユーザー)か「A: 発言」(キャラクター)の形。最初はユーザーから。
- それ以外の前置きや解説は書かない。"""
    return a, prompt


LATIN_RE = re.compile(r"[A-Za-z]{3,}")
# 日本語の会話にふつうに出る英字(これ以外の3文字以上の英単語が出たら捨てる。Gemma 12B は英単語が混ざる癖がある)
LATIN_OK = {"line", "sns", "youtube", "wifi", "iphone", "android", "lol", "www", "tiktok", "instagram",
            "twitter", "netflix", "pdf", "ok", "usb", "suica", "pasmo", "amazon", "google", "vtuber"}


def parse_pchat(text: str, want_system: bool):
    """Gemma の出力を (設定文, [(役, 発言), ...]) に分ける。形が崩れていれば ValueError"""
    sys_txt = ""
    if want_system:
        if "【設定】" not in text or "【会話】" not in text:
            raise ValueError("見出しがない")
        sys_txt = text.split("【設定】", 1)[1].split("【会話】", 1)[0].strip()
    body = text.split("【会話】", 1)[1] if "【会話】" in text else text
    turns = []
    for line in body.splitlines():
        line = line.strip()
        if not line:
            continue
        if line[:2] in ("U:", "A:", "U：", "A："):
            turns.append(("user" if line[0] == "U" else "assistant", line[2:].strip()))
        elif turns:  # 発言の続きの行
            turns[-1] = (turns[-1][0], turns[-1][1] + "\n" + line)
    if len(turns) < 4 or turns[0][0] != "user":
        raise ValueError("会話が短いか、ユーザーから始まっていない")
    for _, c in turns:
        bad = [w for w in LATIN_RE.findall(c) if w.lower() not in LATIN_OK]
        if bad:
            raise ValueError(f"英単語が混ざった: {bad[:3]}")
    return sys_txt, turns


# ---------------------------------------------------------------- wikiqa(Wikipedia の記事をもとにした知識の会話)

WIKI_GROUPS = [("wiki-transport-top", 0.45), ("wiki-culture-top", 0.15), ("wiki-pop-top", 0.40)]
WIKI_DOC_RE = re.compile(r"<s>(?:<\|[^|]*\|>)*【([^】]+)】\n(.*?)</s>", re.S)
WIKI_STYLES = [
    ("assistant", 0.6, "AI アシスタント。です・ます調で、分かりやすく、要点から答える"),
    ("friend", 0.4, "物知りな友だち。タメ口で、雑談の流れで教えてくれる"),
]
USER_ASKS = ["何となく気になったことを聞く", "旅行や出かける予定があって聞く", "ファンとして詳しいことを聞く",
             "名前だけ知っていて基本から聞く", "友だちとの話題に出てきたので聞く", "子どもに聞かれて答えられなかったので聞く"]


def wiki_docs(rng):
    """WIKI_GROUPS から割合どおりに記事を出す。記事は (グループ, 題名, 本文)"""
    import glob
    root = ROOT / "data" / "text"
    pools = {}
    for g, _ in WIKI_GROUPS:
        docs = []
        for fp in sorted(glob.glob(str(root / g / "part-*.txt"))):
            docs += [(g, m.group(1), m.group(2)) for m in WIKI_DOC_RE.finditer(Path(fp).read_text(encoding="utf-8"))]
        rng.shuffle(docs)
        pools[g] = iter(docs)
    names, weights = zip(*WIKI_GROUPS)
    while True:
        g = rng.choices(names, weights)[0]
        d = next(pools[g], None)
        if d is not None:
            yield d


def wiki_excerpt(rng, body: str, n: int = 2600) -> str:
    """冒頭 1,000 文字と、その後ろのどこか 1,600 文字(長い記事の設定や登場人物の節も拾うため)"""
    if len(body) <= n:
        return body
    head = body[:1000]
    i = rng.randrange(1000, len(body) - 1600) if len(body) > 2600 else 1000
    j = body.find("\n", i)
    i = j + 1 if 0 <= j < i + 300 else i
    return head + "\n…\n" + body[i:i + 1600]


def make_wikiqa(rng, doc):
    g, title, body = doc
    style = rng.choices(WIKI_STYLES, [w for _, w, _ in WIKI_STYLES])[0]
    unsure = rng.random() < 0.2
    turns = rng.choice([4, 6, 6, 8, 10])
    a = dict(group=g, title=title, style=style[0], unsure=unsure, ask=rng.choice(USER_ASKS),
             excerpt=wiki_excerpt(rng, body), max_tokens=1800)
    extra = ("\n- 会話の途中で U が、資料に書かれていないこと(最新の運賃・時刻・営業時間・今後の予定・細かい数字など)を1つ聞く。"
             "A はそれを作り話で埋めず、「そこまでは分からない」「公式サイトで確かめて」のように答える。" if unsure else "")
    prompt = f"""次の資料をもとに、ユーザー(U)と A の一対一のチャットを書いてください。

A の人物像: {style[2]}
U の状況: 「{title}」について{a['ask']}
条件:
- U と A が交互に話し、合わせて {turns} 発言くらい。U から始める。
- A の答えは資料に書かれた事実だけを使う。資料にないことを事実のように言わない。
- 資料を丸写しせず、話し言葉で短めに。一度に全部説明しない。U は気になったことを掘り下げる。{extra}
- 各行を「U: 」か「A: 」で始める。会話だけを出力する。

資料(Wikipedia「{title}」より):
<<<
{a['excerpt']}
>>>"""
    return a, prompt


def parse_wikiqa(text: str, excerpt: str, title: str):
    """U:/A: の行に分ける。英単語は資料か題名に出てくるものなら許す"""
    ok = {w.lower() for w in LATIN_RE.findall(excerpt + title)} | LATIN_OK
    turns = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line[:2] in ("U:", "A:", "U：", "A："):
            turns.append(("user" if line[0] == "U" else "assistant", line[2:].strip()))
        elif turns:
            turns[-1] = (turns[-1][0], turns[-1][1] + "\n" + line)
    if len(turns) < 4 or turns[0][0] != "user" or turns[-1][0] != "assistant":
        raise ValueError("会話が短いか、形が崩れている")
    for _, c in turns:
        bad = [w for w in LATIN_RE.findall(c) if w.lower() not in ok]
        if bad:
            raise ValueError(f"英単語が混ざった: {bad[:3]}")
    return turns


# ---------------------------------------------------------------- 実行

def ask(prompt: str, temp: float, max_tokens: int = 1500) -> str:
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "temperature": temp,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        out = json.loads(r.read())
    c = out["choices"][0]
    if c.get("finish_reason") == "length":
        raise ValueError("長さの上限で切れた")
    return c["message"]["content"].strip()


def web_docs(rng):
    """選別の候補から、会話や語りが多い文章を順に出す"""
    import pyarrow.parquet as pq
    files = sorted(Path(r"E:\jp-chat-1b-web\cand").glob("*.parquet"))
    rng.shuffle(files)
    for f in files:
        t = pq.read_table(f, columns=["id", "url", "text", "quality", "narrative", "chars"]).to_pylist()
        rng.shuffle(t)
        for d in t:
            if d["quality"] >= 3.2 and d["narrative"] >= 2.5 and 400 <= d["chars"] <= 4000:
                yield d


def run(task: str, n: int, workers: int, seed: int):
    rng = random.Random(seed)
    out_dir = OUT / task
    out_dir.mkdir(parents=True, exist_ok=True)
    f = (out_dir / f"{time.strftime('%Y%m%d-%H%M%S')}-s{seed}.jsonl").open("a", encoding="utf-8")
    lock = threading.Lock()
    stats = dict(ok=0, fail=0, chars=0)
    t0 = time.time()
    docs = web_docs(rng) if task == "web2dia" else wiki_docs(rng) if task == "wikiqa" else None

    def jobs():
        for _ in range(n):
            if task == "chat":
                yield make_chat(rng)
            elif task == "scene":
                yield make_scene(rng)
            elif task == "pchat":
                yield make_pchat(rng)
            elif task == "wikiqa":
                yield make_wikiqa(rng, next(docs))
            else:
                yield make_web2dia(rng, next(docs))

    def work(job):
        attrs, prompt = job
        try:
            temp = {"web2dia": 1.0, "wikiqa": 0.8}.get(task, 1.2)  # 知識の会話は事実を崩さないよう低め
            text = ask(prompt, temp=temp, max_tokens=attrs.get("max_tokens", 1500))
            if task == "wikiqa":
                turns = parse_wikiqa(text, attrs["excerpt"], attrs["title"])
                text = "\n".join(f"{'U' if r == 'user' else 'A'}: {c}" for r, c in turns)
            if task == "pchat":
                system, turns = parse_pchat(text, attrs["mode"] in ("prompt", "both"))
                attrs = dict(attrs, system=system)
                text = "\n".join(f"{'U' if r == 'user' else 'A'}: {c}" for r, c in turns)
        except Exception:
            with lock:
                stats["fail"] += 1
            return
        with lock:
            f.write(json.dumps(dict(id=uuid.uuid4().hex[:16], task=task, attrs=attrs, text=text),
                               ensure_ascii=False) + "\n")
            f.flush()
            stats["ok"] += 1
            stats["chars"] += len(text)
            if stats["ok"] % 100 == 0:
                dt = time.time() - t0
                print(f"{stats['ok']} 件(失敗 {stats['fail']})  {stats['chars'] / dt:.0f} 文字/秒", flush=True)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(work, jobs()))
    f.close()
    print(f"終了: {stats}", flush=True)


# ---------------------------------------------------------------- pchat の採点と書き出し

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "consistency": {"type": "integer", "minimum": 1, "maximum": 5},
        "quirk": {"type": "string", "enum": ["守れている", "少ない", "多すぎ", "設定なし"]},
        "natural": {"type": "integer", "minimum": 1, "maximum": 5},
        "broken": {"type": "boolean"},
    },
    "required": ["consistency", "quirk", "natural", "broken"],
}


def judge_prompt(r) -> str:
    a = r["attrs"]
    spec = []
    if a["tags"]:
        spec.append("性格・口調のタグ: " + "、".join(TAG_DESC.get(t, t) for t in a["tags"]))
    if a.get("roles"):
        spec.append(f"関係: キャラクターが{a['roles'][0]}、ユーザーが{a['roles'][1]}")
    for k, v in a["quirks"].items():
        spec.append(f"{k}: {v}")
    spec = "\n".join(f"- {x}" for x in spec) or "- 指定なし(気さくで親切な話し相手)"
    return f"""ユーザー(U)と AI のキャラクター(A)の会話を採点してください。

キャラクターの指定:
{spec}

採点の項目:
- consistency: A が指定の性格・口調を最初から最後まで保っているか(1〜5)
- quirk: 一人称・語尾・口癖・呼び方の指定がある場合、A がそれを自然な頻度で使っているか。
  「守れている」「少ない」(ほとんど使っていない)「多すぎ」(毎文に入れて不自然)。指定がなければ「設定なし」
- natural: 日本語として、チャットの会話として自然か(1〜5)
- broken: 話の破綻、U と A の取り違え、意味の通らない文があれば true

会話:
<<<
{r['text']}
>>>"""


WIKI_JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "faithful": {"type": "boolean"},
        "unsure_ok": {"type": "boolean"},
        "natural": {"type": "integer", "minimum": 1, "maximum": 5},
        "broken": {"type": "boolean"},
    },
    "required": ["faithful", "unsure_ok", "natural", "broken"],
}


def wiki_judge_prompt(r) -> str:
    a = r["attrs"]
    return f"""資料と、それをもとに書いたユーザー(U)と A の会話があります。採点してください。

- faithful: A の言った事実がすべて資料に書かれているか。資料にない数字・固有名詞・出来事を A が事実として言っていたら false
- unsure_ok: 資料にないことを U が聞いたとき、A が作り話をせず「分からない」と答えているか。そういう質問がなければ true
- natural: 日本語として、チャットの会話として自然か(1〜5)
- broken: 話の破綻、U と A の取り違え、資料の丸写しの長文があれば true

資料(Wikipedia「{a['title']}」より):
<<<
{a['excerpt']}
>>>

会話:
<<<
{r['text']}
>>>"""


def wiki_keep(j, r=None) -> bool:
    return j["faithful"] and j["unsure_ok"] and j["natural"] >= 4 and not j["broken"]


def ask_json(prompt: str, schema: dict) -> dict:
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": 200, "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {"type": "json_schema", "json_schema": {"name": "r", "schema": schema}}}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(json.loads(r.read())["choices"][0]["message"]["content"])


def judge(task: str, workers: int):
    """data/synth/<task>/*.jsonl のまだ採点していない行を採点し、data/synth/<task>_judge/judge.jsonl に足す"""
    jdir = OUT / f"{task}_judge"
    jdir.mkdir(parents=True, exist_ok=True)
    jf = jdir / "judge.jsonl"
    done = {json.loads(l)["id"] for l in jf.open(encoding="utf-8")} if jf.exists() else set()
    rows = [json.loads(l) for fp in sorted((OUT / task).glob("*.jsonl")) for l in fp.open(encoding="utf-8")]
    rows = [r for r in rows if "id" in r and r["id"] not in done]
    lock = threading.Lock()
    out = jf.open("a", encoding="utf-8")
    cnt = [0]

    def work(r):
        try:
            if task == "wikiqa":
                j = ask_json(wiki_judge_prompt(r), WIKI_JUDGE_SCHEMA)
            else:
                j = ask_json(judge_prompt(r), JUDGE_SCHEMA)
        except Exception:
            return
        with lock:
            out.write(json.dumps(dict(id=r["id"], **j), ensure_ascii=False) + "\n")
            out.flush()
            cnt[0] += 1
            if cnt[0] % 200 == 0:
                print(f"採点 {cnt[0]} / {len(rows)}", flush=True)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(work, rows))
    out.close()
    print(f"採点 {cnt[0]} 件", flush=True)


def ending_rate(r) -> float | None:
    """語尾・口癖の指定があれば、キャラクターの発言のうちそれを含む割合(Gemma の採点は甘いので規則で数える)"""
    e = r["attrs"]["quirks"].get("語尾・口癖")
    if not e:
        return None
    core = e.lstrip("〜~")
    a_lines = [l for l in r["text"].split("\n") if l.startswith("A: ")]
    return sum(core in l for l in a_lines) / max(1, len(a_lines))


def keep(j, r=None) -> bool:
    ok = (j["consistency"] >= 4 and j["natural"] >= 4 and not j["broken"]
          and j["quirk"] in ("守れている", "設定なし"))
    if ok and r is not None:
        rate = ending_rate(r)
        ok = rate is None or 0.15 <= rate <= 0.9
        ok = ok and not any(w.lower() not in LATIN_OK for w in LATIN_RE.findall(r["text"]))
    return ok


def export_pchat():
    """採点で残ったものを data/text/synth-pchat へ。形:
    <s><|system|>(キャラクタータグ)(設定文)</s><|user|>…</s><|assistant|>…</s>…</s>
    同じ人の続けての発言は改行でつなぐ。mode が none なら system なし"""
    from prep_text import clean, write
    from tokenizer_jpchat import CHAR_TAGS
    jf = OUT / "pchat_judge" / "judge.jsonl"
    js = {j["id"]: j for j in map(json.loads, jf.open(encoding="utf-8"))} if jf.exists() else {}
    rows = [json.loads(l) for fp in sorted((OUT / "pchat").glob("*.jsonl")) for l in fp.open(encoding="utf-8")]
    stat = dict(all=len(rows), unjudged=0, dropped=0, kept=0)

    def docs():
        for r in rows:
            j = js.get(r.get("id"))
            if j is None:
                stat["unjudged"] += 1
                continue
            if not keep(j, r):
                stat["dropped"] += 1
                continue
            a = r["attrs"]
            sys_part = ""
            if a["mode"] in ("tags", "both"):
                sys_part += "".join(f"<|char_{CHAR_TAGS[t]}|>" for t in a["tags"])
            if a["mode"] in ("prompt", "both"):
                sys_part += clean(a["system"])
            turns = []
            for line in r["text"].split("\n"):
                role = "user" if line.startswith("U: ") else "assistant" if line.startswith("A: ") else None
                if role is None and turns:
                    turns[-1][1].append(line)
                elif role:
                    if turns and turns[-1][0] == role:
                        turns[-1][1].append(line[3:])
                    else:
                        turns.append((role, [line[3:]]))
            body = "".join(f"<|{role}|>{clean(chr(10).join(ls))}</s>" for role, ls in turns)
            stat["kept"] += 1
            yield (f"<|system|>{sys_part}</s>" if sys_part else "") + body

    write("synth-pchat", docs())
    print(stat)


def export_wikiqa():
    """採点で残ったものを data/text/synth-wikiqa へ。assistant は <|mode_assistant|> 付き、friend はシステムなし"""
    from prep_text import clean, write
    jf = OUT / "wikiqa_judge" / "judge.jsonl"
    js = {j["id"]: j for j in map(json.loads, jf.open(encoding="utf-8"))} if jf.exists() else {}
    rows = [json.loads(l) for fp in sorted((OUT / "wikiqa").glob("*.jsonl")) for l in fp.open(encoding="utf-8")]
    stat = dict(all=len(rows), unjudged=0, dropped=0, kept=0)

    def docs():
        for r in rows:
            j = js.get(r.get("id"))
            if j is None:
                stat["unjudged"] += 1
                continue
            if not wiki_keep(j, r):
                stat["dropped"] += 1
                continue
            turns = []
            for line in r["text"].split("\n"):
                role = "user" if line.startswith("U: ") else "assistant" if line.startswith("A: ") else None
                if role:
                    turns.append([role, [line[3:]]])
                elif turns:
                    turns[-1][1].append(line)
            body = "".join(f"<|{role}|>{clean(chr(10).join(ls))}</s>" for role, ls in turns)
            stat["kept"] += 1
            yield ("<|system|><|mode_assistant|></s>" if r["attrs"]["style"] == "assistant" else "") + body

    write("synth-wikiqa", docs())
    print(stat)


def show(task: str, k: int = 3):
    files = sorted((OUT / task).glob("*.jsonl"))
    rows = [json.loads(l) for fp in files for l in fp.open(encoding="utf-8")]
    for r in random.Random(0).sample(rows, min(k, len(rows))):
        print("属性:", json.dumps({k: v for k, v in r["attrs"].items() if k != "system"}, ensure_ascii=False))
        if r["attrs"].get("system"):
            print("【設定】", r["attrs"]["system"])
        print(r["text"][:1200])
        print("-" * 60)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["server", "run", "show", "judge", "export"])
    p.add_argument("--task", default="chat", choices=["chat", "scene", "web2dia", "pchat", "wikiqa"])
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--workers", type=int, default=PARALLEL)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--parallel", type=int, default=PARALLEL, help="server: 並列数(学習と同時に動かすときは減らす)")
    p.add_argument("--ctx-per-slot", type=int, default=CTX_PER_SLOT)
    a = p.parse_args()
    if a.cmd == "server":
        server(a.parallel, a.ctx_per_slot)
    elif a.cmd == "run":
        run(a.task, a.n, a.workers, a.seed)
    elif a.cmd == "judge":
        judge(a.task, a.workers)
    elif a.cmd == "export":
        export_wikiqa() if a.task == "wikiqa" else export_pchat()
    else:
        show(a.task)
