"""日本語版 Wikipedia(wikimedia/wikipedia 20231101.ja、CC BY-SA 4.0)から、日本の交通と建物の記事を選ぶ。

  python scripts/wiki_select.py stats              # 種類ごとの件数・文字数
  python scripts/wiki_select.py sample 種類 [件数] # 例を見る
  python scripts/wiki_select.py export [transport|culture|pop]  # data/text/wiki-<group>(-top) へ

記事の冒頭1文(最初の「。」まで)は「〇〇駅は、東京都…にある、東日本旅客鉄道の駅である。」のような
決まった形なので、その文末で種類を決める。日本のものだけにするため、冒頭 400 文字に都道府県名か「日本」を含むものに絞る。
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pyarrow.parquet as pq

RAW = Path(r"E:\jp-chat-1b-wiki\raw\20231101.ja")
OUT = Path(r"E:\jp-chat-1b-wiki")

PREFS = ("北海道 青森 岩手 宮城 秋田 山形 福島 茨城 栃木 群馬 埼玉 千葉 東京 神奈川 新潟 富山 石川 福井 山梨 長野 岐阜 静岡 "
         "愛知 三重 滋賀 京都 大阪 兵庫 奈良 和歌山 鳥取 島根 岡山 広島 山口 徳島 香川 愛媛 高知 福岡 佐賀 長崎 熊本 大分 "
         "宮崎 鹿児島 沖縄 日本").split()
JP_RE = re.compile("|".join(PREFS))

# 順番に試し、最初に当たった種類にする(駅を路線より先に)
KINDS = [
    ("station", r"(駅|停留場|停留所|信号場|操車場|バスターミナル|バスタ\S*)(である|。|$)"),
    ("line", r"(路線|鉄道線|軌道線|新幹線|本線|支線|地下鉄|モノレール|ケーブルカー|索道|ロープウェイ|新交通システム)(の一つ|のひとつ)?(である|。|$)"),
    ("rail_company", r"(鉄道事業者|鉄道会社|旅客鉄道|貨物鉄道|交通局|軌道事業者)"),
    ("bus", r"(バス事業者|バス会社|公営バス|路線バス|高速バス|コミュニティバス|夜行バス|バス路線|乗合バス)"),
    ("train", r"(電車|気動車|機関車|客車|貨車|車両|列車|特急|急行|快速|寝台)(の\S{0,6})?(である|。|$)"),
    ("road", r"(高速道路|自動車道|一般国道|国道|都道|府道|県道|道路|インターチェンジ|ジャンクション|サービスエリア|パーキングエリア|道の駅|トンネル|橋)(である|。|$)"),
    ("airport_port", r"(空港|飛行場|ヘリポート|港湾|港|フェリー|航路)(である|。|$)"),
    ("building", r"(超高層ビル|高層ビル|ビルディング|ビル|建築物|建造物|電波塔|タワー|展望台|複合施設|商業施設|ショッピングセンター|"
                 r"百貨店|ホテル|庁舎|城|城跡|寺院|寺|神社|大社|教会|スタジアム|球場|競技場|体育館|アリーナ|ドーム|劇場|ホール|"
                 r"美術館|博物館|記念館|水族館|動物園|図書館|公園|庭園|遊園地|テーマパーク|ダム|灯台|宮殿|御所|離宮)(である|。|$)"),
]
# 日本文化(交通・建物に当たらなかった記事を、この順で試す)。scripts/wiki_select.py export culture で wiki-culture(-top) へ
CULTURE_KINDS = [
    ("festival", r"(祭り|祭|祭礼|例大祭|神事|行事|年中行事|盆踊り|花火大会|節句|縁日)(である|。|$)"),
    ("food", r"(料理|郷土料理|家庭料理|菓子|和菓子|駄菓子|銘菓|漬物|麺|麺類|丼|丼物|鍋料理|日本酒|焼酎|酒|清酒|食品|加工食品|調味料|"
             r"名物|特産品|ご当地グルメ|ラーメン|そば|うどん|寿司|弁当|駅弁|飲料|茶|和食)(である|。|$)"),
    ("craft", r"(工芸|工芸品|伝統工芸|伝統的工芸品|陶器|磁器|陶磁器|焼き物|漆器|織物|染物|染織|人形|郷土玩具|和紙|刃物|鋳物|硝子)(である|。|$)"),
    ("arts", r"(芸能|伝統芸能|民俗芸能|郷土芸能|能|狂言|歌舞伎|文楽|人形浄瑠璃|落語|講談|浪曲|民謡|舞踊|踊り|神楽|雅楽|囃子|"
             r"茶道|華道|書道|香道|武道|武術|流派)(である|。|$)"),
    ("custom", r"(風習|慣習|習俗|習慣|風俗|民俗|俗信|迷信|伝承|伝説|民話|昔話|妖怪|怪異|縁起物|作法|しきたり|風物詩|季語|"
               r"着物|和服|装束|履物|髪型|遊び|伝統遊び|ことわざ|慣用句)(である|。|$)"),
    ("dialect", r"(方言|日本語の方言)(である|。|$)"),
    ("pop", r"(漫画|漫画作品|アニメ|アニメ作品|テレビアニメ|アニメーション映画|アニメ映画|ゲーム|ゲームソフト|コンピュータゲーム|"
            r"ゲームシリーズ|ライトノベル|特撮|特撮テレビドラマ|テレビドラマ|メディアミックス作品|作品|シリーズ|キャラクター|登場人物|"
            r"アイドルグループ|ボーカロイド|VTuber|バーチャルYouTuber)(である|。|$)"),
    ("place", r"(温泉|温泉地|温泉街|観光地|景勝地|名勝|宿場町|門前町|城下町|港町|商店街|繁華街|歓楽街|横丁|市場|朝市)(である|。|$)"),
]
END = r"(（[^）]*）|\([^)]*\))?(の一つ|のひとつ|の一種)?(である|であった|。|$)"  # 括弧の注記を挟んでもよい
KIND_RE = [(k, re.compile(p.replace("(である|。|$)", END))) for k, p in KINDS + CULTURE_KINDS]
# 述語の種類に当たらなくても、日本の伝統として説明されている記事は文化に入れる
TRAD_RE = re.compile(r"日本の伝統|日本古来|日本独自の|日本固有の|日本特有の|日本で古くから|日本の民俗|日本の年中行事|日本の郷土")
GROUP = {k: "transport" for k, _ in KINDS} | {k: "culture" for k, _ in CULTURE_KINDS} | {"trad": "culture", "pop": "pop"}
SKIP_TITLE = re.compile(r"一覧|曖昧さ回避|の歴史$")
# 作品の設定が詳しく書かれた一覧(登場人物・用語など)は「一覧」でも残す
KEEP_LIST = re.compile(r"(登場人物|キャラクター|用語|設定|ポケモン|モビルスーツ|艦娘|ウマ娘)")
# 冒頭1文のどこかに作品の媒体が出てきたら、文末の形にかかわらずポップカルチャーとする(人物・会社は除く)
POP_ANY = re.compile(r"漫画|マンガ|同人|アニメ|ゲーム|RPG|ライトノベル|特撮|ボーカロイド|VOCALOID|VTuber|メディアミックス|登場する|架空の")
NOT_POP = re.compile(r"(漫画家|声優|俳優|女優|歌手|作家|小説家|脚本家|アニメーター|演出家|監督|プロデューサー|作曲家|イラストレーター|"
                     r"デザイナー|ディレクター|グラフィッカー|原画家|クリエイター|タレント|会社|企業|スタジオ|出版社|レーベル|団体|雑誌|放送局|番組|賞)(の一人|のひとり)?(である|。|$)")


def first_sentence(text: str) -> str:
    head = text.split("\n", 1)[0]
    i = head.find("。")
    return head[: i + 1] if i >= 0 else head


def kind_of(title: str, text: str) -> str | None:
    if SKIP_TITLE.search(title) and not KEEP_LIST.search(title):
        return None
    s = first_sentence(text)
    # ポップカルチャーは冒頭に「日本」や都道府県が出てこないことが多い(『ポケットモンスター』『ウマ娘』など)ので、日本の絞り込みをしない
    jp = JP_RE.search(text[:400])
    # 「〜は、」より後ろ(述語の側)で判定する
    pred = s.split("は、", 1)[1] if "は、" in s else s
    for k, r in KIND_RE:
        if r.search(pred):
            return k if jp or k == "pop" else None
    if POP_ANY.search(s) and not NOT_POP.search(pred):
        return "pop"
    if not jp:
        return None
    if TRAD_RE.search(s):
        return "trad"
    return None


def scan():
    for f in sorted(RAW.glob("*.parquet")):
        pf = pq.ParquetFile(f)
        for b in pf.iter_batches(batch_size=4096, columns=["title", "text"]):
            for r in b.to_pylist():
                k = kind_of(r["title"], r["text"])
                if k:
                    yield k, r["title"], r["text"]


def stats():
    import collections
    n, c, lens = collections.Counter(), collections.Counter(), collections.defaultdict(list)
    total = 0
    for k, t, x in scan():
        n[k] += 1
        c[k] += len(x)
        lens[k].append((len(x), t))
        total += len(x)
    print(f"{'種類':14s} {'件数':>8s} {'文字':>9s}  長い順の例")
    for k in [k for k, _ in KINDS + CULTURE_KINDS] + ["trad"]:
        top = ", ".join(t for _, t in sorted(lens[k], reverse=True)[:6])
        print(f"{k:14s} {n[k]:8,d} {c[k] / 1e6:8.1f}M  {top}")
    print(f"{'合計':14s} {sum(n.values()):8,d} {total / 1e6:8.1f}M(約{total / 2.2 / 1e6:.0f}M トークン)")


def sample(kind: str, k: int = 10):
    import random
    rs = [(t, x) for kk, t, x in scan() if kk == kind]
    random.seed(0)
    for t, x in random.sample(rs, min(k, len(rs))):
        print(f"■ {t}({len(x):,}文字)\n  {first_sentence(x)[:200]}\n")


def export(group: str = "transport", top_frac: float = 0.2):
    """data/text/wiki-transport(全部)と data/text/wiki-transport-top(種類ごとに長さで上位 top_frac)に書き出す。
    記事は「【題名】\n本文」の形。主要なものは配合の倍率で多めに繰り返す"""
    import collections
    sys.path.insert(0, str(Path(__file__).parent))
    from prep_text import clean, write
    by_kind = collections.defaultdict(list)
    for k, t, x in scan():
        if GROUP[k] != group:
            continue
        body = clean(re.sub(r"\n{3,}", "\n\n", x))
        if len(body) >= 150:
            by_kind[k].append((t, body))
    top, rest = [], []
    for k, rs in by_kind.items():
        rs.sort(key=lambda r: -len(r[1]))
        n = max(1, int(len(rs) * top_frac))
        top += rs[:n]
        rest += rs[n:]
        print(f"{k:14s} 主要 {n:6,d}(例: {', '.join(t for t, _ in rs[:3])})  その他 {len(rs) - n:6,d}")
    import random
    random.Random(0).shuffle(top)
    random.Random(1).shuffle(rest)
    write(f"wiki-{group}-top", (f"【{t}】\n{b}" for t, b in top))
    write(f"wiki-{group}", (f"【{t}】\n{b}" for t, b in rest))


if __name__ == "__main__":
    if sys.argv[1] == "stats":
        stats()
    elif sys.argv[1] == "export":
        export(sys.argv[2] if len(sys.argv) > 2 else "transport")
    elif sys.argv[1] == "sample":
        sample(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 10)
