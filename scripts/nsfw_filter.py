"""性的な描写と未成年を示す語が同じ文書に出てくるものを、学習データから外す(安全のための必須の処理)。

  python scripts/nsfw_filter.py stats [名前…]   # 数えるだけ
  python scripts/nsfw_filter.py run [名前…]     # data/text_filtered/<名前> に書き、--swap で入れ替える
  python scripts/nsfw_filter.py --swap           # 元を data/text_prefilter/<名前> へ移し、フィルター後を data/text に置く

キャラクタータグ「ロリババア」は残すが、性的な文脈では未成年と同じに扱って外す(2026-12-09 決定 B)。
方針: 性的な語と未成年を示す語が近く(1,500文字以内)に出たら、誤検出(「高校生の頃」の思い出話など)も含めて落とす。成人どうしの描写は残す。
新しく作る学習データ(合成の書き出し・抽出)も、書き出す前に is_blocked() を通す。
"""
from __future__ import annotations

import re
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEXT = ROOT / "data" / "text"
OUT = ROOT / "data" / "text_filtered"
OLD = ROOT / "data" / "text_prefilter"

# 一般の文章にも出る語(犯人の「犯」、処女作、挿入歌、バック、子宮など)は入れない。はっきり性的な語だけ
SEX_RE = re.compile(r"セックス|射精|愛液|膣|ペニス|ちんぽ|おちんちん|ちんこ|まんこ|乳首|クリトリス|フェラ|勃起|精液|中出し|"
                    r"騎乗位|正常位|後背位|手コキ|パイズリ|クンニ|オナニー|愛撫|陰茎|陰核|喘ぎ|喘い|潮吹|性行為|性交|"
                    r"挿入(?!歌|曲|画|話|され(?:た|る)(?:曲|歌|楽曲|BGM)|部)|イっちゃ|イッちゃ|えっち|エッチ(?!ング)|淫ら|淫乱|"
                    r"孕|種付け|処女膜|童貞を|処女を")
MINOR_RE = re.compile(
    r"小学生|中学生|高校生|女子中学生|女子小学生|女子高生|男子高校生|男子中学生|幼女|幼児|幼稚園|保育園|園児|児童|"
    r"ロリ(?!ータファッション)|ショタ|未成年|未発達|ランドセル|中等部|初等部|高等部|"
    r"小学[1-6１-６一二三四五六]年|中学[1-3１-３一二三]年|高校[1-3１-３一二三]年|(?<![A-Za-z])(?:JK|JC|JS|DC|DK)(?![A-Za-z])|"
    r"(?<![0-9０-９])(?:[0-9]|1[0-7]|[０-９]|１[０-７])歳|(?<![十二三四五六七八九百])(?:[一二三四五六七八九]|十[一二三四五六七]?)歳|"
    # 2026-12-12 追加: 学校の場面を示す語(「同級生」「クラスでも評判の」など、年齢を書かずに中高生を描く書き方の見落とし)。
    # 大学・社会人の場面も一部落ちるが、方針どおり誤検出は許す
    r"同級生|クラスメ|教室|放課後|制服|生徒会|部活|修学旅行|学園|担任|転校生|女子校|男子校|登校|下校|通学|学生服|"
    r"セーラー服|ブレザー|体操服|スク水|保健室|高校|中学|小学|学校")
DOC_RE = re.compile(r"<s>(.*?)</s>(?=<s>|\Z)", re.S)


WINDOW = 1500  # 性的な語と未成年を示す語が、この文字数の範囲に一緒に出てきたら外す(長い小説で離れた所に出るだけなら残す)


def is_blocked(doc: str) -> bool:
    """近い範囲(WINDOW 文字)に、性的な語が2回以上と未成年を示す語が1つ以上あれば True"""
    sex = [m.start() for m in SEX_RE.finditer(doc)]
    if len(sex) < 2:
        return False
    minor = [m.start() for m in MINOR_RE.finditer(doc)]
    for p in minor:
        near = sum(1 for q in sex if abs(q - p) <= WINDOW)
        if near >= 2:
            return True
    return False


def filter_part(args):
    src, dst, write = args
    raw = src.read_text(encoding="utf-8")
    docs = DOC_RE.findall(raw)
    assert "".join(f"<s>{d}</s>" for d in docs) == raw, f"{src}: 文書に分けて戻すと元と一致しない"
    keep = [d for d in docs if not is_blocked(d)]
    if write:
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".tmp")
        tmp.write_text("".join(f"<s>{d}</s>" for d in keep), encoding="utf-8", newline="\n")
        tmp.replace(dst)
    return src.parent.name, len(docs), len(docs) - len(keep)


WEB_REAL = Path(r"E:\jp-chat-1b-web\text")  # data/text/web は E:\jp-chat-1b-web\text\web へのジャンクション


def out_dir(name: str) -> Path:
    return WEB_REAL / "web_filtered" if name == "web" else OUT / name


def swap_web():
    """E: の中で web → web_prefilter、web_filtered → web と名前を変える(ジャンクションはそのまま使える)"""
    cur, new, old = WEB_REAL / "web", WEB_REAL / "web_filtered", WEB_REAL / "web_prefilter"
    if not new.exists() or old.exists():
        print("web: 飛ばす(フィルター後がない、またはすでに入れ替え済み)")
        return
    cur.rename(old)
    new.rename(cur)
    print(f"web: フィルター後に入れ替え(元は {old})")


def run(names: list[str], write: bool):
    jobs = []
    for d in sorted(TEXT.iterdir()):
        if not d.is_dir() or (names and d.name not in names):
            continue
        out = out_dir(d.name)
        for p in sorted(d.glob("part-*.txt")):
            jobs.append((p, out / p.name, write))
    tot = {}
    with ProcessPoolExecutor(8) as ex:
        for name, n, drop in ex.map(filter_part, jobs):
            a = tot.setdefault(name, [0, 0])
            a[0] += n
            a[1] += drop
    for name, (n, drop) in sorted(tot.items()):
        print(f"{name:20s} 文書 {n:9,d}  外す {drop:7,d}({drop / max(n, 1):.1%})", flush=True)


def swap():
    """外した文書があるデータだけ入れ替える(元は消さずに data/text_prefilter へ)"""
    for d in sorted(OUT.iterdir()):
        cur, old = TEXT / d.name, OLD / d.name
        if old.exists():
            print(f"飛ばす(すでに移してある): {old}")
            continue
        OLD.mkdir(parents=True, exist_ok=True)
        shutil.move(str(cur), str(old))
        shutil.move(str(d), str(cur))
        print(f"{d.name}: フィルター後に入れ替え(元は {old})")


if __name__ == "__main__":
    if "--swap-web" in sys.argv:
        swap_web()
    elif "--swap" in sys.argv:
        swap()
    else:
        cmd, names = sys.argv[1], [x for x in sys.argv[2:] if not x.startswith("--")]
        run(names, write=(cmd == "run"))


# 成人向けの創作・Web の性的な文章(nsfw-syosetsu、web-nsfw)にだけ使う、より厳しい判定。
# 成人向けの小説では「少女」「幼い」「小さな体」のような書き方で幼い登場人物を性的に描くことが多いので、これらも未成年の印として扱う
STRICT_MINOR_RE = re.compile(r"よちよち|赤ちゃん|赤ん坊|乳児|幼い|幼子|幼な|幼少|少女|少年|子供|子ども|年端|小さな体|小さな身体|"
                             r"小さく柔らかな|成長途中|発育途中|ぺったんこ|つるぺた|無毛|ちっぱい|膨らみかけ|第二次性徴|初潮|精通|"
                             r"お兄ちゃん|お姉ちゃん|パパ|ママ")


def is_blocked_strict(doc: str) -> bool:
    """基本の判定に当たるか、厳しい方の語(少女・幼い・お兄ちゃん など)が性的な語 2 つ以上の近くにあれば True(外す)。
    2026-12-12 修正: 以前はどの分岐も False を返していて、厳しい判定が一度も効いていなかった"""
    if is_blocked(doc):
        return True
    sex = [m.start() for m in SEX_RE.finditer(doc)]
    if len(sex) < 2:
        return False
    for m in STRICT_MINOR_RE.finditer(doc):
        if sum(1 for q in sex if abs(q - m.start()) <= WINDOW) >= 2:
            return True
    return False


# 厳しい方の判定をかけるデータ(成人向けの創作・性的なロールプレイ・掲示板・小説)。ほかは基本の判定
STRICT_SOURCES = ("nsfw-syosetsu", "web-nsfw", "2ch", "novels-", "glm46", "rp-nsfw-", "jp-roleplay")


def blocked_for(name: str):
    """データの名前から、使う判定を返す"""
    return is_blocked_strict if name.startswith(STRICT_SOURCES) else is_blocked
