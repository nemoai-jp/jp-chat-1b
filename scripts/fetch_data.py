"""コーパスの取得。data/raw/<名前>/ に Hugging Face のデータセットをそのまま落とす。

  python scripts/fetch_data.py            # SOURCES の全部(取得済みは飛ばす)
  python scripts/fetch_data.py aozora     # 名前の一部で絞る

ライセンスと用途は data/SOURCES.md に書く。ここには「取ってよいと決めたもの」だけを入れる。
"""
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"

# (保存名, リポジトリ, 取得するファイルの絞り込み)
SOURCES = [
    # 小説・セリフ
    ("aozorabunko-clean", "globis-university/aozorabunko-clean", None),
    ("aozorabunko-chats", "globis-university/aozorabunko-chats", None),
    ("multiturn-conv-from-aozora", "kanhatakeyama/multiturn-conv-from-aozora-bunko", None),
    # ロールプレイ(人間)
    ("jp-roleplay", "OmniAICreator/Japanese-Roleplay", None),
    ("jp-roleplay-dialogues", "OmniAICreator/Japanese-Roleplay-Dialogues", None),
    ("bluemoon-ja-aratako", "Aratako/Bluemoon_Top50MB_Sorted_Fixed_ja", None),
    ("bluemoon-ja-joujiboi", "joujiboi/bluemoon-fandom-1-1-rp-jp-translated-v2", None),
    # ロールプレイ(合成、MIT / Apache)
    ("rp-sfw-dsv3", "Aratako/Synthetic-Japanese-Roleplay-SFW-DeepSeek-V3-0324-20k", None),
    ("rp-nsfw-dsv3", "Aratako/Synthetic-Japanese-Roleplay-NSFW-DeepSeek-V3-0324-20k", None),
    ("rp-sfw-dsr1", "Aratako/Synthetic-Japanese-Roleplay-SFW-DeepSeek-R1-0528-10k", None),
    ("rp-nsfw-dsr1", "Aratako/Synthetic-Japanese-Roleplay-NSFW-DeepSeek-R1-0528-10k", None),
    ("rp-10turns-nemotron", "Aratako/Synthetic-JP-10-Turns-Roleplay-Dialogues-Nemotron-4-1k", None),
    # 創作(合成)
    ("nsfw-writing-glm46", "EeeLM/Japanese-NSFW-CreativeWriting-GLM4.6", None),
    ("nsfw-writing-glm46-v2", "EeeLM/Japanese-NSFW-CreativeWriting-GLM4.6-v2", None),
    # アシスタント(<|mode_assistant|> で区別する。最後の25%と SFT で使う)
    ("llmjp-oasst2-ja", "llm-jp/oasst2-33k-ja", None),
    ("llmjp-oasst1-ja", "llm-jp/oasst1-21k-ja", None),
    ("llmjp-magpie", "llm-jp/magpie-sft-v1.0", None),
    ("llmjp-instructions", "llm-jp/llm-jp-instructions", None),
    ("llmjp-instructions-jculture", "llm-jp/llm-jp-instructions-jculture", None),
    ("llmjp-sft41", "llm-jp/llm-jp-4.1-thinking-sft-data",
     ["*multiturn_calm3*/reasoning_low*", "*nemotron_agentic_mix_v0.1.1_ja*/reasoning_low*", "README.md"]),
    # 成人向けの Web 小説(人が書いたもの。著作権法30条の4で学習に使う。2026-12-09 ユーザー判断)
    ("nsfw-syosetsu", "Elizezen/japanese-nsfw-syosetsu-dataset", None),
    # 要約(Apache-2.0。fineweb-2-edu-japanese を Qwen3-30B-A3B と gpt-oss-120b で要約)。31ファイル中の3ファイル
    ("summ-fw2edu", "hachi-intelligence/JapaneseSummarization-FW2EduJa-Distill",
     ["data/train-0000[0-2]-of-00031.parquet", "data/train-000{15,25,30}-of-00031.parquet", "README.md"]),
    # 評価用(学習には使わない)。日本の文化・常識の知識
    ("eval-jamcqa-v2", "sbintuitions/JamC-QA-V2", None),
    ("eval-jcommonsenseqa", "sbintuitions/JCommonsenseQA", None),
    ("eval-yokaieval", "cyberagent/YokaiEval", None),
    # Web(あとで分類器で会話・語り口の文だけに絞る)。まず3シャード
    ("fineweb2-jpn", "HuggingFaceFW/fineweb-2",
     ["data/jpn_Jpan/train/000_00000.parquet", "data/jpn_Jpan/train/000_00001.parquet",
      "data/jpn_Jpan/train/000_00002.parquet", "README.md"]),
]


def main(filters):
    for name, repo, allow in SOURCES:
        if filters and not any(f in name for f in filters):
            continue
        out = RAW / name
        print(f"== {name}  ({repo})", flush=True)
        snapshot_download(repo, repo_type="dataset", local_dir=out, allow_patterns=allow)
        size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file() and ".cache" not in p.parts)
        print(f"   {size / 1e6:,.0f} MB", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
