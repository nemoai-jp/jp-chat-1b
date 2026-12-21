"""蒸留の先生(Sarashina2.2)が、私たちのトークン列をそのまま読めるかを確かめる。

  python scripts/teacher_check.py [0.5b|1b] [データ名 ...]

学習データ(data/tokenized/<名前>/*.bin)の文書を、
  (a) 私たちの分割のまま(llama.cpp の plamo2 と同じ計算。特殊トークンは先生が知らないので外す)
  (b) 文字に戻して元の SentencePiece で分割し直したもの
の2通りで先生に読ませ、1文字あたりの損失を比べる。差が小さければ、そのまま蒸留に使える。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch

ROOT = Path(__file__).resolve().parent.parent
TEACHER_VOCAB = 102_400


def docs_from(name, n=40, max_tok=1024):
    f = sorted((ROOT / "data" / "tokenized" / name).glob("*.bin"))[0]
    ids = np.fromfile(f, dtype=np.uint32, count=4_000_000)
    starts = np.flatnonzero(ids == 1)
    out = []
    for s, e in zip(starts[:-1], starts[1:]):
        d = ids[s + 1:e]
        d = d[d < TEACHER_VOCAB]  # 文体タグなどの特殊トークンを外す
        if len(d) >= 64:
            out.append(d[:max_tok].tolist())
        if len(out) >= n:
            break
    return out


def main(size="0.5b", *names):
    from transformers import AutoModelForCausalLM
    names = names or ("web", "aozora", "nsfw-syosetsu", "rpd-filtered", "asst-magpie")
    tdir = ROOT / "models" / f"sarashina2.2-{size}"
    sp = spm.SentencePieceProcessor(model_file=str(tdir / "tokenizer.model"))
    model = AutoModelForCausalLM.from_pretrained(tdir, torch_dtype=torch.bfloat16).cuda().eval()

    def loss(ids):
        x = torch.tensor([[1] + ids], device="cuda")
        lo = model(x).logits.float()
        return torch.nn.functional.cross_entropy(lo[0, :-1], x[0, 1:], reduction="sum").item()

    print(f"先生 sarashina2.2-{size}")
    with torch.no_grad():
        for name in names:
            same = 0
            acc = dict(ours=[0.0, 0], sp=[0.0, 0])
            chars = 0
            for d in docs_from(name):
                text = sp.decode(d)
                re = sp.encode(text)
                same += re == d
                chars += len(text)
                for k, ids in (("ours", d), ("sp", re)):
                    acc[k][0] += loss(ids)
                    acc[k][1] += len(ids)
            o, s = acc["ours"], acc["sp"]
            print(f"  {name:15s} 分割一致 {same:2d}/40  1文字あたり 私たち {o[0]/chars:.3f} / SP {s[0]/chars:.3f}"
                  f"  1トークンあたり 私たち {o[0]/o[1]:.3f}  トークン数 {o[1]:,} / {s[1]:,}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
