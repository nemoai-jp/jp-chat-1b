"""web_select.vectorizer()(scikit-learn の HashingVectorizer、文字 1〜3-gram、2**21 次元、符号なし、l2 正規化)
と同じ行列を、numba で速く作る(2026-12-11)。採点の前処理が全体の 9 割を占めていたため。

scikit-learn と同じ手順:
  1. 小文字にする(lowercase=True)
  2. 2 文字以上続く空白を 1 つの空白にする(_white_spaces = \\s\\s+)
  3. 1〜3 文字の n-gram を UTF-8 にして MurmurHash3(x86 32bit、種 0)、符号付き 32bit の絶対値 % 2**21
  4. 数えて l2 正規化(float64)
python scripts/fast_hashvec.py <parquet>   # scikit-learn と一致するか・速さを確かめる
"""
from __future__ import annotations

import re

import numba as nb
import numpy as np
import scipy.sparse as sp

N_FEATURES = 2 ** 21
_WS = re.compile(r"\s\s+")


@nb.njit(cache=True, inline="always")
def _rotl(x, r):
    return ((x << np.uint32(r)) | (x >> np.uint32(32 - r))) & np.uint32(0xFFFFFFFF)


@nb.njit(cache=True)
def _murmur(buf, start, end):
    c1 = np.uint32(0xCC9E2D51)
    c2 = np.uint32(0x1B873593)
    h = np.uint32(0)
    n = end - start
    nblocks = n // 4
    for b in range(nblocks):
        p = start + b * 4
        k = (np.uint32(buf[p]) | (np.uint32(buf[p + 1]) << np.uint32(8))
             | (np.uint32(buf[p + 2]) << np.uint32(16)) | (np.uint32(buf[p + 3]) << np.uint32(24)))
        k = (k * c1) & np.uint32(0xFFFFFFFF)
        k = _rotl(k, 15)
        k = (k * c2) & np.uint32(0xFFFFFFFF)
        h ^= k
        h = _rotl(h, 13)
        h = (h * np.uint32(5) + np.uint32(0xE6546B64)) & np.uint32(0xFFFFFFFF)
    tail = start + nblocks * 4
    k = np.uint32(0)
    rem = n & 3
    if rem >= 3:
        k ^= np.uint32(buf[tail + 2]) << np.uint32(16)
    if rem >= 2:
        k ^= np.uint32(buf[tail + 1]) << np.uint32(8)
    if rem >= 1:
        k ^= np.uint32(buf[tail])
        k = (k * c1) & np.uint32(0xFFFFFFFF)
        k = _rotl(k, 15)
        k = (k * c2) & np.uint32(0xFFFFFFFF)
        h ^= k
    h ^= np.uint32(n)
    h ^= h >> np.uint32(16)
    h = (h * np.uint32(0x85EBCA6B)) & np.uint32(0xFFFFFFFF)
    h ^= h >> np.uint32(13)
    h = (h * np.uint32(0xC2B2AE35)) & np.uint32(0xFFFFFFFF)
    h ^= h >> np.uint32(16)
    return h


@nb.njit(cache=True)
def _index(h, n_features):
    s = np.int64(h)
    if s >= 2147483648:
        s -= 4294967296
    if s == -2147483648:
        return (2147483647 - (n_features - 1)) % n_features
    return abs(s) % n_features


@nb.njit(cache=True)
def _doc_indices(buf, starts, n_features):
    """starts: 各文字の先頭バイト位置 + 最後に len(buf)。1〜3-gram の列の位置を返す"""
    nc = len(starts) - 1
    total = 0
    for n in range(1, 4):
        if nc >= n:
            total += nc - n + 1
    out = np.empty(total, np.int64)
    j = 0
    for n in range(1, 4):
        for i in range(nc - n + 1):
            out[j] = _index(_murmur(buf, starts[i], starts[i + n]), n_features)
            j += 1
    return out


def transform(texts: list[str], n_features: int = N_FEATURES) -> sp.csr_matrix:
    indptr = [0]
    idx_parts, val_parts = [], []
    for t in texts:
        t = _WS.sub(" ", t.lower())
        buf = np.frombuffer(t.encode("utf-8"), dtype=np.uint8)
        starts = np.flatnonzero((buf & 0xC0) != 0x80)
        starts = np.append(starts, len(buf)).astype(np.int64)
        ids = _doc_indices(buf, starts, n_features)
        u, c = np.unique(ids, return_counts=True)
        v = c.astype(np.float64)
        nrm = np.sqrt((v * v).sum())
        if nrm > 0:
            v /= nrm
        idx_parts.append(u)
        val_parts.append(v)
        indptr.append(indptr[-1] + len(u))
    idx = np.concatenate(idx_parts) if idx_parts else np.empty(0, np.int64)
    val = np.concatenate(val_parts) if val_parts else np.empty(0, np.float64)
    return sp.csr_matrix((val, idx.astype(np.int32), np.array(indptr, dtype=np.int64)),
                         shape=(len(texts), n_features))


class FastVectorizer:
    """vectorizer() の代わりに使う(transform だけ)"""

    def transform(self, texts):
        return transform(list(texts))


if __name__ == "__main__":
    import sys
    import time

    import pyarrow.parquet as pq
    sys.path.insert(0, __file__.rsplit("\\", 1)[0].rsplit("/", 1)[0])
    from web_select import MAX_CHARS, vectorizer
    pf = pq.ParquetFile(sys.argv[1])
    rows = [r[:MAX_CHARS] for r in pf.read_row_group(0, columns=["text"]).column(0).to_pylist()[:3000]]
    rows += ["", " ", "a", "ab\n\n\tc  d", "ＡＢＣ　　ｄ", "😀x😀", "İstanbul", "ΣΑΣ"]
    transform(rows[:2])  # コンパイル
    t = time.time(); A = vectorizer().transform(rows); t1 = time.time()
    B = transform(rows); t2 = time.time()
    A.sort_indices(); B.sort_indices()
    same_struct = (A.indptr == B.indptr).all() and (A.indices == B.indices).all()
    print(f"scikit-learn {t1 - t:.2f}s  numba {t2 - t1:.2f}s  ({(t1 - t) / (t2 - t1):.1f} 倍)")
    print("構造が一致:", bool(same_struct), " 値の最大差:", float(abs(A - B).max()))
