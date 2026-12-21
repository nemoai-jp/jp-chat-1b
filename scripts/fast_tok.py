"""llama.cpp の語彙だけを 1 回読み込み、同じプロセスの中で何度もトークン化する(llama-tokenize.exe を毎回起動しない)。

llama-tokenize.exe -bf <file> --ids --no-bos と同じ結果になるようにしてある:
  - 入力のバイトに string_process_escapes をかける(llama-tokenize は既定で --escape が有効。
    文章の中の「\\n」「\\t」「\\xHH」などの 2 文字が改行などに変わる)
  - add_special=False(--no-bos)、parse_special=True(<s> などを特殊トークンとして読む)
使い方:
  tok = FastTok(dll_dir, gguf)
  ids = tok.tokenize(text)   # list[int]
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path

ESCAPE = os.environ.get("TOKENIZE_ESCAPE", "0") != "0"  # 既定 0: 本文中の \n \t \\ \xHH を壊さずそのままトークン化

_SIMPLE = {ord("n"): 10, ord("r"): 13, ord("t"): 9, ord("'"): 39, ord('"'): 34, ord("\\"): 92}
_WS = b" \t\n\v\f\r"
_HEX = b"0123456789abcdefABCDEF"


def _strtol2(a: int, b: int):
    """C の strtol(x, &end, 16) が 2 文字 x=[a,b] を全部読み切るときの値。読み切らないなら None"""
    if a in _HEX and b in _HEX:
        return int(bytes([a, b]), 16)
    if b in _HEX and (a in _WS or a in b"+-"):
        v = int(bytes([b]), 16)
        return -v if a == ord("-") else v
    return None


def process_escapes(data: bytes) -> bytes:
    """llama.cpp common.cpp の string_process_escapes をバイト単位でそのまま写したもの"""
    i = data.find(b"\\")
    if i < 0:
        return data
    out = bytearray(data[:i])
    n = len(data)
    while i < n:
        c = data[i]
        if c == 92 and i + 1 < n:
            i += 1
            d = data[i]
            if d in _SIMPLE:
                out.append(_SIMPLE[d])
            elif d == ord("x") and i + 2 < n and (v := _strtol2(data[i + 1], data[i + 2])) is not None:
                i += 2
                out.append(v & 0xFF)
            else:
                out.append(92)
                out.append(d)
            i += 1
        elif c == 92:  # 最後の 1 文字が「\」のときはそのまま
            out.append(92)
            i += 1
        else:
            j = data.find(b"\\", i)
            j = n if j < 0 else j
            out += data[i:j]
            i = j
    return bytes(out)


class _Params(ctypes.Structure):
    # llama.h の struct llama_model_params(b13146 のころ)。大きさを余分に取り、vocab_only の位置は起動時に確かめる
    _fields_ = [("raw", ctypes.c_ubyte * 256)]


VOCAB_ONLY_OFFSET = 72


class FastTok:
    def __init__(self, dll_dir: Path, gguf: Path):
        dll_dir, gguf = Path(dll_dir).resolve(), Path(gguf).resolve()
        os.add_dll_directory(str(dll_dir))
        lib = ctypes.CDLL(str(Path(dll_dir) / "llama.dll"))
        lib.llama_log_set.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self._nolog = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p)(lambda *a: None)
        lib.llama_log_set(ctypes.cast(self._nolog, ctypes.c_void_p), None)
        lib.llama_backend_init.argtypes = []
        lib.llama_backend_init()
        lib.llama_model_default_params.restype = _Params
        lib.llama_model_default_params.argtypes = []
        p = lib.llama_model_default_params()
        raw = bytes(p.raw[:80])
        # 既定値で確かめる: n_gpu_layers(16)は -1 か 999、vocab_only(72)は 0、use_extra_bufts(74)は 1
        ngl = int.from_bytes(raw[16:20], "little", signed=True)
        assert raw[VOCAB_ONLY_OFFSET] == 0 and raw[VOCAB_ONLY_OFFSET + 2] == 1 and ngl in (-1, 999), \
            f"llama_model_params の並びが想定と違う: {raw.hex()}"
        p.raw[VOCAB_ONLY_OFFSET] = 1
        lib.llama_model_load_from_file.restype = ctypes.c_void_p
        lib.llama_model_load_from_file.argtypes = [ctypes.c_char_p, _Params]
        self.model = lib.llama_model_load_from_file(str(gguf).encode("utf-8"), p)
        assert self.model, f"語彙を読み込めない: {gguf}"
        lib.llama_model_get_vocab.restype = ctypes.c_void_p
        lib.llama_model_get_vocab.argtypes = [ctypes.c_void_p]
        self.vocab = lib.llama_model_get_vocab(self.model)
        lib.llama_tokenize.restype = ctypes.c_int32
        lib.llama_tokenize.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32,
                                       ctypes.POINTER(ctypes.c_int32), ctypes.c_int32, ctypes.c_bool, ctypes.c_bool]
        self.lib = lib

    def tokenize_bytes(self, data: bytes):
        import numpy as np
        if ESCAPE:
            data = process_escapes(data)
        cap = len(data) + 16
        buf = np.empty(cap, dtype=np.int32)
        n = self.lib.llama_tokenize(self.vocab, data, len(data),
                                    buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), cap, False, True)
        if n < 0:  # 足りなかった(1 バイト 1 トークンより多いことは普通ないが念のため)
            cap = -n
            buf = np.empty(cap, dtype=np.int32)
            n = self.lib.llama_tokenize(self.vocab, data, len(data),
                                        buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), cap, False, True)
        assert n >= 0, f"llama_tokenize が失敗: {n}"
        return buf[:n].copy()

    def tokenize(self, text: str):
        """特殊トークンの多い文章(2ch は数十文字ごとに <|next_doc|> や文体タグ)は、llama.cpp の特殊トークンの
        切り分けが数の 2 乗で遅くなる(2 千個 8ms、8 千個 264ms、2ch で毎秒 1MB)。
        llama.cpp はどうせ特殊トークンの前後で切ってから別々にトークン化するので、特殊トークン(SPLIT_RE)の直前で
        SUB_CHARS 字ほどに切って渡しても結果は同じ(2ch などのチャンクで一致を確かめた)"""
        if len(text) <= SUB_CHARS or text.count("<") < 256:
            return self.tokenize_bytes(text.encode("utf-8"))
        import numpy as np
        out, i, n = [], 0, len(text)
        while i < n:
            m = SPLIT_RE.search(text, i + SUB_CHARS) if i + SUB_CHARS < n else None
            j = m.start() if m else n
            out.append(self.tokenize_bytes(text[i:j].encode("utf-8")))
            i = j
        return np.concatenate(out)


# どれも 1 トークンになる特殊トークン(<s>=1、</s>=2、<|user|>=9、<|assistant|>=8、<|next_doc|>=102407)。
# 2ch は <|next_doc|>、bsky・会話データは </s> <|user|> <|assistant|> が数十文字ごとにある
import re  # noqa: E402
SPLIT_RE = re.compile(r"<s>|</s>|<\|user\|>|<\|assistant\|>|<\|next_doc\|>")
SUB_CHARS = 20_000
