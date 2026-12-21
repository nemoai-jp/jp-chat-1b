"""train.py を写して、メモリを減らす試しの設定を足した scripts/train_dev.py を作る(2026-12-12)。
実験の待ち行列が train.py を使っている間は train.py を直さないため。良ければ後で train.py に移す。

足す設定:
  --muon-bf16     Muon の勢い(momentum)を bf16 で持つ(fp32 の半分)
  --muon-chunk N  同じ形の行列をまとめて直交化するとき、一度に N 個まで(まとめるときの一時メモリを減らす)
  --mem-report    最初の 2 ステップで、どこでメモリが増えるかを書く
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
src = (ROOT / "train.py").read_text(encoding="utf-8")


def rep(old, new, count=1):
    global src
    assert src.count(old) == count, (old, src.count(old))
    src = src.replace(old, new)


# Muon: bf16 の勢い、まとめる個数の上限
rep('''    def __init__(self, params, lr=0.02, momentum=0.95, weight_decay=0.0):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay))''',
    '''    def __init__(self, params, lr=0.02, momentum=0.95, weight_decay=0.0, buf_dtype=None, chunk=0):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay))
        self.buf_dtype, self.chunk = buf_dtype, chunk''')
rep('''            for shape, ps in by_shape.items():
                bufs = []''',
    '''            groups = []
            for shape, ps in by_shape.items():
                n = self.chunk or len(ps)
                groups += [(shape, ps[i:i + n]) for i in range(0, len(ps), n)]
            for shape, ps in groups:
                bufs = []''')
rep('''                        st["buf"] = torch.zeros_like(p.grad)''',
    '''                        st["buf"] = torch.zeros_like(p.grad, dtype=self.buf_dtype or p.grad.dtype)''')
rep('''                grads = [p.grad for p in ps]
                torch._foreach_lerp_(bufs, grads, 1 - g["momentum"])
                upd = torch.stack(grads).lerp_(torch.stack(bufs), g["momentum"])  # Nesterov''',
    '''                grads = [p.grad for p in ps]
                if bufs[0].dtype != grads[0].dtype:  # bf16 の勢い: 足し込みは fp32 で計算して bf16 に戻す
                    g32 = torch.stack(grads)
                    b32 = torch.stack(bufs).float().lerp_(g32, 1 - g["momentum"])
                    torch._foreach_copy_(bufs, list(b32.unbind(0)))
                    upd = g32.lerp_(b32, g["momentum"])
                    del b32
                else:
                    torch._foreach_lerp_(bufs, grads, 1 - g["momentum"])
                    upd = torch.stack(grads).lerp_(torch.stack(bufs), g["momentum"])  # Nesterov''')
rep('''    m = Muon(muon, lr=a.lr, weight_decay=a.wd)''',
    '''    m = Muon(muon, lr=a.lr, weight_decay=a.wd, buf_dtype=torch.bfloat16 if a.muon_bf16 else None,
             chunk=a.muon_chunk)''')

# 引数
rep('''    p.add_argument("--bench", type=int, default=0,''',
    '''    p.add_argument("--muon-bf16", action="store_true", help="Muon の勢いを bf16 で持つ")
    p.add_argument("--muon-chunk", type=int, default=0, help="Muon でまとめて直交化する行列の数の上限(0 で全部)")
    p.add_argument("--mem-report", action="store_true", help="最初の 2 ステップのメモリの内訳を書く")
    p.add_argument("--bench", type=int, default=0,''')

# メモリの内訳
rep('''        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)''',
    '''        def mem(tag):
            if a.mem_report and step < 2 and main_proc:
                torch.cuda.synchronize()
                print(f"  メモリ[{step}] {tag}: 使用 {torch.cuda.memory_allocated() / 2**30:.2f}GB"
                      f"  最大 {torch.cuda.max_memory_allocated() / 2**30:.2f}GB"
                      f"  確保 {torch.cuda.memory_reserved() / 2**30:.2f}GB", flush=True)
        mem("前向き・逆伝播のあと")
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for i, o in enumerate(opts):
            o.step()
            mem(f"最適化 {i} のあと")
            o.zero_grad(set_to_none=True)
        mem("勾配を捨てたあと")''')

src = src.replace('"""', '"""(train_dev: train.py の写し。scripts/make_train_dev.py で作る。直接直さない)\n', 1)
(ROOT / "train_dev.py").write_text(src, encoding="utf-8")
print("書いた: scripts/train_dev.py")
