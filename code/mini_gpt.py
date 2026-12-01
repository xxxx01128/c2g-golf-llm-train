"""
C2G 微型验证台 (mini-scale proxy harness)
----------------------------------------
目的：在没有 GPU 的条件下，用纯 numpy 复现参数高尔夫方案里的**关键组件与对照实验逻辑**，
产出真实可复现的 BPB 数字，用来验证「假设 -> 对照 -> 差值」这条方法学链路。

实现内容（与 8xH100 正式脚本一一对应，只是规模缩小到能在 CPU 上跑）：
  * byte-level / BPE 两种 tokenizer（vocab 大小对 BPB 的影响）
  * decoder-only Transformer：RMSNorm、GQA 可选、SwiGLU/GeLU MLP、tied embedding、
    并行残差 (parallel residual)、深度递归 (depth recurrence)、QK-Gain
  * AdamW / Muon(Newton-Schulz 正交化) 两种优化器
  * int6 / int8 逐行对称量化（含 artifact 体积估算）
  * tokenizer 无关的 BPB 评估器

代码从零写反向传播（不依赖 torch），因此每一步梯度都能被 gradcheck 验证。
"""
import numpy as np
import math
import json
import time

# --------------------------------------------------------------------------------------
# 1. 极简 autograd（只实现本实验需要的算子，全部给出解析梯度）
# --------------------------------------------------------------------------------------


class Node:
    __slots__ = ("data", "grad", "_parents", "_back")

    def __init__(self, data, parents=(), back=None):
        self.data = data
        self.grad = None
        self._parents = parents
        self._back = back

    @property
    def shape(self):
        return self.data.shape


def leaf(data):
    return Node(np.asarray(data, dtype=np.float64))


def _acc(p, g):
    if g is None:
        return
    if p.grad is None:
        p.grad = g
    else:
        p.grad = p.grad + g


def C(x):
    """常量包装（不参与优化）"""
    return x if isinstance(x, Node) else Node(np.asarray(x, dtype=np.float64))


def _unbroadcast(g, shape):
    if g.shape == shape:
        return g
    nd = g.ndim - len(shape)
    if nd > 0:
        g = g.sum(axis=tuple(range(nd)))
    for i, s in enumerate(shape):
        if s == 1 and g.shape[i] != 1:
            g = g.sum(axis=i, keepdims=True)
    return g.reshape(shape)


def add(a, b):
    a, b = C(a), C(b)
    out = Node(a.data + b.data, (a, b))

    def back(g):
        _acc(a, _unbroadcast(g, a.shape))
        _acc(b, _unbroadcast(g, b.shape))

    out._back = back
    return out


def mul(a, b):
    a, b = C(a), C(b)
    out = Node(a.data * b.data, (a, b))

    def back(g):
        _acc(a, _unbroadcast(g * b.data, a.shape))
        _acc(b, _unbroadcast(g * a.data, b.shape))

    out._back = back
    return out


def matmul(a, b):
    a, b = C(a), C(b)
    out = Node(np.matmul(a.data, b.data), (a, b))

    def back(g):
        _acc(a, _unbroadcast(np.matmul(g, np.swapaxes(b.data, -1, -2)), a.shape))
        _acc(b, _unbroadcast(np.matmul(np.swapaxes(a.data, -1, -2), g), b.shape))

    out._back = back
    return out


def reshape(a, shape):
    out = Node(a.data.reshape(shape), (a,))

    def back(g):
        _acc(a, g.reshape(a.shape))

    out._back = back
    return out


def transpose(a, axes):
    a = C(a)
    out = Node(np.transpose(a.data, axes), (a,))

    def back(g):
        nd = g.ndim - len(a.shape)
        if nd > 0:  # 广播出来的前导维度：先按扩展轴转置，再把前导维度求和
            axes_full = tuple(range(nd)) + tuple(ax + nd for ax in axes)
            gt = np.transpose(g, axes_full).sum(axis=tuple(range(nd)))
        else:
            gt = np.transpose(g, axes)
        _acc(a, gt.reshape(a.shape))

    out._back = back
    return out


def softmax_last(x, mask=None):
    """数值稳定的 causal softmax；mask 为 True 的位置保留。"""
    d = x.data
    if mask is not None:
        d = np.where(mask, d, -np.inf)
    d = d - d.max(axis=-1, keepdims=True)
    e = np.exp(d)
    if mask is not None:
        e = np.where(mask, e, 0.0)
    p = e / e.sum(axis=-1, keepdims=True)
    out = Node(p, (x,))

    def back(g):
        _acc(x, p * (g - (g * p).sum(axis=-1, keepdims=True)))

    out._back = back
    return out


def rmsnorm(x, g, eps=1e-6):
    d = x.data
    ms = (d * d).mean(axis=-1, keepdims=True)
    inv = 1.0 / np.sqrt(ms + eps)
    n = d * inv
    out = Node(n * g.data, (x, g))

    def back(dy):
        dx = dy * g.data * inv - (dy * g.data * n).sum(axis=-1, keepdims=True) * d * inv * inv / d.shape[-1]
        _acc(x, dx)
        _acc(g, (dy * n).reshape(-1, n.shape[-1]).sum(axis=0).reshape(g.shape))

    out._back = back
    return out


def gelu(x):
    c = math.sqrt(2.0 / math.pi)
    d = x.data
    t = np.tanh(c * (d + 0.044715 * d ** 3))
    out = Node(0.5 * d * (1.0 + t), (x,))

    def back(g):
        dt = c * (1.0 + 3 * 0.044715 * d ** 2)
        _acc(x, g * (0.5 * (1.0 + t) + 0.5 * d * (1 - t ** 2) * dt))

    out._back = back
    return out


def tanh_op(x):
    t = np.tanh(x.data)
    out = Node(t, (x,))

    def back(g):
        _acc(x, g * (1 - t ** 2))

    out._back = back
    return out


def embed(W, idx):
    out = Node(W.data[idx], (W,))

    def back(g):
        gw = np.zeros_like(W.data)
        np.add.at(gw, idx.reshape(-1), g.reshape(-1, g.shape[-1]))
        _acc(W, gw)

    out._back = back
    return out


def repeat_heads(x, rep):
    """(B,Hkv,T,hd) -> (B,Hkv*rep,T,hd)，用于 GQA 的 K/V 广播。"""
    d = np.repeat(x.data, rep, axis=1)
    out = Node(d, (x,))

    def back(g):
        sh = g.shape
        _acc(x, g.reshape(sh[0], sh[1] // rep, rep, sh[2], sh[3]).sum(axis=2))

    out._back = back
    return out


def masked_mean_ce(logits, targets):
    """cross entropy，返回 (loss Node(标量均值), nats 总和 float)"""
    V = logits.data.shape[-1]
    lg = logits.data - logits.data.max(axis=-1, keepdims=True)
    e = np.exp(lg)
    p = e / e.sum(axis=-1, keepdims=True)
    N = targets.size
    nll = -np.log(np.maximum(p.reshape(-1, V)[np.arange(N), targets.reshape(-1)], 1e-12))
    nats = float(nll.sum())
    loss = Node(np.array(nats / N, dtype=np.float64), (logits,))

    def back(g):
        scale = float(g) if np.ndim(g) == 0 else float(np.mean(g))
        gv = p.reshape(-1, V) * scale
        gv[np.arange(N), targets.reshape(-1)] -= scale
        _acc(logits, (gv / N).reshape(logits.shape))

    loss._back = back
    return loss, nats


def backward(node):
    topo, seen = [], set()

    def build(n):
        if id(n) in seen:
            return
        seen.add(id(n))
        for p in n._parents:
            build(p)
        topo.append(n)

    build(node)
    node.grad = np.ones_like(node.data)
    for n in reversed(topo):
        if n._back is not None and n.grad is not None:
            g, n.grad = n.grad, None
            n._back(g)
    return topo


# --------------------------------------------------------------------------------------
# 2. tokenizer
# --------------------------------------------------------------------------------------
import re

WORD_RE = re.compile(r"[A-Za-z']+|[^A-Za-z']")


class ByteTokenizer:
    """byte-level：每个字节一个 token，vocab=256。"""
    name = "byte256"

    def __init__(self):
        self.vocab = 256
        self.bytes_per_token = np.ones(256, dtype=np.float64)

    def encode(self, raw: bytes):
        return np.frombuffer(raw, dtype=np.uint8).astype(np.int64)

    def to_json(self):
        return {"type": "byte", "vocab": 256}


class BPETokenizer:
    """word-level BPE（GPT-2 风格）：先按正则切词，再按 merge 排名合并。"""

    def __init__(self, merges=None, vocab_size=768):
        self.merges = merges or []          # list[(byte_l, byte_r, new_id)]
        self.vocab = 256 + len(self.merges)
        self.name = f"bpe{self.vocab}"
        # 每个 token 覆盖多少字节
        bpt = [1.0] * 256
        for (_, _, _) in self.merges:
            bpt.append(None)
        ids = np.full(self.vocab, np.nan)
        ids[:256] = 1.0
        lens = {i: 1 for i in range(256)}
        for k, (l, r, n) in enumerate(self.merges):
            lens[n] = lens[l] + lens[r]
            ids[n] = lens[n]
        self.bytes_per_token = ids

    @staticmethod
    def _words(raw: bytes):
        txt = raw.decode("utf-8", "replace")
        return WORD_RE.findall(txt)

    @classmethod
    def train(cls, raw: bytes, num_merges=512, verbose=False):
        from collections import Counter
        words = [list(w.encode("utf-8")) for w in cls._words(raw)]
        freq = Counter(tuple(w) for w in words)
        vocab = {i: bytes([i]) for i in range(256)}
        merges = []
        for m in range(num_merges):
            pairs = Counter()
            for w, c in freq.items():
                for i in range(len(w) - 1):
                    pairs[(w[i], w[i + 1])] += c
            if not pairs:
                break
            best, cnt = pairs.most_common(1)[0]
            if cnt < 2:
                break
            new_id = 256 + len(merges)
            vocab[new_id] = vocab[best[0]] + vocab[best[1]]
            merges.append((best[0], best[1], new_id))
            # 重写词表
            new_freq = Counter()
            for w, c in freq.items():
                nw, i = [], 0
                while i < len(w):
                    if i < len(w) - 1 and (w[i], w[i + 1]) == best:
                        nw.append(new_id)
                        i += 2
                    else:
                        nw.append(w[i])
                        i += 1
                new_freq[tuple(nw)] += c
            freq = new_freq
            if verbose and (m + 1) % 64 == 0:
                print(f"  merge {m+1}/{num_merges} best={best} count={cnt}")
        return cls(merges)

    def encode(self, raw: bytes):
        ranks = {(l, r): 256 + k for k, (l, r, _) in enumerate(self.merges)}
        out = []
        for w in self._words(raw):
            ids = list(w.encode("utf-8"))
            while len(ids) > 1:
                pairs = [(ranks.get((ids[i], ids[i + 1]), 1e9), i) for i in range(len(ids) - 1)]
                rank, pos = min(pairs)
                if rank >= 1e9:
                    break
                ids[pos:pos + 2] = [rank]
            out.extend(ids)
        return np.array(out, dtype=np.int64)

    def to_json(self):
        return {"type": "bpe", "merges": self.merges}


# --------------------------------------------------------------------------------------
# 3. 模型
# --------------------------------------------------------------------------------------


class Config:
    def __init__(self, **kw):
        self.n_layer = kw.get("n_layer", 2)
        self.n_head = kw.get("n_head", 4)
        self.n_kv_head = kw.get("n_kv_head", 4)
        self.d_model = kw.get("d_model", 64)
        self.mlp_mult = kw.get("mlp_mult", 4.0)
        self.seq_len = kw.get("seq_len", 48)
        self.vocab = kw.get("vocab", 256)
        self.parallel_resid = kw.get("parallel_resid", False)
        self.recur_layers = kw.get("recur_layers", 0)   # 末尾 k 层再跑一遍（深度递归）
        self.qk_gain = kw.get("qk_gain", 1.0)
        self.logit_softcap = kw.get("logit_softcap", 30.0)
        self.tied = kw.get("tied", True)
        for k, v in kw.items():
            setattr(self, k, v)

    @property
    def hd(self):
        return self.d_model // self.n_head


class GPT:
    def __init__(self, cfg: Config, seed=0):
        self.cfg = cfg
        rng = np.random.default_rng(seed)
        d, V, T = cfg.d_model, cfg.vocab, cfg.seq_len
        H = cfg.mlp_mult
        self.p = {}
        self.p["tok_emb"] = leaf(rng.normal(0, 0.02, (V, d)))
        self.p["pos_emb"] = leaf(rng.normal(0, 0.02, (T, d)))
        for i in range(cfg.n_layer):
            self.p[f"l{i}_q"] = leaf(rng.normal(0, 0.02, (d, d)))
            self.p[f"l{i}_k"] = leaf(rng.normal(0, 0.02, (d, cfg.n_kv_head * cfg.hd)))
            self.p[f"l{i}_v"] = leaf(rng.normal(0, 0.02, (d, cfg.n_kv_head * cfg.hd)))
            self.p[f"l{i}_o"] = leaf(rng.normal(0, 0.02, (d, d)))
            self.p[f"l{i}_fc"] = leaf(rng.normal(0, 0.02, (d, int(d * H))))
            self.p[f"l{i}_proj"] = leaf(rng.normal(0, 0.02, (int(d * H), d)))
            self.p[f"l{i}_g1"] = leaf(np.ones(d))
            self.p[f"l{i}_g2"] = leaf(np.ones(d))
        self.p["g_f"] = leaf(np.ones(d))
        self.p["qk_gain"] = leaf(np.array([cfg.qk_gain] * cfg.n_head, dtype=np.float64))

    # ---------------- forward ----------------
    def layer_index_list(self):
        idx = list(range(self.cfg.n_layer))
        if self.cfg.recur_layers:
            idx += list(range(self.cfg.n_layer - self.cfg.recur_layers, self.cfg.n_layer))
        return idx

    def _attn(self, h, i):
        cfg = self.cfg
        B, T, d = h.shape
        q = matmul(rmsnorm(h, self.p[f"l{i}_g1"]), self.p[f"l{i}_q"])
        k = matmul(rmsnorm(h, self.p[f"l{i}_g1"]), self.p[f"l{i}_k"])
        v = matmul(rmsnorm(h, self.p[f"l{i}_g1"]), self.p[f"l{i}_v"])
        q = transpose(reshape(q, (B, T, cfg.n_head, cfg.hd)), (0, 2, 1, 3))
        k = transpose(reshape(k, (B, T, cfg.n_kv_head, cfg.hd)), (0, 2, 1, 3))
        v = transpose(reshape(v, (B, T, cfg.n_kv_head, cfg.hd)), (0, 2, 1, 3))
        rep = cfg.n_head // cfg.n_kv_head
        if rep > 1:
            k = repeat_heads(k, rep)
            v = repeat_heads(v, rep)
        q = mul(q, reshape(self.p["qk_gain"], (1, cfg.n_head, 1, 1)))
        scores = mul(matmul(q, transpose(k, (0, 1, 3, 2))), np.array(1.0 / math.sqrt(cfg.hd)))
        mask = np.triu(np.ones((T, T), dtype=bool), k=1)  # True = 屏蔽
        probs = softmax_last(scores, mask=~mask)
        ctx = matmul(probs, v)                                   # (B,H,T,hd)
        ctx = reshape(transpose(ctx, (0, 2, 1, 3)), (B, T, d))
        return matmul(ctx, self.p[f"l{i}_o"])

    def _mlp(self, h, i):
        x = rmsnorm(h, self.p[f"l{i}_g2"])
        x = gelu(matmul(x, self.p[f"l{i}_fc"]))
        return matmul(x, self.p[f"l{i}_proj"])

    def forward(self, idx):
        cfg = self.cfg
        B, T = idx.shape
        h = add(embed(self.p["tok_emb"], idx), reshape(self.p["pos_emb"], (1, T, cfg.d_model)))
        for i in self.layer_index_list():
            if cfg.parallel_resid:
                h = add(h, add(self._attn(h, i), self._mlp(h, i)))
            else:
                h = add(h, self._attn(h, i))
                h = add(h, self._mlp(h, i))
        h = rmsnorm(h, self.p["g_f"])
        logits = matmul(h, transpose(self.p["tok_emb"], (1, 0)))   # tied embedding
        if cfg.logit_softcap:
            logits = mul(logits, np.array(1.0 / cfg.logit_softcap))
            logits = tanh_op(logits)
            logits = mul(logits, np.array(float(cfg.logit_softcap)))
        return logits

    # ---------------- 量化 ----------------
    def quantize(self, bits=6, k=12.85, which=("tok_emb",), exclude_gains=True):
        """逐行对称量化，返回 (dequant 权重 dict, 量化后体积字节, 说明)"""
        qd, payload, info = {}, {}, {}
        for name, node in self.p.items():
            w = node.data
            if name in which and w.ndim == 2:
                qmax = 2 ** (bits - 1) - 1
                std = w.std(axis=1, keepdims=True)
                std = np.maximum(std, 1e-8)
                scale = k * std / qmax
                q = np.clip(np.round(w / scale), -qmax, qmax).astype(np.int16)
                qd[name] = q * scale
                payload[name] = q.astype(np.int8).tobytes() + scale.astype(np.float32).tobytes()
                info[name] = bits
            else:
                qd[name] = w.copy()
                payload[name] = w.astype(np.float16).tobytes()
                info[name] = 16
        return qd, payload, info

    def set_weights(self, wd):
        for name, w in wd.items():
            self.p[name] = leaf(w.copy())


# --------------------------------------------------------------------------------------
# 4. 优化器
# --------------------------------------------------------------------------------------


class AdamW:
    def __init__(self, params, lr=3e-3, betas=(0.9, 0.95), wd=0.1, eps=1e-8):
        self.p = params
        self.lr, self.b1, self.b2, self.wd, self.eps = lr, betas[0], betas[1], wd, eps
        self.m = {k: np.zeros_like(v.data) for k, v in params.items()}
        self.v = {k: np.zeros_like(v.data) for k, v in params.items()}
        self.t = 0

    def step(self, lr):
        self.t += 1
        for k, node in self.p.items():
            g = node.grad
            if g is None:
                continue
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            mh = self.m[k] / (1 - self.b1 ** self.t)
            vh = self.v[k] / (1 - self.b2 ** self.t)
            node.data -= lr * (mh / (np.sqrt(vh) + self.eps) + self.wd * node.data)


def newton_schulz_orth(g, steps=5, eps=1e-7):
    """Muon 的核心：用 Newton-Schulz 迭代把梯度矩阵正交化（零开销的近似 SVD）。"""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = g.astype(np.float64)
    transposed = X.shape[0] < X.shape[1]
    if transposed:
        X = X.T
    X = X / (np.linalg.norm(X) + eps)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X


class Muon:
    """Muon（矩阵参数）+ AdamW（标量/向量参数），对应 SOTA 方案里的 MuonEq-R。"""

    def __init__(self, params, lr=0.02, momentum=0.95, wd=0.1, ns_steps=5):
        self.p = params
        self.lr, self.mom, self.wd, self.ns = lr, momentum, wd, ns_steps
        self.buf = {k: np.zeros_like(v.data) for k, v in params.items()}
        self.adam = AdamW({k: v for k, v in params.items() if v.data.ndim <= 1}, lr=lr / 20, wd=0.0)

    def step(self, lr):
        self.adam.step(lr / 20)
        for k, node in self.p.items():
            if node.data.ndim != 2:
                continue
            g = node.grad
            if g is None:
                continue
            self.buf[k] = self.mom * self.buf[k] + g
            u = newton_schulz_orth(self.buf[k], self.ns)
            scale = math.sqrt(max(1.0, node.data.shape[0] / node.data.shape[1]))
            node.data -= lr * scale * u + lr * self.wd * node.data


# --------------------------------------------------------------------------------------
# 5. 数据 & BPB 评估
# --------------------------------------------------------------------------------------


def make_batches(ids, seq_len, batch, rng):
    ix = rng.integers(0, len(ids) - seq_len - 1, size=batch)
    x = np.stack([ids[i:i + seq_len] for i in ix])
    y = np.stack([ids[i + 1:i + 1 + seq_len] for i in ix])
    return x, y


def eval_bpb(model, ids, bpt, seq_len, batch=16, max_windows=256, seed=0):
    """tokenizer 无关的 BPB = 总 nats / ln2 / 总字节数"""
    rng = np.random.default_rng(seed)
    n = min(max_windows, max(1, (len(ids) - seq_len - 1) // batch))
    total_nats, total_bytes = 0.0, 0.0
    for _ in range(n):
        x, y = make_batches(ids, seq_len, batch, rng)
        logits = model.forward(x)
        _, nats = masked_mean_ce(logits, y)
        total_nats += nats
        total_bytes += float(bpt[y].sum())
    return total_nats / math.log(2.0) / total_bytes, total_nats, total_bytes


def gradcheck(model, idx, targets, k=6, eps=1e-4, seed=0):
    """有限差分校验解析梯度，作为『可复现/可信』的证据。"""
    logits = model.forward(idx)
    loss, _ = masked_mean_ce(logits, targets)
    for node in model.p.values():
        node.grad = None
    backward(loss)
    rng = np.random.default_rng(seed)
    checks = []
    names = [n for n in model.p if model.p[n].data.ndim >= 1]
    for name in names[:k] if len(names) > k else names:
        node = model.p[name]
        for _ in range(3):
            pos = tuple(rng.integers(0, s) for s in node.data.shape)
            old = node.data[pos]
            node.data[pos] = old + eps
            lp, _ = masked_mean_ce(model.forward(idx), targets)
            node.data[pos] = old - eps
            lm, _ = masked_mean_ce(model.forward(idx), targets)
            node.data[pos] = old
            num = (lp.data - lm.data) / (2 * eps)
            ana = node.grad[pos]
            rel = abs(num - ana) / max(1e-6, abs(num) + abs(ana))
            checks.append({"param": name, "pos": [int(p) for p in pos], "numeric": float(num),
                           "analytic": float(ana), "rel_err": float(rel)})
    return checks
