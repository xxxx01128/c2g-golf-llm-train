"""把最优代理配置训练成一个真实、可评测、体积受控的 artifact。

产物：artifact/刘衡慧_C2G_artifact.bin （= manifest.json + 压缩权重 + 代码打包，单文件）
      artifact/eval_record.json      （评测记录：BPB、字节数、sha256、复现命令）
用法：python build_artifact.py [--steps 400] [--seed 42]
"""
import os, sys, json, time, math, hashlib, zlib, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mini_gpt as G

ROOT = os.path.dirname(HERE)
DATA = os.path.join(HERE, "data")
OUT = os.path.join(ROOT, "artifact")
LIMIT = 16_000_000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    train_bytes = open(os.path.join(DATA, "train.bin"), "rb").read()
    val_bytes = open(os.path.join(DATA, "val.bin"), "rb").read()
    merges = [tuple(m) for m in json.load(open(os.path.join(DATA, "bpe512.json")))["merges"]]
    tok = G.BPETokenizer(merges)
    train_ids, val_ids = tok.encode(train_bytes), tok.encode(val_bytes)
    bpt = np.nan_to_num(tok.bytes_per_token, nan=2.5)

    cfg_kw = dict(n_layer=2, n_head=4, n_kv_head=4, d_model=64, mlp_mult=4.0,
                  seq_len=48, logit_softcap=30.0, tokenizer="bpe", vocab=tok.vocab,
                  parallel_resid=True, recur_layers=0)
    cfg = G.Config(**cfg_kw)
    model = G.GPT(cfg, seed=a.seed)
    opt = G.Muon(model.p, lr=0.02, wd=0.1)
    rng = np.random.default_rng(1000 + a.seed)

    t0 = time.time()
    for step in range(a.steps):
        frac = step / max(1, a.steps - 1)
        lr_now = 0.02 * (1.0 - 0.9 * frac) if frac > 0.1 else 0.02 * (0.1 + frac / 0.1 * 0.9)
        x, y = G.make_batches(train_ids, cfg.seq_len, 6, rng)
        logits = model.forward(x)
        loss, _ = G.masked_mean_ce(logits, y)
        for n in model.p.values():
            n.grad = None
        G.backward(loss)
        gn = math.sqrt(sum(float((n.grad ** 2).sum()) for n in model.p.values() if n.grad is not None))
        if gn > 1.0:
            for n in model.p.values():
                if n.grad is not None:
                    n.grad /= gn
        opt.step(lr_now)
    train_s = time.time() - t0
    pre, _, _ = G.eval_bpb(model, val_ids, bpt, cfg.seq_len, batch=16, max_windows=64, seed=a.seed)

    # 量化 + 打包（对应正式方案的"量化后再打包"顺序）
    qd, payload, info = model.quantize(bits=6, k=12.85, which=("tok_emb",))
    model_q = G.GPT(cfg, seed=a.seed)
    model_q.set_weights(qd)
    post, _, _ = G.eval_bpb(model_q, val_ids, bpt, cfg.seq_len, batch=16, max_windows=64, seed=a.seed)

    blobs = {"manifest.json": json.dumps({
        "model": "mini_gpt (proxy scale)",
        "config": cfg_kw,
        "steps": a.steps,
        "seed": a.seed,
        "quant": info,
        "tensor_shapes": {k: list(v.data.shape) for k, v in model.p.items()},
        "payload_format": "w/<name>.z = zlib( int8 量化值 | float32 逐行 scale )；未量化张量为 fp16 原始字节",
        "tokenizer": "word-level BPE, 512 merges",
        "tokenizer_merges": merges,
        "note": "代理规模 artifact，用于证明打包/体积/评测链路可用；不是 8xH100 正式权重",
    }, ensure_ascii=False).encode(),
        "code_mini_gpt.py": open(os.path.join(HERE, "mini_gpt.py"), "rb").read()}
    for k, v in payload.items():
        blobs[f"w/{k}.z"] = zlib.compress(v, 9)

    # 单文件格式：magic + 目录 + 各段（每段 zlib）
    import struct
    header = {"files": []}
    body = b""
    for name, data in blobs.items():
        z = zlib.compress(data, 9) if not name.endswith(".z") else data
        header["files"].append({"name": name, "offset": len(body), "size": len(z)})
        body += z
    hjson = json.dumps(header, ensure_ascii=False).encode()
    blob = b"C2GP" + struct.pack("<I", len(hjson)) + hjson + body
    if len(blob) > LIMIT:
        raise SystemExit(f"artifact {len(blob)} > {LIMIT}")
    path = os.path.join(OUT, "刘衡慧_C2G_artifact.bin")
    open(path, "wb").write(blob)
    sha = hashlib.sha256(blob).hexdigest()

    rec = {
        "artifact": "artifact/刘衡慧_C2G_artifact.bin",
        "artifact_bytes": len(blob),
        "artifact_limit_bytes": LIMIT,
        "size_ok": len(blob) <= LIMIT,
        "sha256": sha,
        "val_bpb_pre_quant": round(pre, 5),
        "val_bpb_post_int6": round(post, 5),
        "quant_delta": round(post - pre, 5),
        "params": int(sum(v.data.size for v in model.p.values())),
        "train_seconds": round(train_s, 1),
        "config": "E06 组合−递归（BPE-768 + Muon + 并行残差）",
        "scale": "proxy: 2 层 d=64 / 1.5MB 语料 / 400 步 / CPU",
        "compare_note": "官方 8xH100 官方数字 1.08–1.22 BPB；本记录不可与官方榜单比较",
        "reproduce": f"python code/build_artifact.py --steps {a.steps} --seed {a.seed}",
        "verifier": "解包后 model.set_weights(...) 再 eval_bpb 可复现同分（见 code/verify_artifact.py）",
    }
    json.dump(rec, open(os.path.join(OUT, "eval_record.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(json.dumps(rec, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
