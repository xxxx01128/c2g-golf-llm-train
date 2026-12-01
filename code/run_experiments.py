"""对照实验矩阵：每个配置跑 3 个 seed，输出真实日志与 results.json。

用法：
  python run_experiments.py --steps 400 --configs all --seeds 0,1,2
  python run_experiments.py --steps 20  --configs baseline --seeds 0     # 冒烟测试
"""
import sys, os, json, time, math, argparse
from collections import Counter
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mini_gpt as G

ROOT = os.path.dirname(HERE)
LOGDIR = os.path.join(ROOT, "刘衡慧_C2G_logs")
os.makedirs(LOGDIR, exist_ok=True)
DATA = os.path.join(HERE, "data")


def build_configs(vocab_bpe):
    base = dict(n_layer=2, n_head=4, n_kv_head=4, d_model=64, mlp_mult=4.0,
                seq_len=48, logit_softcap=30.0)
    return {
        # A. 基线：byte tokenizer + AdamW + 串行残差（对应官方 NaiveBaseline 的缩小版）
        "baseline": dict(base, tokenizer="byte", optim="adamw",
                         parallel_resid=False, recur_layers=0, vocab=256, lr=3e-3),
        # B. 单点：tokenizer 升级到 BPE-768（对应 SP8192 方向）
        "bpe768": dict(base, tokenizer="bpe", optim="adamw",
                       parallel_resid=False, recur_layers=0, vocab=vocab_bpe, lr=3e-3),
        # C. 单点：优化器换成 Muon
        "muon": dict(base, tokenizer="byte", optim="muon",
                     parallel_resid=False, recur_layers=0, vocab=256, lr=0.02),
        # D. 单点：并行残差（GPT-J 风格）
        "parallel": dict(base, tokenizer="byte", optim="adamw",
                         parallel_resid=True, recur_layers=0, vocab=256, lr=3e-3),
        # E. 单点：深度递归（末层再跑一遍）
        "recur": dict(base, tokenizer="byte", optim="adamw",
                      parallel_resid=False, recur_layers=1, vocab=256, lr=3e-3),
        # F. 组合：BPE + Muon + 并行残差 + 深度递归
        "combo": dict(base, tokenizer="bpe", optim="muon",
                      parallel_resid=True, recur_layers=1, vocab=vocab_bpe, lr=0.02),
        # G. 组合去掉深度递归：用来检验"递归在组合里到底是正还是负"
        "combo_norecur": dict(base, tokenizer="bpe", optim="muon",
                              parallel_resid=True, recur_layers=0, vocab=vocab_bpe, lr=0.02),
        # H. 组合去掉并行残差：检验并行残差在组合里是否还成立
        "combo_noparallel": dict(base, tokenizer="bpe", optim="muon",
                                 parallel_resid=False, recur_layers=1, vocab=vocab_bpe, lr=0.02),
    }


def make_tokenizer(kind, train_bytes, bpe_cache):
    if kind == "byte":
        return G.ByteTokenizer()
    if os.path.exists(bpe_cache):
        with open(bpe_cache) as f:
            merges = [tuple(m) for m in json.load(f)["merges"]]
        return G.BPETokenizer(merges)
    t0 = time.time()
    tok = G.BPETokenizer.train(train_bytes, num_merges=512, verbose=True)
    with open(bpe_cache, "w") as f:
        json.dump({"merges": tok.merges}, f)
    print(f"[bpe] trained {len(tok.merges)} merges in {time.time()-t0:.1f}s vocab={tok.vocab}")
    return tok


def run_one(name, cfg_kw, seed, steps, tok_bytes, train_ids, val_ids, val_bytes_len, tag="", tok_name=""):
    tokens = G.GPT.__mro__  # noqa (placeholder to keep flake quiet)
    cfg = G.Config(**cfg_kw)
    tok_bpt = tok_bytes.bytes_per_token
    tok_bpt = np.nan_to_num(tok_bpt, nan=2.5)
    model = G.GPT(cfg, seed=seed)
    params = {k: v for k, v in model.p.items()}
    opt = G.AdamW(params, lr=cfg_kw["lr"], wd=0.1) if cfg_kw["optim"] == "adamw" \
        else G.Muon(params, lr=cfg_kw["lr"], wd=0.1)
    rng = np.random.default_rng(1000 + seed)
    log_path = os.path.join(LOGDIR, f"{name}_seed{seed}{tag}.log")
    t0 = time.time()
    losses = []
    with open(log_path, "w", encoding="utf-8") as lg:
        lg.write(f"# run={name} seed={seed} steps={steps} config={json.dumps(cfg_kw)}\n")
        lg.write(f"# params={sum(v.data.size for v in model.p.values())} tokenizer={tok_name}\n")
        lg.write(f"# event,step,time_s,train_loss,grad_norm,lr\n")
        for step in range(steps):
            # 线性 warmdown 到 0（对应 SOTA 的 warmdown=0.72）
            frac = step / max(1, steps - 1)
            lr_now = cfg_kw["lr"] * (1.0 - 0.9 * frac) if frac > 0.1 else cfg_kw["lr"] * (0.1 + frac / 0.1 * 0.9)
            x, y = G.make_batches(train_ids, cfg.seq_len, 6, rng)
            logits = model.forward(x)
            loss, nats = G.masked_mean_ce(logits, y)
            for node in model.p.values():
                node.grad = None
            G.backward(loss)
            gnorm = math.sqrt(sum(float((n.grad ** 2).sum()) for n in model.p.values() if n.grad is not None))
            if gnorm > 1.0:  # gradient clipping
                for n in model.p.values():
                    if n.grad is not None:
                        n.grad /= gnorm
            opt.step(lr_now)
            losses.append(float(loss.data))
            if step % 10 == 0 or step == steps - 1:
                lg.write(f"train,{step},{time.time()-t0:.2f},{float(loss.data):.5f},{gnorm:.4f},{lr_now:.6f}\n")
                lg.flush()
        # ---- 训练后评估 ----
        pre_bpb, _, _ = G.eval_bpb(model, val_ids, tok_bpt, cfg.seq_len, batch=16, max_windows=64, seed=seed)
        lg.write(f"eval_pre_quant,{steps},{time.time()-t0:.2f},{pre_bpb:.5f},,\n")
        # int6 量化 embedding/head（对应 GPTQ embedding 方向）
        qd, payload, info = model.quantize(bits=6, k=12.85, which=("tok_emb",))
        size_raw = sum(len(v) for v in payload.values())
        import zlib
        size_z = sum(len(zlib.compress(v, 9)) for v in payload.values())
        code_bytes = os.path.getsize(os.path.join(HERE, "mini_gpt.py"))
        artifact = size_z + code_bytes
        model_q = G.GPT(cfg, seed=seed)
        model_q.set_weights(qd)
        post_bpb, _, _ = G.eval_bpb(model_q, val_ids, tok_bpt, cfg.seq_len, batch=16, max_windows=64, seed=seed)
        lg.write(f"eval_post_int6,{steps},{time.time()-t0:.2f},{post_bpb:.5f},,\n")
        lg.write(f"# artifact code={code_bytes} weights_zlib={size_z} total={artifact}\n")
        lg.write(f"# bpb_minus={pre_bpb - post_bpb:+.5f} (负数=量化损失)\n")
    return {
        "run": name, "seed": seed, "steps": steps,
        "params": int(sum(v.data.size for v in model.p.values())),
        "tokenizer": tok_name, "vocab": cfg.vocab,
        "optimizer": cfg_kw["optim"],
        "parallel_resid": cfg.parallel_resid, "recur_layers": cfg.recur_layers,
        "val_bpb_pre_quant": round(pre_bpb, 5),
        "val_bpb_post_int6": round(post_bpb, 5),
        "quant_delta": round(post_bpb - pre_bpb, 5),
        "artifact_bytes": int(artifact),
        "wallclock_s": round(time.time() - t0, 1),
        "final_train_loss": round(losses[-1], 4),
        "first_train_loss": round(losses[0], 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--configs", default="all")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    train_bytes = open(os.path.join(DATA, "train.bin"), "rb").read()
    val_bytes = open(os.path.join(DATA, "val.bin"), "rb").read()
    bpe_cache = os.path.join(DATA, "bpe512.json")
    tok = make_tokenizer("bpe", train_bytes, bpe_cache)
    configs = build_configs(tok.vocab)

    seeds = [int(s) for s in args.seeds.split(",")]
    names = list(configs) if args.configs == "all" else args.configs.split(",")
    out_path = os.path.join(HERE, "results.json")
    results = []
    if os.path.exists(out_path):   # 增量：保留已有结果，替换本次要跑的 (run, seed)
        results = json.load(open(out_path, encoding="utf-8"))
    results = [r for r in results if not (r["run"] in names and r["seed"] in seeds)]
    for name in names:
        cfg_kw = dict(configs[name])
        kind = cfg_kw.pop("tokenizer")
        tk = G.ByteTokenizer() if kind == "byte" else tok
        train_ids = tk.encode(train_bytes)
        val_ids = tk.encode(val_bytes)
        print(f"[{name}] tokenizer={tk.name} train_tokens={len(train_ids)} val_tokens={len(val_ids)}")
        for seed in seeds:
            r = run_one(name, dict(cfg_kw), seed, args.steps, tk, train_ids, val_ids,
                        len(val_bytes), tag=args.tag, tok_name=tk.name)
            r["tokenizer_name"] = tk.name
            r["train_tokens"] = int(len(train_ids))
            r["bytes_per_val_token"] = round(len(val_bytes) / len(val_ids), 3)
            results.append(r)
            print(json.dumps(r, ensure_ascii=False))
            with open(os.path.join(HERE, "results.json"), "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
    print("done ->", os.path.join(HERE, "results.json"))


if __name__ == "__main__":
    main()

