"""自检：速度 + 有限差分梯度校验。产出 gradcheck_report.json 作为可信性证据。"""
import json, os, time
import numpy as np
import mini_gpt as G

HERE = os.path.dirname(os.path.abspath(__file__))
tb = open(os.path.join(HERE, "data", "train.bin"), "rb").read()
tok = G.ByteTokenizer()
ids = tok.encode(tb)
cfg = G.Config(n_layer=2, n_head=4, n_kv_head=4, d_model=64, mlp_mult=4.0, seq_len=48, vocab=256)
m = G.GPT(cfg, seed=0)
rng = np.random.default_rng(0)
x, y = G.make_batches(ids, 48, 6, rng)

t = time.time()
for _ in range(10):
    logits = m.forward(x)
    loss, _ = G.masked_mean_ce(logits, y)
    for n in m.p.values():
        n.grad = None
    G.backward(loss)
dt = time.time() - t
print("10 steps fwd+bwd: %.2fs  loss %.4f" % (dt, float(loss.data)))

checks = G.gradcheck(m, x, y, k=6, eps=1e-6, seed=1)
mx = max(c["rel_err"] for c in checks)
print("gradcheck max rel err %.3e over %d probes" % (mx, len(checks)))
out = {"step_time_s": round(dt / 10, 3), "max_rel_err": mx,
       "passed": bool(mx < 1e-4), "probes": checks}
json.dump(out, open(os.path.join(HERE, "gradcheck_report.json"), "w"), indent=2)
print(json.dumps({"passed": out["passed"], "max_rel_err": mx}, indent=2))
