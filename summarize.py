"""把 results.json 汇总成 markdown 表格（均值 ± 标准差、相对基线的差值、量化损失）。"""
import json, os, statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
res = json.load(open(os.path.join(HERE, "results.json"), encoding="utf-8"))

by = {}
for r in res:
    by.setdefault(r["run"], []).append(r)

order = ["baseline", "bpe768", "muon", "parallel", "recur", "combo", "combo_norecur", "combo_noparallel"]
label = {
    "baseline": "E00 基线（byte + AdamW + 串行残差）",
    "bpe768": "E01 + BPE-768 词表",
    "muon": "E02 + Muon（Newton–Schulz）",
    "parallel": "E03 + 并行残差",
    "recur": "E04 + 深度递归（末层二跑）",
    "combo": "E05 全组合（BPE+Muon+并行+递归）",
    "combo_norecur": "E06 组合 − 深度递归",
    "combo_noparallel": "E07 组合 − 并行残差",
}

rows, summary = [], {}
base = by.get("baseline", [])
base_mean = st.mean([r["val_bpb_pre_quant"] for r in base]) if base else None

for k in order:
    if k not in by:
        continue
    rs = by[k]
    pre = [r["val_bpb_pre_quant"] for r in rs]
    post = [r["val_bpb_post_int6"] for r in rs]
    m, s = st.mean(pre), (st.stdev(pre) if len(pre) > 1 else 0.0)
    mp, sp = st.mean(post), (st.stdev(post) if len(post) > 1 else 0.0)
    delta = (m - base_mean) if base_mean is not None else 0.0
    tokens = rs[0]["train_tokens"]
    bpt = rs[0]["bytes_per_val_token"]
    summary[k] = {"mean_pre": round(m, 4), "std_pre": round(s, 4),
                  "mean_post": round(mp, 4), "std_post": round(sp, 4),
                  "delta_vs_base": round(delta, 4), "seeds": [r["seed"] for r in rs],
                  "train_tokens": tokens, "bytes_per_token": bpt,
                  "wallclock_s": [r["wallclock_s"] for r in rs],
                  "artifact_bytes": [r["artifact_bytes"] for r in rs]}
    rows.append((label[k], m, s, delta, mp, sp, len(rs)))

print("| 配置 | seed 数 | val_bpb（量化前） | 相对基线 Δ | val_bpb（int6 后） |")
print("|---|---|---|---|---|")
for lab, m, s, d, mp, sp, n in rows:
    print(f"| {lab} | {n} | {m:.4f} ± {s:.4f} | {d:+.4f} | {mp:.4f} ± {sp:.4f} |")

json.dump(summary, open(os.path.join(HERE, "summary.json"), "w"), indent=2, ensure_ascii=False)
print("\n[summary.json 已写出]")
