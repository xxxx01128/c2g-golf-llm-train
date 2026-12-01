"""用纯 Python 画消融条形图（带误差棒），输出 figures/ablation.svg，无需 matplotlib。"""
import json, os

d = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(d, "summary.json"), encoding="utf-8") as f:
    s = json.load(f)

META = [
    ("baseline", "E00 基线", "#4a6fa5"),
    ("bpe768", "E01 +BPE-768", "#4a6fa5"),
    ("muon", "E02 +Muon", "#4a6fa5"),
    ("parallel", "E03 +并行残差", "#4a6fa5"),
    ("recur", "E04 +深度递归", "#b5482f"),
    ("combo", "E05 全组合", "#2f7d5a"),
    ("combo_norecur", "E06 组合−递归", "#2f7d5a"),
    ("combo_noparallel", "E07 组合−并行", "#4a6fa5"),
]
rows = [(k, lab, c, s[k]["mean_pre"], s[k]["std_pre"]) for k, lab, c in META]

W, H = 1000, 560
L, R, T, B = 190, 80, 78, 60
pw, ph = W - L - R, H - T - B
x0, x1 = 3.42, 3.78


def scale(v):
    v = max(x0, min(x1, v))
    return L + (v - x0) / (x1 - x0) * pw


parts = [
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="Segoe UI, Microsoft YaHei, sans-serif">',
    f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
    f'<text x="24" y="36" font-size="20" font-weight="600" fill="#1a1a1a">C2G 代理消融：单组件 val_bpb（量化前，越低越好）</text>',
    f'<text x="24" y="54" font-size="12.5" fill="#777">纯 numpy 微型验证台 · 8 配置 × 3 seed · 1.5MB 语料 · 400 步 · 横轴截断至 3.42–3.78（绿色组合真实值 1.98–2.01，见标注）</text>',
    f'<text x="24" y="72" font-size="11.5" fill="#999">绝对 BPB 与官方 1.1x 不可比，只验证组件方向与交互</text>',
]
for v in [3.45, 3.50, 3.55, 3.60, 3.65, 3.70, 3.75]:
    x = scale(v)
    parts.append(f'<line x1="{x:.1f}" y1="{T}" x2="{x:.1f}" y2="{T+ph}" stroke="#eeeeee"/>')
    parts.append(f'<text x="{x:.1f}" y="{T+ph+18}" font-size="11" fill="#aaaaaa" text-anchor="middle">{v:.2f}</text>')

bh = ph / len(rows) * 0.52
for i, (k, lab, color, m, sd) in enumerate(rows):
    y = T + ph / len(rows) * (i + 0.5)
    if m < x0:
        parts.append(f'<rect x="{L}" y="{y-bh/2:.1f}" width="6" height="{bh:.1f}" fill="{color}" rx="2"/>')
        parts.append(f'<text x="{L+12}" y="{y+5:.1f}" font-size="12.5" fill="{color}" font-weight="600">{m:.4f} ± {sd:.4f}  ←</text>')
    else:
        parts.append(f'<rect x="{L}" y="{y-bh/2:.1f}" width="{scale(m)-L:.1f}" height="{bh:.1f}" fill="{color}" rx="3"/>')
        parts.append(f'<line x1="{scale(m-sd):.1f}" y1="{y}" x2="{scale(m+sd):.1f}" y2="{y}" stroke="#333" stroke-width="1.5"/>')
        parts.append(f'<line x1="{scale(m-sd):.1f}" y1="{y-4}" x2="{scale(m-sd):.1f}" y2="{y+4}" stroke="#333"/>')
        parts.append(f'<line x1="{scale(m+sd):.1f}" y1="{y-4}" x2="{scale(m+sd):.1f}" y2="{y+4}" stroke="#333"/>')
        parts.append(f'<text x="{scale(m)+14:.1f}" y="{y+5:.1f}" font-size="12" fill="#333">{m:.3f} ± {sd:.3f}</text>')
    parts.append(f'<text x="{L-10}" y="{y+5:.1f}" font-size="12.5" fill="#333" text-anchor="end">{lab}</text>')

parts.append(f'<text x="24" y="{H-16}" font-size="12" fill="#777">读法：E01/E02 为强杠杆（22σ / 13σ）；E03 单独几乎测不出，但 E07 显示它在组合中值 −0.075（3.5σ）——单变量会误判；E04 为负结果，促使正式脚本改用 35% 解锁调度。</text>')
parts.append("</svg>")
os.makedirs(os.path.join(d, "..", "figures"), exist_ok=True)
with open(os.path.join(d, "..", "figures", "ablation.svg"), "w", encoding="utf-8") as f:
    f.write("\n".join(parts))
print("figures/ablation.svg 已生成")
