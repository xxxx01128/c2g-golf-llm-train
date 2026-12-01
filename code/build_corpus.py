"""构建微型验证台用的语料：把官方 repo 里的英文文档/训练日志拼成一份 ~1.5MB 的纯文本。

为什么用本地语料：参数高尔夫正式赛的 FineWeb 需要联网下载，评测环境禁止联网。
本地验证只能换成「同分布的小规模英文技术文本」，这一点必须在报告里如实标注。
"""
import os, sys, json, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "code" / "data"
OUT.mkdir(parents=True, exist_ok=True)

SRC = ROOT / "reference_parameter_golf" / "parameter-golf-main"

def collect():
    exts = {".md", ".txt", ".py", ".json"}
    items = []
    for p in sorted(SRC.rglob("*")):
        if p.is_file() and p.suffix in exts and p.stat().st_size > 200:
            if "data/" in p.as_posix() and p.suffix == ".json":
                continue
            items.append(p)
    return items

def main(cap_bytes=1_500_000):
    chunks, total = [], 0
    for p in collect():
        try:
            t = p.read_text("utf-8", errors="ignore")
        except Exception:
            continue
        t = t.replace("\r", "\n")
        chunks.append(f"\n\n# --- {p.name} ---\n\n" + t)
        total += len(t.encode("utf-8"))
        if total >= cap_bytes * 1.5:
            break
    text = "".join(chunks)[: int(cap_bytes * 1.6)]
    raw = text.encode("utf-8", errors="ignore")[:cap_bytes]
    split = int(len(raw) * 0.9)
    (OUT / "train.bin").write_bytes(raw[:split])
    (OUT / "val.bin").write_bytes(raw[split:])
    meta = {"total_bytes": len(raw), "train_bytes": split, "val_bytes": len(raw) - split,
            "source": "reference_parameter_golf (openai/parameter-golf mirror) 文档与训练日志"}
    (OUT / "corpus_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), "utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1_500_000)
