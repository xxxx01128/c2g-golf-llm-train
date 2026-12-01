"""独立验证 artifact：不需要训练，直接解包 → 还原权重 → 重算 BPB，与 eval_record.json 对齐。

用法：python verify_artifact.py
"""
import os, sys, json, zlib, struct
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mini_gpt as G

ROOT = os.path.dirname(HERE)
PATH = os.path.join(ROOT, "artifact", "刘衡慧_C2G_artifact.bin")

raw = open(PATH, "rb").read()
assert raw[:4] == b"C2GP", "magic 不对"
hlen = struct.unpack("<I", raw[4:8])[0]
header = json.loads(raw[8:8 + hlen])
body = raw[8 + hlen:]
files = {}
for f in header["files"]:
    files[f["name"]] = zlib.decompress(body[f["offset"]:f["offset"] + f["size"]])
man = json.loads(files["manifest.json"])
print(f"[verify] artifact {len(raw)} bytes, {len(files)} 段, sha256 前缀 {__import__('hashlib').sha256(raw).hexdigest()[:16]}")

shapes = {k: tuple(v) for k, v in man["tensor_shapes"].items()}
wd = {}
for name, shape in shapes.items():
    b = files[f"w/{name}.z"]
    if man["quant"].get(name, 16) == 16:
        wd[name] = np.frombuffer(b, dtype=np.float16).astype(np.float32).reshape(shape)
    else:
        n = shape[0] * shape[1]
        q = np.frombuffer(b[:n], dtype=np.int8).astype(np.float32).reshape(shape)
        scale = np.frombuffer(b[n:], dtype=np.float32).reshape(shape[0], 1)
        wd[name] = q * scale

cfg = G.Config(**{k: v for k, v in man["config"].items() if k != "tokenizer"})
model = G.GPT(cfg, seed=man["seed"])
model.set_weights(wd)

merges = [tuple(m) for m in man["tokenizer_merges"]]
tok = G.BPETokenizer(merges)
val_bytes = open(os.path.join(HERE, "data", "val.bin"), "rb").read()
val_ids = tok.encode(val_bytes)
bpt = np.nan_to_num(tok.bytes_per_token, nan=2.5)
bpb, n_win, n_tok = G.eval_bpb(model, val_ids, bpt, cfg.seq_len, batch=16, max_windows=64, seed=man["seed"])
rec = json.load(open(os.path.join(ROOT, "artifact", "eval_record.json"), encoding="utf-8"))
print(f"[verify] 重算 val_bpb = {bpb:.5f}  记录值 = {rec['val_bpb_post_int6']:.5f}  "
      f"差 {abs(bpb - rec['val_bpb_post_int6']):.6f}")
print(f"[verify] windows={n_win} tokens={n_tok}  bytes={len(raw)}  限 {rec['artifact_limit_bytes']}")
assert abs(bpb - rec["val_bpb_post_int6"]) < 1e-4, "重算与记录不一致"
print("[verify] PASS：artifact 可独立还原并复现同分")
