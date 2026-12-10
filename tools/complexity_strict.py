"""Model complexity under the strict per-target protocol (one RGB-D-IR triplet, test time).

Same timing and FLOP protocol as tools/complexity_ours.py (torch.utils.flop_counter, fp32, batch 1, GPU, early exit
after the deepest block each modality uses). Readouts:
  search, per target  : one head, the per-target selected blocks (C, P, S, W), reported for each target
  uniform, per target : one head, one block shared by the three modalities, chosen per target
  fixed12             : one head, all modalities at block 12
  fixed4              : four heads at blocks 3, 6, 9, 12, logits averaged
Also: head training time for each per-target search configuration on the three sources of that target.

Usage (from the LSTS folder, with the GPU free):  python tools/complexity_strict.py
Writes results/block_strict/complexity_strict.json
"""
import json
import os
import sys
import time

import clip
import torch
from torch.utils.flop_counter import FlopCounterMode

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from lsts.templates import MODALITIES  # noqa: E402
from block_search_permod import load_split, feat, probe, dev  # noqa: E402
from strict_protocols import selections  # noqa: E402

torch.manual_seed(0)
cm = clip.load("ViT-B/16", device="cpu", jit=False)[0].float().to(dev).eval()
v = cm.visual
n_vis = sum(p.numel() for p in v.parameters())
OUT = os.path.join(os.path.dirname(ROOT), "results", "block_strict")

sel = selections()
READOUTS = {}
for t in "CPSW":
    s = sel[t]["search"]
    READOUTS[f"search {t} {s}"] = {"rgb": [s[0]], "depth": [s[1]], "ir": [s[2]]}
    b = sel[t]["uniform"]
    READOUTS[f"uniform {t} ({b})"] = {"rgb": [b], "depth": [b], "ir": [b]}
READOUTS["fixed12 (12)"] = {"rgb": [12], "depth": [12], "ir": [12]}
READOUTS["fixed4 (3,6,9,12)"] = {"rgb": [3, 6, 9, 12], "depth": [3, 6, 9, 12], "ir": [3, 6, 9, 12]}


@torch.no_grad()
def infer(x, need):
    out = []
    for i, m in enumerate(MODALITIES):
        xm = x[i]
        L = max(need[m])
        t = v.conv1(xm).flatten(2).permute(0, 2, 1)
        t = v.ln_pre(torch.cat([v.class_embedding.expand(len(xm), 1, -1), t], 1) + v.positional_embedding)
        for l, blk in enumerate(v.transformer.resblocks, 1):
            if l > L:
                break
            t = blk(t.permute(1, 0, 2)).permute(1, 0, 2)
            if l in need[m]:
                out.append(t[:, 1:].mean(1))
    return torch.cat(out, 1)


x = torch.randn(len(MODALITIES), 1, 3, 224, 224, device=dev)
res = {}
for name, need in READOUTS.items():
    with FlopCounterMode(display=False) as fc:
        infer(x, need)
    flops = fc.get_total_flops()
    for _ in range(20):
        infer(x, need)
    torch.cuda.synchronize()
    t0 = time.time()
    n = 200
    for _ in range(n):
        infer(x, need)
    torch.cuda.synchronize()
    fps = n / (time.time() - t0)
    n_heads = len(need["rgb"])
    res[name] = {"GFLOPs": flops / 1e9, "heads": n_heads, "params": n_heads * (3 * 768 + 1), "triplets_per_s": fps}
    print(f"{name}: {flops / 1e9:.2f} GFLOPs, {n_heads} head(s), {fps:.1f} triplets/s", flush=True)

# head training time for each per-target search configuration (three sources of that target, cached features)
head_t = {}
for t in "CPSW":
    srcs = [d for d in "CPSW" if d != t]
    Xs, ys = [], []
    for d in srcs:
        Xd, yd = load_split(d, "train")
        Xs.append(feat(Xd, sel[t]["search"]))
        ys.append(torch.from_numpy(yd).to(dev))
    tr, ytr = torch.cat(Xs), torch.cat(ys)
    probe(tr, ytr, tr[:1])
    torch.cuda.synchronize()
    t0 = time.time()
    probe(tr, ytr, tr[:1])
    torch.cuda.synchronize()
    head_t[t] = {"seconds": time.time() - t0, "triplets": len(ytr)}
    print(f"head training, target {t}: {head_t[t]['seconds']:.2f} s on {len(ytr)} triplets", flush=True)

res["_encoder_params_M"] = n_vis / 1e6
res["_head_training"] = head_t
os.makedirs(OUT, exist_ok=True)
json.dump(res, open(os.path.join(OUT, "complexity_strict.json"), "w"), indent=1, default=float)
print("saved", flush=True)
