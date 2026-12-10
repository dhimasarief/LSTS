"""Model complexity of the three frozen readouts of the paper (one RGB-D-IR triplet, test time), same protocol as tools/complexity.py.

Readouts (blocks 1-based):
  proposed     (rgb 9, depth 1, ir 1)  one head on the 3 x 768 concatenation
  fixed        blocks 3, 6, 9, 12 for every modality, four heads, logits averaged
  uniform      block 9 for every modality, one head
Each modality is run only up to its deepest block (early exit), so the proposed readout never runs blocks 10-12
for RGB and blocks 2-12 for depth and IR.
FLOPs: torch.utils.flop_counter (2 FLOPs per multiply-add), fp32, batch 1.  Speed: fp32, batch 1, after warm-up, GPU.
Head training time: the same probe as tools/block_search_permod.py on the cached features of the largest training set (CPS -> W).
"""
import os, sys, time
import clip, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from lsts.templates import MODALITIES
from block_search_permod import load_split, feat, probe, dev  # noqa: E402

torch.manual_seed(0)
cm = clip.load("ViT-B/16", device="cpu", jit=False)[0].float().to(dev).eval(); v = cm.visual
n_vis = sum(p.numel() for p in v.parameters())

READOUTS = {
    "proposed (9,1,1)": {"rgb": [9], "depth": [1], "ir": [1]},
    "fixed (3,6,9,12)": {"rgb": [3, 6, 9, 12], "depth": [3, 6, 9, 12], "ir": [3, 6, 9, 12]},
    "uniform (9)": {"rgb": [9], "depth": [9], "ir": [9]},
}


@torch.no_grad()
def infer(x, need):
    """x: [3 modalities, 1, 3, 224, 224]; need: {modality: [blocks]} -> live logit (heads not used in timing)"""
    out = []
    for i, m in enumerate(MODALITIES):
        xm = x[i]; L = max(need[m])
        t = v.conv1(xm).flatten(2).permute(0, 2, 1)
        t = v.ln_pre(torch.cat([v.class_embedding.expand(len(xm), 1, -1), t], 1) + v.positional_embedding)
        for l, b in enumerate(v.transformer.resblocks, 1):
            if l > L: break
            t = b(t.permute(1, 0, 2)).permute(1, 0, 2)
            if l in need[m]: out.append(t[:, 1:].mean(1))
    return torch.cat(out, 1)


x = torch.randn(len(MODALITIES), 1, 3, 224, 224, device=dev)
rows = []
for name, need in READOUTS.items():
    with FlopCounterMode(display=False) as fc:
        infer(x, need)
    flops = fc.get_total_flops()
    for _ in range(20): infer(x, need)
    torch.cuda.synchronize(); t0 = time.time(); n = 200
    for _ in range(n): infer(x, need)
    torch.cuda.synchronize(); fps = n / (time.time() - t0)
    n_heads = len(need["rgb"])                       # one head per block of the readout; each reads 3 x 768 + bias
    n_params = n_heads * (len(MODALITIES) * 768 + 1)
    rows.append((name, flops / 1e9, n_params, fps, n_heads))

# head training time on real cached features (CPS -> W training set: C, P, S)
Xs, ys = [], []
for d in ["C", "P", "S"]:
    Xd, yd = load_split(d, "train"); Xs.append(feat(Xd, (9, 1, 1))); ys.append(torch.from_numpy(yd).to(dev))
tr, ytr = torch.cat(Xs), torch.cat(ys)
probe(tr, ytr, tr[:1]); torch.cuda.synchronize(); t0 = time.time(); probe(tr, ytr, tr[:1]); torch.cuda.synchronize()
t_head = time.time() - t0

print(f"GPU {torch.cuda.get_device_name(0)}, torch {torch.__version__}, fp32, batch 1 (one RGB-D-IR triplet)")
print(f"CLIP image encoder: {n_vis / 1e6:.2f} M parameters (frozen)")
for name, gf, npar, fps, nh in rows:
    print(f"{name}: {gf:.2f} GFLOPs, trainable {npar} ({nh} heads), {fps:.1f} triplets/s")
print(f"Head training (proposed readout, {len(ytr)} triplets, one probe): {t_head:.2f} s")
