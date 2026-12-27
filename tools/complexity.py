"""Model complexity and inference speed of our method (as MMDG++ Table XI), test time, one RGB-D-IR triplet.

Inference = frozen CLIP ViT-B/16 image encoder on RGB, depth and IR; per layer 3, 6, 9, 12 the patch average of each modality
and its zero-shot live - spoof text score; four linear heads; scores averaged.  The text embeddings are computed once,
offline, so the text encoder costs nothing per image (its size is reported separately).
FLOPs: torch.utils.flop_counter (counts 2 FLOPs per multiply-add); fp32; batch 1.  FPS: fp32, batch 1, after warm-up.
"""
import os, sys, time
import clip, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from latra.templates import MODALITIES
dev = "cuda"; LAYERS = (3, 6, 9, 12); torch.manual_seed(0)
cm = clip.load("ViT-B/16", device="cpu", jit=False)[0].float().to(dev).eval(); v = cm.visual
n_vis = sum(p.numel() for p in v.parameters()); n_all = sum(p.numel() for p in cm.parameters())
heads = nn.ModuleList(nn.Linear(len(MODALITIES) * 769, 1) for _ in LAYERS).to(dev)        # 768 patch average + 1 text score
n_train = sum(p.numel() for p in heads.parameters())
direc = F.normalize(torch.randn(len(MODALITIES), 512, device=dev), dim=-1)                # stands for the offline text directions
mu, sd = torch.zeros(len(LAYERS), len(MODALITIES) * 769, device=dev), torch.ones(len(LAYERS), len(MODALITIES) * 769, device=dev)


@torch.no_grad()
def infer(x):
    """x: [3 modalities, B, 3, 224, 224] -> [B] live score"""
    f = {l: [] for l in LAYERS}
    for i, xm in enumerate(x):
        t = v.conv1(xm).flatten(2).permute(0, 2, 1)
        t = v.ln_pre(torch.cat([v.class_embedding.expand(len(xm), 1, -1), t], 1) + v.positional_embedding); pm = {}
        for l, b in enumerate(v.transformer.resblocks, 1):
            t = b(t.permute(1, 0, 2)).permute(1, 0, 2)
            if l in LAYERS: pm[l] = t[:, 1:].mean(1)
        s = F.normalize(v.ln_post(t[:, 0]) @ v.proj, dim=-1) @ direc[i]
        for l in LAYERS: f[l].append(torch.cat([pm[l], s[:, None]], 1))
    return torch.stack([h((torch.cat(f[l], 1) - mu[k]) / sd[k]).squeeze(-1) for k, (l, h) in enumerate(zip(LAYERS, heads))], 1).mean(1)


x = torch.randn(len(MODALITIES), 1, 3, 224, 224, device=dev)
with FlopCounterMode(display=False) as fc:
    infer(x)
flops = fc.get_total_flops()
for _ in range(20): infer(x)
torch.cuda.synchronize(); t0 = time.time(); n = 200
for _ in range(n): infer(x)
torch.cuda.synchronize(); fps = n / (time.time() - t0)
print(f"GPU {torch.cuda.get_device_name(0)}, torch {torch.__version__}, fp32, batch 1 (one RGB-D-IR triplet)")
print(f"FLOPs per triplet: {flops / 1e9:.2f} G  (= {flops / 2e9:.2f} G multiply-adds)")
print(f"Params: CLIP image encoder {n_vis / 1e6:.2f} M (frozen); full CLIP incl. text encoder {n_all / 1e6:.2f} M (text used offline only)")
print(f"Trainable params: {n_train} ({n_train / 1e6:.4f} M) = 4 heads x ({len(MODALITIES)} x 769 + 1)")
print(f"Inference speed: {fps:.1f} triplets/s")

# ---- training cost of the four heads on the largest training set (CPS -> W: 4800 + 1090 + 6297 = 12187 images), as
# tools/layer_hter.py probe(): standardize, class-balanced L2 logistic regression (lambda 1e-3), L-BFGS max_iter=100.
n, d = 4800 + 1090 + 6297, len(MODALITIES) * 769
g = torch.Generator(device=dev).manual_seed(0); ytr = (torch.rand(n, generator=g, device=dev) < 0.2).float()
def fit(tr):
    tr = (tr - tr.mean(0)) / (tr.std(0) + 1e-6); w = torch.zeros(d + 1, device=dev, requires_grad=True)
    wt = torch.where(ytr == 1, 0.5 / (ytr == 1).float().mean(), 0.5 / (ytr == 0).float().mean())
    opt = torch.optim.LBFGS([w], max_iter=100, line_search_fn="strong_wolfe")
    def f():
        opt.zero_grad(); z = F.binary_cross_entropy_with_logits(tr @ w[1:] + w[0], ytr, weight=wt) + 1e-3 * (w[1:] ** 2).sum(); z.backward(); return z
    opt.step(f); return opt.state[w]["n_iter"]
feats = [torch.randn(n, d, generator=g, device=dev) + 0.5 * ytr[:, None] * torch.randn(d, generator=g, device=dev) for _ in LAYERS]
fit(feats[0]); torch.cuda.synchronize(); t0 = time.time(); its = [fit(x) for x in feats]; torch.cuda.synchronize()
print(f"Training the four heads on {n} feature vectors (synthetic, same size as CPS->W): {time.time() - t0:.2f} s, L-BFGS iterations {its}")
