"""Backbone ablation (as MMDG++ Table X): the simple heads w/o text on other frozen ViT-B/16 backbones.

Per layer 3, 6, 9, 12 and modality: average of the 196 patch tokens after that block; RGB / depth / IR concatenated; one
class-balanced L2 logistic regression per layer (L-BFGS, as tools/layer_hter.py); scores averaged.  Protocol 1.
  clip : CLIP ViT-B/16 (OpenAI), the backbone of our method; must reproduce tools/layer_hter.py "no map" (5.93)
  vit  : ViT-B/16, ImageNet-21k pre-trained and ImageNet-1k fine-tuned (Dosovitskiy et al.), timm orig_in21k_ft_in1k
  dino : DINO ViT-B/16, self-supervised on ImageNet (Caron et al.)
  clip-l14 : CLIP ViT-L/14 (OpenAI), 24 blocks; read at blocks 6, 12, 18, 24 (the same relative depths as 3, 6, 9, 12)
  siglip : SigLIP ViT-B/16 (Zhai et al., ICCV 2023; open_clip "ViT-B-16-SigLIP", webli), no class token: average of all 196 tokens;
           needs open_clip_torch, timm and transformers (see requirements.txt)
With a CLIP or SigLIP backbone the full LSTS (four heads + zero-shot live - spoof text score per modality, prompts of tools/layer_hter.py) is also reported.
Weights in weights/ (downloaded from the official DINO site and the timm Hugging Face hub); loaded with weights_only=True.
Usage: python tools/backbone_heads.py --backbone vit [--limit N]
"""
import argparse, os, sys
import clip, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from lsts.data import CLIP_MEAN, CLIP_STD, MultiModalFAS, load_paths_config
from lsts.metrics import evaluate
from lsts.templates import MODALITIES

ap = argparse.ArgumentParser(); ap.add_argument("--backbone", required=True, choices=["clip", "vit", "dino", "clip-l14", "siglip"])
ap.add_argument("--limit", type=int, default=0); ap.add_argument("--lam", type=float, default=1e-3); a = ap.parse_args(); dev = "cuda"; torch.manual_seed(0)
LAYERS, DS = ((6, 12, 18, 24) if a.backbone == "clip-l14" else (3, 6, 9, 12)), "CPSW"


class Block(nn.Module):
    def __init__(self, d=768, h=12):
        super().__init__(); self.h = h
        self.norm1, self.norm2 = nn.LayerNorm(d, eps=1e-6), nn.LayerNorm(d, eps=1e-6)
        self.attn = nn.Module(); self.attn.qkv, self.attn.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Module(); self.mlp.fc1, self.mlp.fc2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.attn.qkv(self.norm1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        x = x + self.attn.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, T, D))
        return x + self.mlp.fc2(F.gelu(self.mlp.fc1(self.norm2(x))))


class ViT(nn.Module):
    """timm / DINO ViT-B/16 layout (same state-dict keys)"""
    def __init__(self):
        super().__init__()
        self.patch_embed = nn.Module(); self.patch_embed.proj = nn.Conv2d(3, 768, 16, 16)
        self.cls_token, self.pos_embed = nn.Parameter(torch.zeros(1, 1, 768)), nn.Parameter(torch.zeros(1, 197, 768))
        self.blocks = nn.ModuleList(Block() for _ in range(12)); self.norm = nn.LayerNorm(768, eps=1e-6)

    def forward(self, x):
        x = self.patch_embed.proj(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls_token.expand(len(x), -1, -1), x], 1) + self.pos_embed; out = {}
        for l, b in enumerate(self.blocks, 1):
            x = b(x)
            if l in LAYERS: out[l] = x[:, 1:].mean(1)
        return out


NOUN = {"rgb": "a photo", "depth": "a depth map", "ir": "an infrared image"}          # as tools/layer_hter.py
LIVE = ("a real human face", "a live person in front of the camera", "a genuine face with natural skin", "a three-dimensional face of a living person", "a bare face without any covering")
SPOOF = ("a face printed on paper", "a face shown on a screen", "a person wearing a mask", "a fake face made of plastic or silicone", "a flat picture of a face held in front of the camera")
TEXT = a.backbone.startswith("clip") or a.backbone == "siglip"
if a.backbone == "siglip":
    import open_clip
    sm = open_clip.create_model_and_transforms("ViT-B-16-SigLIP", pretrained="webli")[0].float().to(dev).eval(); tok = open_clip.get_tokenizer("ViT-B-16-SigLIP"); tr_ = sm.visual.trunk
    with torch.no_grad():
        enc = lambda m, ps: F.normalize(sm.encode_text(tok([f"{NOUN[m]} of {p}." for p in ps]).to(dev)), dim=-1)
        TXT = {m: enc(m, LIVE).mean(0) - enc(m, SPOOF).mean(0) for m in MODALITIES}
    def tokens(x, m=None):
        t = tr_.norm_pre(tr_.patch_drop(tr_._pos_embed(tr_.patch_embed(x)))); out = {}
        for l, b in enumerate(tr_.blocks, 1):
            t = b(t)
            if l in LAYERS: out[l] = t.mean(1)
        out["text"] = F.normalize(sm.encode_image(x), dim=-1) @ TXT[m]
        return out
    MEAN, STD = (0.5,) * 3, (0.5,) * 3
elif TEXT:
    cmod = clip.load({"clip": "ViT-B/16", "clip-l14": "ViT-L/14"}[a.backbone], device="cpu", jit=False)[0].float().to(dev).eval(); v = cmod.visual
    with torch.no_grad():
        enc = lambda m, ps: F.normalize(cmod.encode_text(clip.tokenize([f"{NOUN[m]} of {p}." for p in ps]).to(dev)), dim=-1)
        TXT = {m: enc(m, LIVE).mean(0) - enc(m, SPOOF).mean(0) for m in MODALITIES}
    def tokens(x, m=None):
        t = v.conv1(x).flatten(2).permute(0, 2, 1)
        t = v.ln_pre(torch.cat([v.class_embedding.expand(len(x), 1, -1), t], 1) + v.positional_embedding); out = {}
        for l, b in enumerate(v.transformer.resblocks, 1):
            t = b(t.permute(1, 0, 2)).permute(1, 0, 2)
            if l in LAYERS: out[l] = t[:, 1:].mean(1)
        o = v.ln_post(t[:, 0]) @ v.proj; out["text"] = (o / o.norm(dim=-1, keepdim=True)) @ TXT[m]
        return out
    MEAN, STD = CLIP_MEAN, CLIP_STD
else:
    f = {"vit": "vit_base_patch16_224.orig_in21k_ft_in1k.bin", "dino": "dino_vitbase16_pretrain.pth"}[a.backbone]
    net = ViT(); sd = torch.load(os.path.join(ROOT, "weights", f), map_location="cpu", weights_only=True)
    missing, unexpected = net.load_state_dict(sd, strict=False); assert not missing and set(unexpected) <= {"head.weight", "head.bias"}, (missing, unexpected)
    net = net.to(dev).eval(); tokens = net
    MEAN, STD = {"vit": ((0.5,) * 3, (0.5,) * 3), "dino": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))}[a.backbone]   # timm / DINO preprocessing
cm, cs = torch.tensor(CLIP_MEAN, device=dev).view(1, 3, 1, 1), torch.tensor(CLIP_STD, device=dev).view(1, 3, 1, 1)
bm, bs = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1), torch.tensor(STD, device=dev).view(1, 3, 1, 1)

cfg, bench = load_paths_config(os.path.join(ROOT, "configs", "paths.json")), os.path.join(ROOT, "MMDG-Benchmark")
X, Y = {}, {}
with torch.no_grad():
    for d in [x + e for e in ("", "t") for x in DS]:
        ds = MultiModalFAS(d[0], "test" if d.endswith("t") else "train", cfg, bench)
        if a.limit: ds = Subset(ds, np.random.default_rng(0).permutation(len(ds))[:a.limit].tolist())
        ft, ys = {l: [] for l in LAYERS}, []
        for x, y, _ in DataLoader(ds, 64, num_workers=0):      # Windows: worker processes would re-run this script
            ys.append(y); o = {m: (tokens((x[m].to(dev) * cs + cm - bm) / bs, m) if TEXT else tokens((x[m].to(dev) * cs + cm - bm) / bs)) for m in MODALITIES}   # data are CLIP-normalised
            for l in LAYERS:
                ft[l].append(torch.cat([o[m][l] for m in MODALITIES], 1).half().cpu())
                if TEXT: ft.setdefault(("t", l), []).append(torch.cat([torch.cat([o[m][l], o[m]["text"][:, None]], 1) for m in MODALITIES], 1).half().cpu())
        X[d], Y[d] = {l: torch.cat(ft[l]).float().to(dev) for l in ft}, torch.cat(ys).numpy()
        print(f"{d}: {len(Y[d])} images", flush=True)


def probe(tr, ytr, te):
    """identical to tools/layer_hter.py: class-balanced L2 logistic regression, L-BFGS"""
    mu, sd = tr.mean(0), tr.std(0) + 1e-6; tr, te = (tr - mu) / sd, (te - mu) / sd
    w = torch.zeros(tr.shape[1] + 1, device=dev, requires_grad=True)
    wt = torch.where(ytr == 1, 0.5 / (ytr == 1).float().mean(), 0.5 / (ytr == 0).float().mean())
    opt = torch.optim.LBFGS([w], max_iter=100, line_search_fn="strong_wolfe")
    def f():
        opt.zero_grad(); z = F.binary_cross_entropy_with_logits(tr @ w[1:] + w[0], ytr.float(), weight=wt) + a.lam * (w[1:] ** 2).sum(); z.backward(); return z
    opt.step(f); return (te @ w[1:] + w[0]).detach().cpu().numpy()


for nm, key in [("four heads w/o text", lambda l: l)] + ([("four heads + text (LSTS)", lambda l: ("t", l))] if TEXT else []):
    r = []
    for t in DS:
        s_ = [d for d in DS if d != t]; y = torch.from_numpy(np.concatenate([Y[d] for d in s_])).to(dev)
        r.append(evaluate(np.mean([probe(torch.cat([X[d][key(l)] for d in s_]), y, X[t + "t"][key(l)]) for l in LAYERS], 0), Y[t + "t"]))
    print(f"\n== Protocol 1, backbone {a.backbone}, {nm}, layers {LAYERS}, HTER/AUC: C P S W, mean")
    print("  ".join(f"{z['HTER']:5.2f}/{z['AUC']:5.2f}" for z in r), f"  mean {np.mean([z['HTER'] for z in r]):5.2f}/{np.mean([z['AUC'] for z in r]):5.2f}", flush=True)
