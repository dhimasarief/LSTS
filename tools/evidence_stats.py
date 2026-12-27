"""Evidence statistics of LaTRA over ALL test images (quantifies the maps of tools/evidence_maps.py).

The method of tools/layer_hter.py --zs (lambda 1e-3): per layer l in 3, 6, 9, 12 and modality m the average of the 196 patch
tokens after block l, plus the zero-shot live - spoof text score c_m; standardized; one class-balanced L2 logistic head per
layer; the four scores averaged.  Because each head is linear in the patch AVERAGE, the final score splits exactly into
  g = sum_m sum_i  P[m, i]  +  sum_m  T[m]  +  b,
  P[m, i] = 1/4 sum_l (1/196) w_{l,m}^T (h_{l,m,i} - mu_{l,m}) / sd_{l,m}     (patch i of modality m)
  T[m]    = 1/4 sum_l w_{l,m,text} (c_m - mu) / sd                            (text-score term)
  b       = 1/4 sum_l b_l
(the check |g - sum| is printed).  For every sub-protocol, one spoof image of the target TEST split is drawn at random
(seed 0, not hand-picked; visualization only, nothing is selected).  Writes paper/figures/evidence/*.png and
paper/figures/fig7_evidence.tex.  Red = pushes towards live, blue = towards spoof; one colour scale per sample (all
modalities), so the three maps of a sample are comparable.
"""
import os, sys
import clip, numpy as np, torch, torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from latra.data import CLIP_MEAN, CLIP_STD, MultiModalFAS, load_paths_config
from latra.templates import MODALITIES

dev, LAYERS, DS, LAM = "cuda", (3, 6, 9, 12), "CPSW", 1e-3
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 0                      # smoke test: images per train split
torch.manual_seed(0)
NOUN = {"rgb": "a photo", "depth": "a depth map", "ir": "an infrared image"}           # as tools/layer_hter.py
LIVE = ("a real human face", "a live person in front of the camera", "a genuine face with natural skin", "a three-dimensional face of a living person", "a bare face without any covering")
SPOOF = ("a face printed on paper", "a face shown on a screen", "a person wearing a mask", "a fake face made of plastic or silicone", "a flat picture of a face held in front of the camera")
cm = clip.load("ViT-B/16", device="cpu", jit=False)[0].float().to(dev).eval(); v = cm.visual
with torch.no_grad():
    enc = lambda m, ps: F.normalize(cm.encode_text(clip.tokenize([f"{NOUN[m]} of {p}." for p in ps]).to(dev)), dim=-1)
    TXT = {m: enc(m, LIVE).mean(0) - enc(m, SPOOF).mean(0) for m in MODALITIES}


@torch.no_grad()
def forward(x, m):
    """-> {layer: patch tokens [B, 196, 768]}, text score [B]"""
    t = v.conv1(x).flatten(2).permute(0, 2, 1)
    t = v.ln_pre(torch.cat([v.class_embedding.expand(len(x), 1, -1), t], 1) + v.positional_embedding); toks = {}
    for l, b in enumerate(v.transformer.resblocks, 1):
        t = b(t.permute(1, 0, 2)).permute(1, 0, 2)
        if l in LAYERS: toks[l] = t[:, 1:]
    out = v.ln_post(t[:, 0]) @ v.proj
    return toks, (out / out.norm(dim=-1, keepdim=True)) @ TXT[m]


cfg, bench = load_paths_config(os.path.join(ROOT, "configs", "paths.json")), os.path.join(ROOT, "MMDG-Benchmark")
X, Y = {}, {}
for d in DS:
    ds = MultiModalFAS(d, "train", cfg, bench)
    if LIMIT: ds = torch.utils.data.Subset(ds, np.random.default_rng(0).permutation(len(ds))[:LIMIT].tolist())
    ft, ys = {l: [] for l in LAYERS}, []
    for x, y, _ in DataLoader(ds, 64, num_workers=7):
        ys.append(y); R = {m: forward(x[m].to(dev), m) for m in MODALITIES}
        for l in LAYERS: ft[l].append(torch.cat([torch.cat([R[m][0][l].mean(1), R[m][1][:, None]], 1) for m in MODALITIES], 1).half().cpu())
    X[d], Y[d] = {l: torch.cat(ft[l]).float() for l in LAYERS}, torch.cat(ys)
    print(f"{d}: {len(Y[d])} train images", flush=True)


def fit(tr, y):
    """tools/layer_hter.py probe(): returns w [D+1], mu, sd"""
    mu, sd = tr.mean(0), tr.std(0) + 1e-6; z = (tr - mu) / sd
    w = torch.zeros(tr.shape[1] + 1, device=dev, requires_grad=True)
    wt = torch.where(y == 1, 0.5 / (y == 1).float().mean(), 0.5 / (y == 0).float().mean())
    opt = torch.optim.LBFGS([w], max_iter=100, line_search_fn="strong_wolfe")
    def f():
        opt.zero_grad(); o = F.binary_cross_entropy_with_logits(z @ w[1:] + w[0], y.float(), weight=wt) + LAM * (w[1:] ** 2).sum(); o.backward(); return o
    opt.step(f); return w.detach(), mu, sd



# ---- every test image: exact patch terms P[m] (196) and text terms T[m]; aggregated by class, modality and region
R3 = {"upper": slice(0, 5), "middle": slice(5, 10), "lower": slice(10, 14)}        # rows of the 14x14 grid (upper ~ eyes)
cmask = torch.zeros(14, 14, dtype=torch.bool); cmask[3:11, 3:11] = True               # central 8x8 patches vs border
OUT = os.path.join(ROOT, "outputs", "figures", "evidence_avg"); os.makedirs(OUT, exist_ok=True)
TLIM = int(sys.argv[2]) if len(sys.argv) > 2 else 0
S = {}
for t in "WSPC":
    s = [d for d in DS if d != t]; y = torch.cat([Y[d] for d in s]).to(dev)
    H = {l: fit(torch.cat([X[d][l] for d in s]).to(dev), y) for l in LAYERS}
    te = MultiModalFAS(t, "test", cfg, bench); grp = []
    for r in te.rows:                                                                  # attack group (CeFA: print/replay vs mask)
        p = r[0][0]; grp.append("mask" if "CeFA-Mask" in p else ("print/replay" if "CeFA-Race" in p else "all"))
    if TLIM: te = torch.utils.data.Subset(te, list(range(0, len(te), max(1, len(te) // TLIM)))[:TLIM])
    acc, n0 = [], 0
    for x, lab, _ in DataLoader(te, 64, num_workers=7):
        Pm, Tm = [], []
        for m_i, m in enumerate(MODALITIES):
            toks, c = forward(x[m].to(dev), m); P = 0; T = 0
            for l in LAYERS:
                w, mu, sd = H[l]; sl = slice(m_i * 769, (m_i + 1) * 769); wm = w[1:][sl] / sd[sl]
                P = P + (((toks[l] - mu[sl][:768]) * wm[:768]).sum(-1) / 196) / len(LAYERS)
                T = T + wm[768] * (c - mu[sl][768]) / len(LAYERS)
            Pm.append(P.cpu()); Tm.append(T.cpu())
        acc.append((torch.stack(Pm, 1), torch.stack(Tm, 1), lab, [grp[i] for i in (te.indices[n0:n0 + len(lab)] if TLIM else range(n0, n0 + len(lab)))]))
        n0 += len(lab)
    P = torch.cat([a[0] for a in acc]); T = torch.cat([a[1] for a in acc]); lab = torch.cat([a[2] for a in acc]).numpy(); G = np.array(sum([a[3] for a in acc], []))
    S[t] = (P, T, lab, G); print(f"{t}: {len(lab)} test images", flush=True)

print("\n== Mean evidence per test image (patch-term sum and text term), by target, class and modality; live > 0, spoof < 0 desired")
for t in "WSPC":
    P, T, lab, G = S[t]
    for k, nm in ((1, "live"), (0, "spoof")):
        i = lab == k
        print(f"{t} {nm:5s} n={i.sum():5d} | " + " | ".join(f"{m:5s} patches {P[i, j].sum(-1).mean():+6.2f} text {T[i, j].mean():+5.2f}" for j, m in enumerate(MODALITIES))
              + f" | |text|/|patches| {T[i].abs().mean() / P[i].sum(-1).abs().mean():.3f}", flush=True)

print("\n== Spatial distribution: mean summed patch evidence per region (rows of the 14x14 grid: upper 0-4 ~ eyes, middle 5-9, lower 10-13; centre 8x8 vs border)")
print("   and live - spoof difference of the region (larger = region separates the classes more)")
for t in "WSPC":
    P, T, lab, G = S[t]; P = P.view(len(P), 3, 14, 14)
    for j, m in enumerate(MODALITIES):
        reg = {k: P[:, j, v].sum((-1, -2)) for k, v in R3.items()}
        reg["centre"] = P[:, j][:, cmask].sum(-1); reg["border"] = P[:, j][:, ~cmask].sum(-1)
        print(f"{t} {m:5s} " + "  ".join(f"{k} live {reg[k][lab == 1].mean():+6.2f} spoof {reg[k][lab == 0].mean():+6.2f} diff {reg[k][lab == 1].mean() - reg[k][lab == 0].mean():+6.2f}" for k in reg), flush=True)

print("\n== CASIA-CeFA by attack group (PSW->C): mean RGB evidence per region, spoof images")
P, T, lab, G = S["C"]; P = P.view(len(P), 3, 14, 14)
for g in ("print/replay", "mask"):
    i = (lab == 0) & (G == g)
    if i.sum(): print(f"C {g:12s} n={i.sum():5d} " + "  ".join(f"{k} {P[i, 0][:, v].sum((-1, -2)).mean():+6.2f}" for k, v in R3.items()), flush=True)
i = lab == 1; print(f"C {'live':12s} n={i.sum():5d} " + "  ".join(f"{k} {P[i, 0][:, v].sum((-1, -2)).mean():+6.2f}" for k, v in R3.items()), flush=True)

# average maps (live, spoof) per target and modality, one colour scale per target
for t in "WSPC":
    P, T, lab, G = S[t]; P = P.view(len(P), 3, 14, 14)
    M = {k: P[lab == k].mean(0) for k in (0, 1)}; vmax = float(max(M[0].abs().max(), M[1].abs().max()))
    for k, nm in ((1, "live"), (0, "spoof")):
        for j, m in enumerate(MODALITIES):
            mp = F.interpolate((M[k][j] / vmax).view(1, 1, 14, 14), size=224, mode="nearest")[0, 0].numpy()
            ov = np.zeros((224, 224, 3)); ov[..., 0] = np.clip(mp, 0, 1); ov[..., 2] = np.clip(-mp, 0, 1); ov += 0.15 * (1 - np.abs(mp))[..., None]
            Image.fromarray((np.clip(ov, 0, 1) * 255).astype("uint8")).save(os.path.join(OUT, f"{t}_{m}_{nm}.png"))
np.savez(os.path.join(OUT, "evidence_stats.npz"), **{f"{t}_{k}": (S[t][0].numpy() if k == "P" else S[t][1].numpy() if k == "T" else S[t][2]) for t in "WSPC" for k in ("P", "T", "y")})
print("wrote paper/figures/evidence_avg/", flush=True)
