"""LSTS experiments on the MMDG benchmark: frozen CLIP ViT-B/16 features (patch average at blocks 3, 6, 9, 12 per modality),
optional zero-shot live - spoof text score per modality (--zs), one class-balanced L2 logistic head per block trained by
full-batch L-BFGS, scores averaged.  Train on the train splits of three datasets, evaluate on the official TEST split of
the fourth (lsts/metrics.py).  Nothing is selected on the test split: every setting that is run is printed, and design
choices use leave-one-source-out validation on the source datasets only.
Main usage (see README.md):  python tools/layer_hter.py --zs            # LOSO validation, Protocols 1, 2, 2+
"""
import argparse, os, sys
import clip, numpy as np, torch, torch.nn.functional as F
from PIL import Image
from scipy.stats import rankdata
from torch.utils.data import DataLoader, Subset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from lsts.data import CLIP_MEAN, CLIP_STD, MultiModalFAS, load_paths_config
from lsts.metrics import evaluate
from lsts.templates import MODALITIES

ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--device", default="cuda")
ap.add_argument("--map4", action="store_true", help="only: no map and grad-ls at all of 3,6,9,12")
ap.add_argument("--p2", action="store_true", help="with --map4: Protocol 2 (none D I DI), heads only")
ap.add_argument("--aug_k", type=int, default=0, help="add K strong-augmented copies of every TRAINING image (shared crop/flip/rotation, per-modality jitter/blur; seed fixed); test images are never augmented")
ap.add_argument("--wpool", action="store_true", help="map as weights: RGB patches averaged with min-max-normalised map weights (one 768-d vector), depth/IR plain average; live/spoof map + controls; P1, P2, P2+ and source-only leave-one-source-out validation")
ap.add_argument("--zeroshot", action="store_true", help="source only: AUC of the zero-shot CLIP live - spoof text score (the score the map is the gradient of) on every TRAIN split, per modality; test splits are not loaded")
ap.add_argument("--zs", action="store_true", help="text as input: each modality's plain patch average + its zero-shot CLIP text score (live - spoof; controls: unrelated-object directions) -> 769 per modality; LOSO, P1, P2, P2+")
ap.add_argument("--p3", action="store_true", help="with --zs: Protocol 3 only (MMDG++ Table IV): train on C,W -> test on P+S test splits pooled, and P,S -> C+W")
ap.add_argument("--nprompts", action="store_true", help="with --zs: text score from the first 1 / 3 / 5 LIVE and SPOOF prompts (MMDG++ Table IX); 0 = no text")
ap.add_argument("--figdata", action="store_true", help="with --zs: data for the paper figures: zero-shot scores per image (npz), L2 sweep (LOSO + P1/P2), per-layer heads, per-modality score share")
ap.add_argument("--lam", type=float, default=1e-3, help="L2 weight of the probe; 1e-3 = lowest source-only LOSO HTER of the text model in the sweep 1e-4..1")
ap.add_argument("--mapctl", action="store_true", help="with --map4: also the unrelated-object maps (grad-obj0/1/2) and the centre prior, at all of 3,6,9,12, plus LOSO")
ap.add_argument("--boot", type=int, default=0, help="with --zs: paired bootstrap over test images (N resamples, per class) of the HTER difference no text - text score")
ap.add_argument("--checks", action="store_true", help="source-only: L-BFGS convergence and per-modality share, no map vs grad-ls; test splits are not loaded")
ap.add_argument("--prompts", default="paper", choices=["paper", "generic"], help="generic: LIVE / SPOOF prompts that name no attack type (leakage check)")
ap.add_argument("--textoff", action="store_true", help="with --zs: heads trained with the text score, text score switched off at TEST time (set to its source mean, i.e. 0 after standardisation); P1 and P2")
ap.add_argument("--extra", action="store_true", help="with --zs --nprompts: reviewer baselines: zero-shot CLIP alone on the test sets, layer-12 probe with / without text, text score on a subset of modalities, LOSO of the ablation rows and of K = 1, 3, 5 prompts")
ap.add_argument("--p2ponly", action="store_true", help="with --zs: run only Protocol 2+")
ap.add_argument("--p2plus", action="store_true", help="with --map4: Protocol 2+ (each training sample's D and IR missing independently with p=0.7, MMDG++ Sec. IV), heads only")
a = ap.parse_args(); dev = a.device; torch.manual_seed(0)
NOUN = {"rgb": "a photo", "depth": "a depth map", "ir": "an infrared image"}
FACE = ("a human face", "the face of a person", "a face with two eyes, a nose and a mouth", "a person looking at the camera", "a human head")
LIVE = ("a real human face", "a live person in front of the camera", "a genuine face with natural skin", "a three-dimensional face of a living person", "a bare face without any covering")
SPOOF = ("a face printed on paper", "a face shown on a screen", "a person wearing a mask", "a fake face made of plastic or silicone", "a flat picture of a face held in front of the camera")
OBJ = ("a red car", "a bowl of fruit", "a wooden chair", "a mountain lake", "a city street", "a guitar", "a bookshelf", "a sailing boat")
DIR = ("face", "ls", "obj0", "obj1", "obj2", "live", "spoof"); SIGNED = {"ls"}; K = 4; LAYERS = (3, 6, 9, 12)
if a.prompts == "generic":                                                          # attack-type-free descriptions
    LIVE = ("a real face", "a live face", "a genuine face", "an authentic face", "a bona fide face")
    SPOOF = ("a fake face", "a spoof face", "a forged face", "an imitation of a face", "a fake presentation of a face")
if a.nprompts: DIR += ("ls1", "ls3"); SIGNED |= {"ls1", "ls3"}                   # live - spoof from the first 1 / 3 prompts of each class

cm, _ = clip.load("ViT-B/16", device="cpu", jit=False); cm = cm.float().to(dev).eval(); v = cm.visual
for p in cm.parameters(): p.requires_grad_(False)
blocks = v.transformer.resblocks; L, H = len(blocks), blocks[0].attn.num_heads
TXT = {}
with torch.no_grad():
    for m in MODALITIES:
        enc = lambda ps: F.normalize(cm.encode_text(clip.tokenize([f"{NOUN[m]} of {p}." for p in ps]).to(dev)), dim=-1)
        o = enc(OBJ); om = o.mean(0)
        TXT[m] = torch.stack([enc(FACE).mean(0) - om, enc(LIVE).mean(0) - enc(SPOOF).mean(0)]
                             + [o[i] - torch.cat([o[:i], o[i + 1:]]).mean(0) for i in range(3)]
                             + [enc(LIVE).mean(0) - om, enc(SPOOF).mean(0) - om]             # [dirs, 512]
                             + ([enc(LIVE[:k]).mean(0) - enc(SPOOF[:k]).mean(0) for k in (1, 3)] if a.nprompts else []))


def attn_parts(b, x):
    """x [B, T, D] -> attention [B, H, T, T], values [B, H, T, d]."""
    B, T, D = x.shape; w, bi = b.attn.in_proj_weight, b.attn.in_proj_bias
    q, k, val = (z.view(B, T, H, D // H).transpose(1, 2) for z in F.linear(b.ln_1(x), w, bi).chunk(3, -1))
    return (q @ k.transpose(-1, -2) / (D // H) ** 0.5).softmax(-1), val


def rest(b, x, A, val):
    B, T, D = x.shape
    x = x + b.attn.out_proj((A @ val).transpose(1, 2).reshape(B, T, D)); return x + b.mlp(b.ln_2(x))


def maps(x, m, check=False):
    """-> {method: [B, dirs, 196]}, attn [B, 196], {layer: patch tokens}, image-text scores [B, dirs]"""
    with torch.no_grad():
        t = v.conv1(x).flatten(2).permute(0, 2, 1)
        t = v.ln_pre(torch.cat([v.class_embedding.expand(len(x), 1, -1), t], 1) + v.positional_embedding)
    contrib, grad, att, toks, tx = [], 0, 0, {}, TXT[m]; total = t[:, 0].clone(); B, T, D = t.shape
    for l, b in enumerate(blocks):
        with torch.no_grad(): A, val = attn_parts(b, t)
        if l >= L - K:
            with torch.enable_grad():
                Ar = A.detach().clone().requires_grad_(True)
                s = F.normalize(v.ln_post(rest(b, t, Ar, val)[:, 0]) @ v.proj, dim=-1) @ tx.t()
                g = [torch.autograd.grad(s[:, i].sum(), Ar, retain_graph=True)[0][:, :, 0, 1:] for i in range(len(DIR))]
            grad = grad + torch.stack([(z if DIR[i] in SIGNED else z.relu()).mean(1) for i, z in enumerate(g)], 1)
            with torch.no_grad():
                c = (A[:, :, 0, :, None] * val).transpose(1, 2).reshape(B, T, D) @ b.attn.out_proj.weight.t()   # per source token, no bias
                contrib.append(c[:, 1:]); att = att + A[:, :, 0, 1:].mean(1)
        with torch.no_grad(): t = rest(b, t, A, val)
        if l + 1 in LAYERS: toks[l + 1] = t[:, 1:]
    with torch.no_grad():
        cls = t[:, 0]; std = (cls.var(-1, unbiased=False, keepdim=True) + v.ln_post.eps).sqrt()
        out = v.ln_post(cls) @ v.proj; n = out.norm(dim=-1, keepdim=True); c = sum(contrib)
        dec = (((c - c.mean(-1, keepdim=True)) / std[:, None]) * v.ln_post.weight) @ v.proj @ tx.t() / n[:, None]
        if check: print("own forward = CLIP:", (out - cm.encode_image(x)).abs().max().item())
    return {"dec": dec.transpose(1, 2), "grad": grad.detach()}, att, toks, out / n @ tx.t()


def auc(y, s):
    r = rankdata(s); n1 = (y == 1).sum(); n0 = len(y) - n1
    return 100 * (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def corr(p, q):
    p, q = p - p.mean(-1, keepdim=True), q - q.mean(-1, keepdim=True); return F.cosine_similarity(p, q, dim=-1)


yy, xx = torch.meshgrid(torch.arange(14.) - 6.5, torch.arange(14.) - 6.5, indexing="ij")
CENTRE = torch.exp(-(xx ** 2 + yy ** 2) / (2 * 3.5 ** 2)).flatten().to(dev)
MEAN, STD = torch.tensor(CLIP_MEAN).view(3, 1, 1), torch.tensor(CLIP_STD).view(3, 1, 1)


def halves(tok, mp):
    """mean token of the top half and of the bottom half of the map"""
    k = mp.shape[1] // 2; top = torch.zeros_like(mp).scatter_(1, mp.topk(k, 1).indices, 1.0)
    return (tok * top[..., None]).sum(1) / k, (tok * (1 - top)[..., None]).sum(1) / (mp.shape[1] - k)


def edges(x):
    g = x.mean(1, keepdim=True); g = F.avg_pool2d(g, 4); e = (g[..., 1:, :-1] - g[..., :-1, :-1]).abs() + (g[..., :-1, 1:] - g[..., :-1, :-1]).abs()
    return F.avg_pool2d(e, 3, 1, 1)[:, 0]                                                                        # [B, 55, 55]


def shift(x, y):
    """shift (in 224-px units) of y's edges that best matches x's"""
    ex, ey = edges(x), edges(y); r = 6; c = ex[:, r:-r, r:-r].flatten(1); best = []
    sh = [(i, j) for i in range(-r, r + 1) for j in range(-r, r + 1)]
    for i, j in sh: best.append(corr(c, ey[:, r + i:ey.shape[1] - r + i, r + j:ey.shape[2] - r + j].flatten(1)))
    k = torch.stack(best, 1).argmax(1).cpu(); return 4 * torch.tensor(sh, dtype=torch.float)[k].norm(dim=-1)


def picture(d, rows):
    """rows: list of (title, x dict, map dict); columns: rgb depth ir | rgb maps face, ls (dec, grad) | depth ls, ir ls (dec)"""
    def tile(x): return (x.cpu() * STD + MEAN).clamp(0, 1).permute(1, 2, 0).numpy()
    def over(x, mp, signed):
        g = tile(x).mean(-1, keepdims=True).repeat(3, -1) * 0.5; mp = mp.view(1, 1, 14, 14).cpu()
        mp = mp / mp.abs().max() if signed else (mp - mp.min()) / (mp.max() - mp.min() + 1e-12)
        mp = F.interpolate(mp, size=224, mode="bilinear")[0, 0].numpy()
        g[..., 0] += 0.5 * np.clip(mp, 0, 1); g[..., 2] += 0.5 * np.clip(-mp, 0, 1); return np.clip(g, 0, 1)      # red = high / live, blue = spoof
    im = [np.concatenate([tile(x[m]) for m in MODALITIES] + [over(x["rgb"], M["rgb", k, i], i == 1) for k in ("dec", "grad") for i in (0, 1)]
                         + [over(x["rgb"], M["rgb", "dec", 2], False)] + [over(x[m], M[m, "dec", 1], True) for m in ("depth", "ir")], 1) for x, M in rows]
    os.makedirs(os.path.join(ROOT, "outputs", "map_check"), exist_ok=True)
    Image.fromarray((np.concatenate(im) * 255).astype("uint8")).resize((10 * 160, len(im) * 160)).save(os.path.join(ROOT, "runs", "map_check", f"{d}.png"))


cfg, bench, DS = load_paths_config(os.path.join(ROOT, "configs", "paths.json")), os.path.join(ROOT, "MMDG-Benchmark"), "CPSW"
MAPS = ["mean", "centre", "random", "attn"] + [f"{k}-{n}" for k in ("dec", "grad") for n in DIR]
Y, M, SCO, X, SH = {}, {}, {}, {}, {}
for d in [x + e for e in (("",) if a.checks or a.zeroshot else ("", "t")) + tuple(f"~{k}" for k in range(1, a.aug_k + 1)) for x in DS]:   # "C" train, "Ct" test, "C~k" k-th augmented copy of train
    ds = MultiModalFAS(d[0], "test" if d.endswith("t") else "train", cfg, bench, **({"train": True, "aug": "strong"} if "~" in d else {}))
    if a.limit: ds = Subset(ds, np.random.default_rng(0).permutation(len(ds))[:a.limit].tolist())
    ys, mp, sc, ft, sh, rows, n = [], {}, {m: [] for m in MODALITIES}, {}, {"depth": [], "ir": []}, [], 0
    for x, y, _ in DataLoader(ds, 64 if dev == "cuda" else 16, num_workers=7, generator=torch.Generator().manual_seed(1000 + 10 * DS.index(d[0]) + int(d.split("~")[1])) if "~" in d else None):
        ys.append(y); x = {m: x[m].to(dev) for m in MODALITIES}; R = {m: maps(x[m], m, check=d == "C" and n == 0) for m in MODALITIES}
        rnd = torch.rand(len(y), 196, device=dev)
        for m in MODALITIES:
            mm, att, toks, s = R[m]
            if a.zeroshot: sc[m].append(s[:, DIR.index("ls")].float().cpu()); continue
            for src in ("rgb",):                                                      # map made from RGB for all modalities, or from each one's own image
                s_mm, s_att = (R["rgb"] if src == "rgb" else R[m])[:2]
                W = {"centre": CENTRE.expand(len(y), -1), "random": rnd, **{f"{k}-{nn}": s_mm[k][:, i] for k in s_mm for i, nn in enumerate(DIR) if nn not in ("live", "spoof")}}
                if a.zs:
                    for l in LAYERS:
                        for nn in ("ls", "obj0", "obj1", "obj2") + (("ls1", "ls3") if a.nprompts else ()):                  # score of modality m's own image with its own text (noun per modality)
                            ft.setdefault(("rgb", l, "zs-" + nn, m), []).append(torch.cat([toks[l].mean(1), s[:, DIR.index(nn), None]], 1)[:, None].half().cpu())
                if a.wpool:
                    WP = ("grad-ls", "grad-obj0", "grad-obj1", "grad-obj2", "centre")
                    for l in LAYERS:
                        for nn in WP:
                            if m == "rgb":
                                w = W[nn] - W[nn].min(1, keepdim=True).values; w = w / (w.sum(1, keepdim=True) + 1e-12)   # min-max weights, sum 1
                                f = (w[..., None] * toks[l]).sum(1)
                            else: f = toks[l].mean(1)
                            ft.setdefault(("rgb", l, "w-" + nn, m), []).append(f[:, None].half().cpu())
                if a.map4 or a.checks or a.wpool or a.zs: W = {} if (a.wpool or a.zs) else {k: W[k] for k in (("grad-ls", "grad-obj0", "grad-obj1", "grad-obj2", "centre") if a.mapctl else ("grad-ls",))}                     # only the map these modes use (memory with --aug_k)
                for l in LAYERS:
                    if src == "rgb": ft.setdefault((src, l, "mean", m), []).append(torch.stack([toks[l].mean(1)] * 2, 1).half().cpu())
                    for nn, w in W.items():
                        if src == "own" and nn in ("centre", "random"): continue
                        ft.setdefault((src, l, nn, m), []).append(torch.stack(halves(toks[l], w), 1).half().cpu())
        n += len(y)
    Y[d] = torch.cat(ys).numpy()
    if a.zeroshot:
        z = {m: torch.cat(sc[m]).numpy() for m in MODALITIES}; z["sum"] = sum(z[m] for m in MODALITIES)
        print(f"{d}: {len(Y[d])} images, {(Y[d] == 1).sum()} live | zero-shot AUC (live - spoof prompts, live = positive): " + "  ".join(f"{k} {auc(Y[d], v):5.1f}" for k, v in z.items()), flush=True)
        continue
    for k in list(ft): X.setdefault(k, {})[d] = torch.cat(ft.pop(k))
    print(f"{d}: {len(Y[d])} images, {(Y[d] == 1).sum()} real", flush=True)
if a.zeroshot: sys.exit()
for d in [x for x in Y if "~" in x]:                                                  # merge the augmented copies into their train split
    b = d.split("~")[0]; Y[b] = np.concatenate([Y[b], Y.pop(d)])
    for k in X: X[k][b] = torch.cat([X[k][b], X[k].pop(d)])
if a.aug_k: print("train splits with augmented copies:", {d: len(Y[d]) for d in DS}, flush=True)


TEXTOFF = False
LAM = a.lam                                                                         # L2 weight of probe(); --figdata sweeps it


def probe(tr, ytr, te, drop=(), trmiss=None):
    """class-balanced L2 logistic regression.  drop: modalities missing at test; their block of the classifier input is
    set to 0, as MMDG++ zeroes a missing modality's feature before its fusion classifier (official forward_test)"""
    mu, sd = tr.mean(0), tr.std(0) + 1e-6
    if trmiss is not None:                       # [N, 3] bool, True = missing: statistics of each modality block from the
        M = len(MODALITIES); v = tr.view(len(tr), M, -1); mu, sd = mu.view(M, -1).clone(), sd.view(M, -1).clone()
        for k in range(M):                       # training images in which that modality is present only (Protocol 2+)
            pr = v[~trmiss[:, k], k]; mu[k], sd[k] = pr.mean(0), pr.std(0) + 1e-6
        mu, sd = mu.flatten(), sd.flatten()
    tr, te = (tr - mu) / sd, (te - mu) / sd
    if trmiss is not None: tr = (tr.view(len(tr), len(MODALITIES), -1) * (~trmiss)[..., None]).flatten(1)
    if drop: te = te.view(len(te), len(MODALITIES), -1).clone(); te[:, [MODALITIES.index(m) for m in drop]] = 0; te = te.flatten(1)
    if TEXTOFF: te = te.view(len(te), len(MODALITIES), -1).clone(); te[:, :, -1] = 0; te = te.flatten(1)       # text score at its source mean
    w = torch.zeros(tr.shape[1] + 1, device=dev, requires_grad=True)
    wt = torch.where(ytr == 1, 0.5 / (ytr == 1).float().mean(), 0.5 / (ytr == 0).float().mean())
    opt = torch.optim.LBFGS([w], max_iter=100, line_search_fn="strong_wolfe")
    def f():
        opt.zero_grad(); z = F.binary_cross_entropy_with_logits(tr @ w[1:] + w[0], ytr.float(), weight=wt) + LAM * (w[1:] ** 2).sum(); z.backward(); return z
    opt.step(f); global LASTW; LASTW = w.detach()
    return (te @ w[1:] + w[0]).detach().cpu().numpy()


def feats(d, l, nn):
    if "@" in nn:                                                                   # "zs-ls@rgb+ir": text score kept for these modalities only (others: constant 0 -> 0 after standardisation)
        nn, keep = nn.split("@"); keep = keep.split("+")
        return torch.cat([X["rgb", l, nn, m][d].flatten(1).float() * (1 if m in keep else torch.cat([torch.ones(768), torch.zeros(1)])) for m in MODALITIES], 1).to(dev)
    return torch.cat([(X["rgb", l, nn, m][d][:, 0] if nn == "mean" else X["rgb", l, nn, m][d].flatten(1)).float() for m in MODALITIES], 1).to(dev)


def run(name, use):
    """use: {layer: map name}"""
    D = {d: {l: feats(d, l, nn) for l, nn in use.items()} for d in Y}; out = {"concat": [], "heads": []}
    for t in DS:
        s = [d for d in DS if d != t]; y = torch.from_numpy(np.concatenate([Y[d] for d in s])).to(dev)
        tr, te = {l: torch.cat([D[d][l] for d in s]) for l in use}, D[t + "t"]
        out["concat"].append(evaluate(probe(torch.cat(list(tr.values()), 1), y, torch.cat(list(te.values()), 1)), Y[t + "t"]))
        out["heads"].append(evaluate(np.mean([probe(tr[l], y, te[l]) for l in use], 0), Y[t + "t"]))
    for k, r in out.items():
        if len(use) > 1 or k == "concat":
            print(f"{name:24s} {k:6s}", "  ".join(f"{z['HTER']:5.2f}/{z['AUC']:5.2f}" for z in r),
                  f"  mean {np.mean([z['HTER'] for z in r]):5.2f}/{np.mean([z['AUC'] for z in r]):5.2f}", flush=True)


print("\n== Protocol 1, official test splits, HTER/AUC: C P S W, mean")
P2 = {"none": (), "D": ("depth",), "I": ("ir",), "DI": ("depth", "ir")}


def run_p2(name, use):
    D = {d: {l: feats(d, l, nn) for l, nn in use.items()} for d in Y}
    for k, drop in P2.items():
        r = []
        for t in DS:
            s = [d for d in DS if d != t]; y = torch.from_numpy(np.concatenate([Y[d] for d in s])).to(dev)
            r.append(evaluate(np.mean([probe(torch.cat([D[d][l] for d in s]), y, D[t + "t"][l], drop) for l in use], 0), Y[t + "t"]))
        print(f"{name:24s} {k:4s} heads", "  ".join(f"{z['HTER']:5.2f}/{z['AUC']:5.2f}" for z in r),
              f"  mean {np.mean([z['HTER'] for z in r]):5.2f}/{np.mean([z['AUC'] for z in r]):5.2f}", flush=True)


def run_p2plus(name, use):
    g = torch.Generator().manual_seed(0)    # one fixed draw per training image, shared by all layers and all four tasks
    MS = {d: torch.cat([torch.zeros(len(Y[d]), 1, dtype=torch.bool), torch.rand(len(Y[d]), 2, generator=g) < 0.7], 1).to(dev) for d in DS}
    D = {d: {l: feats(d, l, nn) for l, nn in use.items()} for d in Y}; r = []
    for t in DS:
        s = [d for d in DS if d != t]; y = torch.from_numpy(np.concatenate([Y[d] for d in s])).to(dev); ms = torch.cat([MS[d] for d in s])
        r.append(evaluate(np.mean([probe(torch.cat([D[d][l] for d in s]), y, D[t + "t"][l], (), ms) for l in use], 0), Y[t + "t"]))
    print(f"{name:24s} P2+  heads", "  ".join(f"{z['HTER']:5.2f}/{z['AUC']:5.2f}" for z in r),
          f"  mean {np.mean([z['HTER'] for z in r]):5.2f}/{np.mean([z['AUC'] for z in r]):5.2f}", flush=True)


def check(tr, ytr):
    """source only.  Objective / grad norm at 100 iterations and after continuing to convergence; per-modality share of the
    weight norm and of the training-score variance at convergence."""
    mu, sd = tr.mean(0), tr.std(0) + 1e-6; tr = (tr - mu) / sd
    w = torch.zeros(tr.shape[1] + 1, device=dev, requires_grad=True)
    wt = torch.where(ytr == 1, 0.5 / (ytr == 1).float().mean(), 0.5 / (ytr == 0).float().mean())
    opt = torch.optim.LBFGS([w], max_iter=100, line_search_fn="strong_wolfe")
    def f():
        opt.zero_grad(); z = F.binary_cross_entropy_with_logits(tr @ w[1:] + w[0], ytr.float(), weight=wt) + LAM * (w[1:] ** 2).sum(); z.backward(); return z
    def state():
        z = f(); return z.item(), w.grad.norm().item()
    out = {"100": state()}; opt.step(f); out["100"] = state() + (opt.state[w]["n_iter"],)
    prev, it = None, 1
    while it < 50:                                                    # up to 100 + 49 * 100 iterations
        opt.step(f); it += 1; cur = state()
        if prev is not None and abs(prev - cur[0]) < 1e-7 * max(1.0, abs(cur[0])): break
        prev = cur[0]
    out["conv"] = cur + (opt.state[w]["n_iter"],)
    with torch.no_grad():
        wm = w[1:].view(len(MODALITIES), -1); xm = tr.view(len(tr), len(MODALITIES), -1)
        wn = wm.norm(dim=1) ** 2; sv = torch.stack([(xm[:, i] @ wm[i]).var() for i in range(len(MODALITIES))])
    return out, (wn / wn.sum()).tolist(), (sv / sv.sum()).tolist()


if a.checks:
    print("\n== source-only checks: loss / |grad| / iterations at the 100-iteration cap and at convergence;"
          " share of |w|^2 and of score variance on RGB, D, IR (converged weights)")
    for name, use in (("no map", {l: "mean" for l in LAYERS}), ("grad-ls", {l: "grad-ls" for l in LAYERS})):
        D = {d: {l: feats(d, l, nn) for l, nn in use.items()} for d in Y}
        for t in DS:
            s = [d for d in DS if d != t]; y = torch.from_numpy(np.concatenate([Y[d] for d in s])).to(dev)
            for l in use:
                o, wn, sv = check(torch.cat([D[d][l] for d in s]), y)
                print(f"{name:8s} {''.join(s)} L{l:<2d} cap {o['100'][0]:.5f}/{o['100'][1]:.1e}/{o['100'][2]:4d}  "
                      f"conv {o['conv'][0]:.5f}/{o['conv'][1]:.1e}/{o['conv'][2]:5d}  "
                      f"|w|2 " + " ".join(f"{v:.2f}" for v in wn) + "  var " + " ".join(f"{v:.2f}" for v in sv), flush=True)
    sys.exit()
def run_loso(name, use, concat=False):
    """source only: for every task, train on two of its three sources and validate on the third (its TRAIN split); mean HTER"""
    D = {d: {l: feats(d, l, nn) for l, nn in use.items()} for d in DS}; r = []
    for t in DS:
        s = [d for d in DS if d != t]
        for v in s:
            tr = [d for d in s if d != v]; y = torch.from_numpy(np.concatenate([Y[d] for d in tr])).to(dev)
            if concat: r.append(evaluate(probe(torch.cat([torch.cat([D[d][l] for l in use], 1) for d in tr]), y, torch.cat([D[v][l] for l in use], 1)), Y[v])["HTER"]); continue
            r.append(evaluate(np.mean([probe(torch.cat([D[d][l] for d in tr]), y, D[v][l]) for l in use], 0), Y[v])["HTER"])
    print(f"{name:24s} LOSO val HTER (12 folds) mean {np.mean(r):5.2f}  per task " + "  ".join(f"{np.mean(r[3 * i:3 * i + 3]):5.2f}" for i in range(4)), flush=True)


def run_p3(name, use):
    D = {d: {l: feats(d, l, nn) for l, nn in use.items()} for d in Y}; r = []
    for src, tgt in (("CW", "PS"), ("PS", "CW")):                                     # test sets pooled, one HTER
        y = torch.from_numpy(np.concatenate([Y[d] for d in src])).to(dev); yt = np.concatenate([Y[d + "t"] for d in tgt])
        r.append(evaluate(np.mean([probe(torch.cat([D[d][l] for d in src]), y, torch.cat([D[d + "t"][l] for d in tgt])) for l in use], 0), yt))
    print(f"{name:24s} P3   heads CW->PS {r[0]['HTER']:5.2f}/{r[0]['AUC']:5.2f}  PS->CW {r[1]['HTER']:5.2f}/{r[1]['AUC']:5.2f}", flush=True)


if a.zs and a.figdata:
    out = os.path.join(ROOT, "outputs", "figdata"); os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, "zeroshot_scores.npz"), **{f"{d}_y": Y[d] for d in Y},
             **{f"{d}_{m}": X[("rgb", 3, "zs-ls", m)][d][:, 0, -1].float().numpy() for d in Y for m in MODALITIES})
    print("saved", os.path.join(out, "zeroshot_scores.npz"), flush=True)
    U = (("no text", {l: "mean" for l in LAYERS}), ("text score", {l: "zs-ls" for l in LAYERS}))
    print("\n== per-layer heads (one layer only), Protocol 2 ('none' = Protocol 1)")
    for name, nn in (("no text", "mean"), ("text score", "zs-ls")):
        for l in LAYERS: run_p2(f"{name} L{l}", {l: nn})
    print("\n== per-modality share of each head's training-score variance (text score model, all sources of each task)")
    for t in DS:
        s_ = [d for d in DS if d != t]; y = torch.from_numpy(np.concatenate([Y[d] for d in s_])).to(dev)
        for l in LAYERS:
            tr = torch.cat([feats(d, l, "zs-ls") for d in s_]); mu, sd = tr.mean(0), tr.std(0) + 1e-6
            probe(tr, y, tr); W = LASTW[1:].view(len(MODALITIES), -1)                # the fitted weights
            z = ((tr - mu) / sd).view(len(tr), len(MODALITIES), -1)
            v = torch.stack([(z[:, i] @ W[i]).var() for i in range(len(MODALITIES))]); v = (v / v.sum()).tolist()
            print(f"share {''.join(s_)}->{t} L{l} rgb {v[0]:.3f} depth {v[1]:.3f} ir {v[2]:.3f}", flush=True)
    print("\n== L2 sweep: source-only LOSO and test (lambda selected by the lowest LOSO HTER of the text model)")
    for lam in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
        LAM = lam; print(f"lambda {lam:g}", flush=True)
        for u in U: run_loso(*u); run_p2(*u)
    sys.exit()
if a.zs and a.boot:
    print(f"\n== paired bootstrap over test images ({a.boot} resamples, live and spoof resampled separately): mean HTER over C P S W")
    rng = np.random.default_rng(0)
    for k, drop in P2.items():
        S = {}
        for name, nn in (("no text", "mean"), ("text", "zs-ls")):
            S[name] = []
            for t in DS:
                s_ = [d for d in DS if d != t]; y = torch.from_numpy(np.concatenate([Y[d] for d in s_])).to(dev)
                S[name].append(np.mean([probe(torch.cat([feats(d, l, nn) for d in s_]), y, feats(t + "t", l, nn), drop) for l in LAYERS], 0))
        diff = []
        for _ in range(a.boot):
            h = {n: [] for n in S}
            for i, t in enumerate(DS):
                yt = Y[t + "t"]; idx = np.concatenate([rng.choice(np.flatnonzero(yt == c), (yt == c).sum()) for c in (0, 1)])
                for n in S: h[n].append(evaluate(S[n][i][idx], yt[idx])["HTER"])
            diff.append(np.mean(h["no text"]) - np.mean(h["text"]))
        diff = np.array(diff); full = np.mean([evaluate(S["no text"][i], Y[t + "t"])["HTER"] - evaluate(S["text"][i], Y[t + "t"])["HTER"] for i, t in enumerate(DS)])
        print(f"{k:4s} HTER(no text) - HTER(text) = {full:5.2f}  95% CI [{np.percentile(diff, 2.5):5.2f}, {np.percentile(diff, 97.5):5.2f}]  P(diff <= 0) = {(diff <= 0).mean():.3f}", flush=True)
    sys.exit()
if a.zs and a.nprompts and not a.extra:
    print("\n== number of LIVE / SPOOF prompts in the text score (0 = no text); Protocol 2, 'none' = Protocol 1, HTER/AUC: C P S W, mean")
    for u in (("0 prompts (no text)", {l: "mean" for l in LAYERS}), ("1 prompt", {l: "zs-ls1" for l in LAYERS}), ("3 prompts", {l: "zs-ls3" for l in LAYERS}), ("5 prompts", {l: "zs-ls" for l in LAYERS})):
        run_p2(*u)
    sys.exit()
if a.zs and a.extra:
    print("\n== zero-shot CLIP alone (no training): live - spoof text score of each modality and their sum on the TEST split, HTER/AUC: C P S W, mean")
    for k in MODALITIES + ("sum",):
        r = [evaluate((sum(X["rgb", 12, "zs-ls", m][t + "t"][:, 0, -1].float() for m in MODALITIES) if k == "sum" else X["rgb", 12, "zs-ls", k][t + "t"][:, 0, -1].float()).numpy(), Y[t + "t"]) for t in DS]
        print(f"zero-shot {k:14s}", "  ".join(f"{z['HTER']:5.2f}/{z['AUC']:5.2f}" for z in r), f"  mean {np.mean([z['HTER'] for z in r]):5.2f}/{np.mean([z['AUC'] for z in r]):5.2f}", flush=True)
    print("\n== Protocol 1 and LOSO of the ablation rows (heads = per-layer heads averaged; concat = one head)")
    rows = [(f"layer {l} only", {l: "mean"}) for l in LAYERS] + [("layer 12 + text", {12: "zs-ls"}), ("four heads, no text", {l: "mean" for l in LAYERS}), ("four heads + text", {l: "zs-ls" for l in LAYERS})]
    for nm, u in rows: run_loso(nm, u); run(nm, u)
    run_loso("concat, no text", {l: "mean" for l in LAYERS}, concat=True)
    run_loso("concat + text", {l: "zs-ls" for l in LAYERS}, concat=True); run("concat + text (P1)", {l: "zs-ls" for l in LAYERS})
    print("\n== text score on a subset of modalities (four heads)")
    for keep in ("rgb", "depth", "ir", "rgb+ir", "rgb+depth", "depth+ir"):
        u = {l: f"zs-ls@{keep}" for l in LAYERS}; run_loso(f"text {keep}", u); run(f"text {keep}", u)
    print("\n== LOSO of the number of prompts K (K = 0 and 5: rows above)")
    for k in ("ls1", "ls3"): run_loso(f"K={k[2:]} prompts", {l: f"zs-{k}" for l in LAYERS})
    sys.exit()
if a.zs and a.textoff:
    print("\n== text score switched off at test time (heads trained with it); Protocol 2, 'none' = Protocol 1, HTER/AUC: C P S W, mean")
    run_p2("zs-ls, text on", {l: "zs-ls" for l in LAYERS}); TEXTOFF = True; run_p2("zs-ls, text off at test", {l: "zs-ls" for l in LAYERS}); TEXTOFF = False
    run_p2("no map (no text)", {l: "mean" for l in LAYERS})
    sys.exit()
if a.zs and a.p3:
    print("\n== Protocol 3 (two source domains), HTER/AUC")
    for u in [("no map", {l: "mean" for l in LAYERS})] + [(f"zs-{nn}", {l: f"zs-{nn}" for l in LAYERS}) for nn in ("ls", "obj0", "obj1", "obj2")]: run_p3(*u)
    sys.exit()
if a.zs:
    U = [("no map", {l: "mean" for l in LAYERS})] + [(f"zs-{nn}", {l: f"zs-{nn}" for l in LAYERS}) for nn in ("ls", "obj0", "obj1", "obj2")]
    print("\n== source-only selection: leave-one-source-out validation (target never used)")
    if not a.p2ponly:
        for u in U: run_loso(*u)
        print("\n== Protocol 2 (missing at test, feature zeroed; 'none' = Protocol 1), HTER/AUC: C P S W, mean")
        for u in U: run_p2(*u)
    print("\n== Protocol 2+ (D, IR missing in training, p=0.7 per sample, feature zeroed; complete test; statistics from present modalities), HTER/AUC: C P S W, mean")
    for u in U: run_p2plus(*u)
    sys.exit()
if a.wpool:
    U = [("no map", {l: "mean" for l in LAYERS})] + [(f"w-{nn}", {l: f"w-{nn}" for l in LAYERS}) for nn in ("grad-ls", "grad-obj0", "grad-obj1", "grad-obj2", "centre")]
    print("\n== source-only selection: leave-one-source-out validation (target never used)")
    for u in U: run_loso(*u)
    print("\n== Protocol 2 (missing at test, feature zeroed; 'none' = Protocol 1), HTER/AUC: C P S W, mean")
    for u in U: run_p2(*u)
    print("\n== Protocol 2+ (D, IR missing in training, p=0.7 per sample, feature zeroed; complete test), HTER/AUC: C P S W, mean")
    for u in U: run_p2plus(*u)
    sys.exit()
if a.map4:                                                                          # P1 always; --p2 / --p2plus add those protocols
    U = (("no map, layers 3,6,9,12", {l: "mean" for l in LAYERS}), ("grad-ls at 3,6,9,12", {l: "grad-ls" for l in LAYERS}))
    if a.mapctl:
        U += tuple((f"{nn} at 3,6,9,12", {l: nn for l in LAYERS}) for nn in ("grad-obj0", "grad-obj1", "grad-obj2", "centre"))
        print("\n== source-only selection: leave-one-source-out validation (target never used)")
        for u in U: run_loso(*u)
    if not a.p2:
        for u in U: run(*u)
    if a.p2:
        print("\n== Protocol 2 (missing at test, feature zeroed; 'none' = Protocol 1), HTER/AUC: C P S W, mean")
        for u in U: run_p2(*u)
    if a.p2plus:
        print("\n== Protocol 2+ (D, IR missing in training, p=0.7 per sample, feature zeroed; complete test), HTER/AUC: C P S W, mean")
        for u in U: run_p2plus(*u)
    sys.exit()
for ls in ((3,), (6,), (9,), (12,), LAYERS): run("no map, layers " + ",".join(map(str, ls)), {l: "mean" for l in ls})
for nn in ["centre", "random"] + [f"{k}-{n}" for k in ("dec", "grad") for n in ("ls", "obj0", "obj1", "obj2", "face")]:
    run(f"{nn} at 3,6", {l: nn if l in (3, 6) else "mean" for l in LAYERS})
