"""Protocol 1 HTER / AUC of the simple classifier in tools/layer_check.py: trained on the train splits of three datasets,
evaluated on the official TEST split of the fourth with the same metric code as train.py (lsts/metrics.py).
Nothing is selected on the test split: every setting that is run is printed.   Usage: python tools/layer_hter.py [--limit N]
"""
import argparse, itertools, os, sys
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
ap.add_argument("--aug_k", type=int, default=0, help="add K strong-augmented copies of every TRAINING image (train.py --aug strong: shared crop/flip/rotation, per-modality jitter/blur; seed fixed); test images are never augmented")
ap.add_argument("--wpool", action="store_true", help="map as weights: RGB patches averaged with min-max-normalised map weights (one 768-d vector), depth/IR plain average; live/spoof map + controls; P1, P2, P2+ and source-only leave-one-source-out validation")
ap.add_argument("--zeroshot", action="store_true", help="source only: AUC of the zero-shot CLIP live - spoof text score (the score the map is the gradient of) on every TRAIN split, per modality; test splits are not loaded")
ap.add_argument("--zs", action="store_true", help="text as input: each modality's plain patch average + its zero-shot CLIP text score (live - spoof; controls: unrelated-object directions) -> 769 per modality; LOSO, P1, P2, P2+")
ap.add_argument("--p3", action="store_true", help="with --zs: Protocol 3 only (MMDG++ Table IV): train on C,W -> test on P+S test splits pooled, and P,S -> C+W")
ap.add_argument("--nprompts", action="store_true", help="with --zs: text score from the first 1 / 3 / 5 LIVE and SPOOF prompts (MMDG++ Table IX); 0 = no text")
ap.add_argument("--figdata", action="store_true", help="with --zs: data for the paper figures: zero-shot scores per image (npz), L2 sweep (LOSO + P1/P2), per-layer heads, per-modality score share")
ap.add_argument("--lam", type=float, default=1e-3, help="L2 weight of the probe; 1e-3 = lowest source-only LOSO HTER of the text model in the sweep 1e-4..1 (runs/tool-34222.out)")
ap.add_argument("--mapctl", action="store_true", help="with --map4: also the unrelated-object maps (grad-obj0/1/2) and the centre prior, at all of 3,6,9,12, plus LOSO")
ap.add_argument("--boot_group", default="image", choices=["image", "subject", "sequence"], help="unit resampled by --boot: single test images (live and spoof separately), or whole subjects / recording sequences with all their images (cluster bootstrap)")
ap.add_argument("--boot", type=int, default=0, help="with --zs: paired bootstrap over test images (N resamples, per class) of the HTER difference no text - text score")
ap.add_argument("--checks", action="store_true", help="source-only: L-BFGS convergence and per-modality share, no map vs grad-ls; test splits are not loaded")
ap.add_argument("--prompts", default="paper", choices=["paper", "generic"], help="generic: LIVE / SPOOF prompts that name no attack type (leakage check)")
ap.add_argument("--textctl", action="store_true", help="with --zs: controls for the origin of the text gain: the final CLIP image embedding itself, random / PCA / supervised directions in it, face-attribute and unrelated-object prompt-ensemble differences, alternative live/spoof prompt sets; LOSO, Protocols 1 and 2")
ap.add_argument("--headctl", action="store_true", help="with --zs: why do four per-depth heads beat one head on the concatenation?  per-head lambda by LOSO, LOSO-weighted head averaging, concatenation over the lambda grid / LOSO-selected / regularisation-matched (= joint training of the averaged logit), head diversity and weight shares; without and with text")
ap.add_argument("--repr", action="store_true", help="with --zs: representation analysis of the frozen features per depth: 4-way dataset probe, share of variance explained by dataset vs live/spoof class, class-conditional MMD across datasets, within / between class distances")
ap.add_argument("--matched", action="store_true", help="with --zs: matched missing-modality setting of MDAA (Diao et al., Protocol 2+ there): the designated modality is absent in training AND test, i.e. heads trained on the available modalities only (missing D, missing I, RGB only)")
ap.add_argument("--textoff", action="store_true", help="with --zs: heads trained with the text score, text score switched off at TEST time (set to its source mean, i.e. 0 after standardisation); P1 and P2")
ap.add_argument("--extra", action="store_true", help="with --zs --nprompts: reviewer baselines: zero-shot CLIP alone on the test sets, layer-12 probe with / without text, text score on a subset of modalities, LOSO of the ablation rows and of K = 1, 3, 5 prompts")
ap.add_argument("--p2ponly", action="store_true", help="with --zs: run only Protocol 2+")
ap.add_argument("--p2plus", action="store_true", help="with --map4: Protocol 2+ (each training sample's D and IR missing independently with p=0.7, MMDG++ Sec. IV), heads only")
ap.add_argument("--cache-only", action="store_true", help="Save features and text scores for the revision analyses")
ap.add_argument("--padisi-auc", action="store_true", help="Verify CSW-to-P AUCs at full precision")
a = ap.parse_args()
if a.cache_only or a.padisi_auc:
    a.zs = True
dev = a.device
torch.manual_seed(0)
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
    return {"dec": dec.transpose(1, 2), "grad": grad.detach()}, att, toks, out / n @ tx.t(), out / n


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
    Image.fromarray((np.concatenate(im) * 255).astype("uint8")).resize((10 * 160, len(im) * 160)).save(os.path.join(ROOT, "outputs", "map_check", f"{d}.png"))


cfg, bench, DS = load_paths_config(os.path.join(ROOT, "configs", "paths.json")), os.path.join(ROOT, "MMDG-Benchmark"), "CPSW"
MAPS = ["mean", "centre", "random", "attn"] + [f"{k}-{n}" for k in ("dec", "grad") for n in DIR]
Y, M, SCO, X, SH = {}, {}, {}, {}, {}
G = {}                                                                                # test sets: (subject, sequence) id of every image


def group_id(name, path, base):
    """Subject and recording-sequence id of a test image, from the official list path (PADISI: from the file name of
    the preprocessed release, ID_<identity hash>_<capture id>_..., matched by the capture id in the list)."""
    q = path.replace("\\", "/").split("/")
    if name in "CS": return q[-4], q[-4] + "/" + q[-3]                                # CeFA: CA-435/2_435_3_2_2; SURF: CLKJ_BS0477/05_enm_s.rssdk
    if name == "W": return q[-3].split("_")[0], q[-3]                                 # WMCA: <client>_<session>_<presenter>_<type>_<pai>
    f = os.path.basename(base.npz_index.get(q[-1], q[-1])).split("_")                  # PADISI
    return (f[1], f[2]) if len(f) > 2 else (q[-1], q[-1])
splits = ("C", "S", "W", "Pt") if a.padisi_auc else [x + e for e in (("",) if a.checks or a.zeroshot else ("", "t")) + tuple(f"~{k}" for k in range(1, a.aug_k + 1)) for x in DS]
for d in splits:
    ds = MultiModalFAS(d[0], "test" if d.endswith("t") else "train", cfg, bench, **({"train": True, "aug": "strong"} if "~" in d else {}))
    if a.limit: ds = Subset(ds, np.random.default_rng(0).permutation(len(ds))[:a.limit].tolist())
    ys, mp, sc, ft, sh, rows, n = [], {}, {m: [] for m in MODALITIES}, {}, {"depth": [], "ir": []}, [], 0
    for x, y, _ in DataLoader(ds, 64 if dev == "cuda" else 16, num_workers=7, generator=torch.Generator().manual_seed(1000 + 10 * DS.index(d[0]) + int(d.split("~")[1])) if "~" in d else None):
        ys.append(y); x = {m: x[m].to(dev) for m in MODALITIES}; R = {m: maps(x[m], m, check=d == "C" and n == 0) for m in MODALITIES}
        rnd = torch.rand(len(y), 196, device=dev)
        for m in MODALITIES:
            mm, att, toks, s, emb = R[m]
            if a.textctl: ft.setdefault(("emb", m), []).append(emb.half().cpu())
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
    if d.endswith("t"):
        base, ii = (ds.dataset, ds.indices) if isinstance(ds, Subset) else (ds, range(len(ds)))
        G[d] = [group_id(d[0], base.rows[i][0][0], base) for i in ii]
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


if a.cache_only:
    output = os.path.join(ROOT, "outputs")
    os.makedirs(os.path.join(output, "figdata"), exist_ok=True)
    features, labels = {}, {}
    for domain in Y:
        key = (domain[0], "test" if domain.endswith("t") else "train")
        labels[key] = torch.from_numpy(Y[domain])
        features[key] = {
            depth: torch.cat([X["rgb", depth, "mean", modality][domain][:, 0] for modality in MODALITIES], dim=1)
            for depth in LAYERS
        }
    torch.save((features, labels), os.path.join(output, "feat_mean.pt"))
    np.savez(os.path.join(output, "figdata", "zeroshot_scores.npz"),
             **{f"{d}_y": Y[d] for d in Y},
             **{f"{d}_{m}": X["rgb", 3, "zs-ls", m][d][:, 0, -1].float().numpy()
                for d in Y for m in MODALITIES})
    sys.exit()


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


if a.padisi_auc:
    sources = ("C", "S", "W")
    y = torch.from_numpy(np.concatenate([Y[d] for d in sources])).to(dev)
    saved = {"labels": Y["Pt"]}
    for name in ("mean", "zs-obj0", "zs-obj1", "zs-obj2"):
        predictions = [
            probe(torch.cat([feats(d, depth, name) for d in sources]), y, feats("Pt", depth, name))
            for depth in LAYERS
        ]
        saved[name] = scores = np.mean(predictions, axis=0)
        result = evaluate(scores, Y["Pt"])
        print(f"{name:8s} HTER={result['HTER']:.12f} AUC={result['AUC']:.12f}", flush=True)
    output = os.path.join(ROOT, "outputs")
    os.makedirs(output, exist_ok=True)
    np.savez(os.path.join(output, "csw-p-precision.npz"), **saved)
    sys.exit()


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
    for src, tgt in (("CW", "PS"), ("PS", "CW")):                                     # test sets pooled, one HTER (as train.py with two targets)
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
if a.zs and a.textctl:
    # ---- where does the text gain come from?  Every control appends k values per modality to its 768-d patch average,
    # exactly like the text score (k = 1), all computed from the same final, L2-normalised CLIP image embedding E_m.
    def ens(m, ps):
        with torch.no_grad():
            return F.normalize(cm.encode_text(clip.tokenize([f"{NOUN[m]} of {q}." for q in ps]).to(dev)), dim=-1).mean(0).float()
    PAIRS = {   # 5 vs 5 prompt ensembles, same template and same structure (difference of two ensemble means) as LSTS
        "ls (LSTS)": (LIVE, SPOOF),
        "alt-ls A": (("an authentic face captured directly by a camera", "a living human face", "a real person's face", "a natural human face with real skin", "a face of a person who is physically present"),
                     ("a photograph of a face", "a face displayed on a phone or monitor", "a face covered by a mask", "an artificial face made of rubber or resin", "a printed photo of a person's face")),
        "alt-ls B": (("a real face", "a live face", "a genuine face", "an authentic face", "a bona fide face"),
                     ("a fake face", "a spoof face", "a forged face", "an imitation of a face", "a fake presentation of a face")),
        "alt-ls C": (("a bona fide presentation", "a live presentation to the camera", "a genuine user", "a real user", "a live subject"),
                     ("a print attack", "a replay attack", "a mask attack", "a paper photo attack", "a video replay attack")),
        "face: expression": (("a smiling face", "a happy face", "a laughing person", "a face with a big smile", "a cheerful face"),
                             ("a neutral face", "a face with no expression", "a serious face", "a calm face", "an expressionless person")),
        "face: age": (("the face of a young person", "a teenager's face", "the face of a person in their twenties", "a youthful face", "the face of a young adult"),
                      ("the face of an old person", "an elderly face", "the face of a person in their seventies", "a wrinkled old face", "the face of a senior citizen")),
        "face: pose": (("a face turned to the left", "a person looking to the left", "a face in left profile", "a head turned left", "a face looking at the left side"),
                       ("a face turned to the right", "a person looking to the right", "a face in right profile", "a head turned right", "a face looking at the right side")),
        "obj: vehicles-furniture": (("a red car", "a bicycle", "a bus", "a sailing boat", "a motorcycle"), ("a wooden chair", "a bookshelf", "a sofa", "a table", "a bed")),
        "obj: food-landscape": (("a bowl of fruit", "a sandwich", "a cup of coffee", "a pizza", "a cake"), ("a mountain lake", "a city street", "a forest", "a beach", "a desert")),
        "obj: animals-music": (("a dog", "a cat", "a horse", "a bird", "a fish"), ("a guitar", "a piano", "a violin", "a drum", "a trumpet")),
    }
    FIX = {k: {m: ens(m, A) - ens(m, B) for m in MODALITIES} for k, (A, B) in PAIRS.items()}
    gr = torch.Generator().manual_seed(0)
    for i in range(10): FIX[f"random #{i}"] = {m: F.normalize(torch.randn(512, generator=gr), dim=0).to(dev) for m in MODALITIES}
    E = {d: {m: X[("emb", m)][d].float().to(dev) for m in MODALITIES} for d in Y}

    def direction(kind, m, trs):
        """data-derived directions from the TRAINING sources of the current fold only"""
        Z = torch.cat([E[d][m] for d in trs]); yy = torch.from_numpy(np.concatenate([Y[d] for d in trs])).to(dev)
        if kind == "pca": return torch.linalg.svd(Z - Z.mean(0), full_matrices=False)[2][0]
        return Z[yy == 1].mean(0) - Z[yy == 0].mean(0)                                  # "sup": class-mean difference

    def fe(d, l, kind, trs):
        out = []
        for m in MODALITIES:
            z = X["rgb", l, "mean", m][d][:, 0].float().to(dev)
            if kind == "none": extra = None
            elif kind == "emb": extra = E[d][m]
            elif kind in ("pca", "sup"): extra = (E[d][m] @ direction(kind, m, trs))[:, None]
            else: extra = (E[d][m] @ FIX[kind][m])[:, None]
            out.append(z if extra is None else torch.cat([z, extra], 1))
        return torch.cat(out, 1)

    def ctl(name, kind):
        lo = []
        for t in DS:                                                                    # LOSO, source only
            s_ = [d for d in DS if d != t]
            for v_ in s_:
                tr = [d for d in s_ if d != v_]; y = torch.from_numpy(np.concatenate([Y[d] for d in tr])).to(dev)
                lo.append(evaluate(np.mean([probe(torch.cat([fe(d, l, kind, tr) for d in tr]), y, fe(v_, l, kind, tr)) for l in LAYERS], 0), Y[v_])["HTER"])
        res = {}
        for k, drop in P2.items():
            r = []
            for t in DS:
                s_ = [d for d in DS if d != t]; y = torch.from_numpy(np.concatenate([Y[d] for d in s_])).to(dev)
                r.append(evaluate(np.mean([probe(torch.cat([fe(d, l, kind, s_) for d in s_]), y, fe(t + "t", l, kind, s_), drop) for l in LAYERS], 0), Y[t + "t"])["HTER"])
            res[k] = r
        p2 = np.mean([np.mean(res[k]) for k in res if k != "none"])
        print(f"{name:26s} LOSO {np.mean(lo):5.2f} | P1 " + " ".join(f"{h:5.2f}" for h in res["none"]) + f"  mean {np.mean(res['none']):5.2f} | P2 mean {p2:5.2f}", flush=True)
        return np.mean(lo), np.mean(res["none"]), p2

    print("\n== text-gain controls (k extra values per modality from the final CLIP embedding); LOSO val HTER | Protocol 1 HTER C P S W, mean | Protocol 2 mean over D, I, DI")
    ctl("no text", "none"); ctl("full embedding (512-d)", "emb"); ctl("PCA, 1st component", "pca"); ctl("supervised (class means)", "sup")
    for k in PAIRS: ctl(k, k)
    R = np.array([ctl(f"random #{i}", f"random #{i}") for i in range(10)])
    print(f"{'random, 10 directions':26s} LOSO {R[:, 0].mean():5.2f} [{R[:, 0].min():5.2f}, {R[:, 0].max():5.2f}] | P1 mean {R[:, 1].mean():5.2f} [{R[:, 1].min():5.2f}, {R[:, 1].max():5.2f}] | P2 mean {R[:, 2].mean():5.2f} [{R[:, 2].min():5.2f}, {R[:, 2].max():5.2f}]", flush=True)
    sys.exit()
if a.zs and a.headctl:
    GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
    FOLDS = [(t, v_, [d for d in DS if d not in (t, v_)]) for t in DS for v_ in DS if v_ != t]   # LOSO: (task, validation source, training sources)

    def fit(trs, tes, l, lam, nn, drop=()):
        """per-depth head (l int) or concatenation of all depths (l = 'cat'); returns logits on each test set and |w| per depth block"""
        global LAM; LAM = lam
        def f(d):                                                                       # concatenation in modality-major order, so that
            if l != "cat": return feats(d, l, nn)                                       # probe() zeroes the right block of a missing modality
            Z = torch.stack([feats(d, k, nn) for k in LAYERS], 1); return Z.view(len(Z), len(LAYERS), len(MODALITIES), -1).transpose(1, 2).reshape(len(Z), -1)
        y = torch.from_numpy(np.concatenate([Y[d] for d in trs])).to(dev); tr = torch.cat([f(d) for d in trs])
        outs = [probe(tr, y, f(te), drop) for te in tes]; w = LASTW[1:]
        return outs, ([float(z) for z in w.view(len(MODALITIES), len(LAYERS), -1).norm(dim=(0, 2))] if l == "cat" else float(w.norm()))

    def hter(sc, d): return evaluate(sc, Y[d])["HTER"]
    for nn, title in (("mean", "WITHOUT text"), ("zs-ls", "WITH the text score (LSTS)")):
        print(f"\n== head controls, {title}: LOSO val HTER (12 folds) | Protocol 1 HTER C P S W, mean | Protocol 2 mean (D, I, DI)", flush=True)
        # logits: LOSO folds and test, for every depth / concatenation and lambda
        LV = {(i, l, lam): fit(tr_, [v_], l, lam, nn)[0][0] for i, (t, v_, tr_) in enumerate(FOLDS) for l in list(LAYERS) + ["cat"] for lam in GRID}
        TS, WN = {}, {}
        for t in DS:
            s_ = [d for d in DS if d != t]
            for l in list(LAYERS) + ["cat"]:
                for lam in GRID:
                    for k, drop in P2.items():
                        o, wn = fit(s_, [t + "t"], l, lam, nn, drop); TS[(t, k, l, lam)] = o[0]
                        if k == "none": WN[(t, l, lam)] = wn

        def row(name, comb):
            """comb(source of logits: fn (l, lam) -> logits) -> combined logits; per-depth lambdas / weights are fixed inside comb"""
            lo = np.mean([hter(comb(lambda l, lam: LV[(i, l, lam)]), v_) for i, (t, v_, tr_) in enumerate(FOLDS)])
            p1 = [hter(comb(lambda l, lam: TS[(t, "none", l, lam)]), t + "t") for t in DS]
            p2 = np.mean([np.mean([hter(comb(lambda l, lam: TS[(t, k, l, lam)]), t + "t") for t in DS]) for k in P2 if k != "none"])
            print(f"{name:44s} LOSO {lo:5.2f} | P1 " + " ".join(f"{h:5.2f}" for h in p1) + f"  mean {np.mean(p1):5.2f} | P2 {p2:5.2f}", flush=True)
            return lo

        heads = lambda lams, w=(0.25,) * 4: (lambda g: sum(wi * g(l, lm) for wi, l, lm in zip(w, LAYERS, lams)))
        row("four heads, lambda 1e-3 (LSTS)", heads((1e-3,) * 4))
        for lam in GRID: row(f"four heads, common lambda {lam:g}", heads((lam,) * 4))
        lsel = [min(GRID, key=lambda lam: np.mean([hter(LV[(i, l, lam)], v_) for i, (t, v_, tr_) in enumerate(FOLDS)])) for l in LAYERS]
        row("four heads, per-head lambda by LOSO " + "/".join(f"{x:g}" for x in lsel), heads(lsel))
        W = [w for w in itertools.product(range(11), repeat=4) if sum(w) == 10]
        wbest = min(W, key=lambda w: np.mean([hter(sum(wi / 10 * LV[(i, l, 1e-3)] for wi, l in zip(w, LAYERS)), v_) for i, (t, v_, tr_) in enumerate(FOLDS)]))
        row("weighted heads by LOSO, w " + "/".join(f"{x / 10:.1f}" for x in wbest), heads((1e-3,) * 4, [x / 10 for x in wbest]))
        cat = lambda lam: (lambda g: g("cat", lam))
        for lam in GRID: row(f"concatenation, one head, lambda {lam:g}", cat(lam))
        csel = min(GRID, key=lambda lam: np.mean([hter(LV[(i, "cat", lam)], v_) for i, (t, v_, tr_) in enumerate(FOLDS)]))
        print(f"   concatenation, lambda chosen by LOSO: {csel:g};  regularisation-matched / joint training of the averaged logit with"
              f" per-head penalty 1e-3 = concatenation with lambda 1.6e-2 (w_eff = w_l / 4), bracketed by the grid 1e-2 .. 1e-1", flush=True)
        # diversity: correlation of the four heads' target logits, individual vs ensemble HTER; weight share per depth
        for t in DS:
            Z = np.stack([TS[(t, "none", l, 1e-3)] for l in LAYERS]); C = np.corrcoef(Z); iu = np.triu_indices(4, 1)
            ind = [hter(z, t + "t") for z in Z]; ens = hter(Z.mean(0), t + "t")
            hs = np.array([WN[(t, l, 1e-3)] for l in LAYERS]) / 4; cs = np.array(WN[(t, "cat", csel)])
            print(f"   target {t}: head logit correlation mean {C[iu].mean():.2f} (min {C[iu].min():.2f}) | head HTER " + "/".join(f"{h:.2f}" for h in ind)
                  + f" -> average {ens:.2f} | |w_eff| share per depth 3/6/9/12: heads " + "/".join(f"{x:.2f}" for x in hs / hs.sum())
                  + ", concatenation " + "/".join(f"{x:.2f}" for x in cs / cs.sum()), flush=True)
    sys.exit()
if a.zs and a.repr:
    def domain_probe(Ztr, dtr, Zte, dte, nd, lam=1e-3):
        """class-balanced multinomial L2 logistic regression (L-BFGS), standardised; returns balanced accuracy (%) on the test rows"""
        mu, sd = Ztr.mean(0), Ztr.std(0) + 1e-6; Ztr, Zte = (Ztr - mu) / sd, (Zte - mu) / sd
        W = torch.zeros(Ztr.shape[1] + 1, nd, device=dev, requires_grad=True); cw = 1 / torch.bincount(dtr, minlength=nd).float(); cw = cw / cw.sum() * nd
        opt = torch.optim.LBFGS([W], max_iter=200, line_search_fn="strong_wolfe")
        def f():
            opt.zero_grad(); z = F.cross_entropy(Ztr @ W[1:] + W[0], dtr, weight=cw) + lam * (W[1:] ** 2).sum(); z.backward(); return z
        opt.step(f); pr = (Zte @ W[1:] + W[0]).argmax(1)
        return 100 * np.mean([(pr[dte == k] == k).float().mean().item() for k in range(nd) if (dte == k).any()])

    def mmd(A, B):                                                                      # linear-kernel MMD^2 = squared distance of means
        return float(((A.mean(0) - B.mean(0)) ** 2).sum())

    print("\n== representation analysis of the frozen CLIP features (patch average, RGB+D+IR concatenated, standardised on the four train splits)", flush=True)
    print("   dataset probe: balanced accuracy (%) of a 4-way linear probe trained on the train splits, tested on the test splits (all / live only / spoof only; chance 25)")
    print("   R2 dataset / class: share of the feature variance explained by the dataset means / by the live-spoof means (pooled over datasets)")
    print("   MMD: class-conditional linear MMD^2 between datasets (live, spoof; mean over pairs) vs live-spoof MMD^2 within a dataset (mean over datasets)")
    print("   Fisher: between-class / within-class scatter (trace), within each dataset, mean", flush=True)
    for nn in ("mean", "zs-ls"):
        for l in LAYERS:
            Ztr = torch.cat([feats(d, l, nn) for d in DS]); dtr = torch.cat([torch.full((len(Y[d]),), i) for i, d in enumerate(DS)]).to(dev)
            ytr = torch.from_numpy(np.concatenate([Y[d] for d in DS])).to(dev)
            Zte = torch.cat([feats(d + "t", l, nn) for d in DS]); dte = torch.cat([torch.full((len(Y[d + "t"]),), i) for i, d in enumerate(DS)]).to(dev)
            yte = torch.from_numpy(np.concatenate([Y[d + "t"] for d in DS])).to(dev)
            acc = domain_probe(Ztr, dtr, Zte, dte, 4); acc_l = domain_probe(Ztr[ytr == 1], dtr[ytr == 1], Zte[yte == 1], dte[yte == 1], 4)
            acc_s = domain_probe(Ztr[ytr == 0], dtr[ytr == 0], Zte[yte == 0], dte[yte == 0], 4)
            Z = (Ztr - Ztr.mean(0)) / (Ztr.std(0) + 1e-6); tot = float((Z ** 2).sum())
            r2d = sum(float((dtr == k).sum()) * float((Z[dtr == k].mean(0) ** 2).sum()) for k in range(4)) / tot
            r2c = sum(float((ytr == c).sum()) * float((Z[ytr == c].mean(0) ** 2).sum()) for c in (0, 1)) / tot
            Zd = {k: {c: Z[(dtr == k) & (ytr == c)] for c in (0, 1)} for k in range(4)}
            pairs = [(i, j) for i in range(4) for j in range(i + 1, 4)]
            m_live = np.mean([mmd(Zd[i][1], Zd[j][1]) for i, j in pairs]); m_spoof = np.mean([mmd(Zd[i][0], Zd[j][0]) for i, j in pairs])
            m_cls = np.mean([mmd(Zd[k][1], Zd[k][0]) for k in range(4)])
            fis = np.mean([mmd(Zd[k][1], Zd[k][0]) / (float(Zd[k][1].var(0).sum()) + float(Zd[k][0].var(0).sum())) for k in range(4)])
            print(f"{'no text' if nn == 'mean' else 'text':7s} depth {l:2d} | dataset probe {acc:5.1f} / live {acc_l:5.1f} / spoof {acc_s:5.1f} | R2 dataset {r2d:.3f} class {r2c:.3f}"
                  f" | MMD live {m_live:7.1f} spoof {m_spoof:7.1f} vs class {m_cls:7.1f} | Fisher {fis:.3f}", flush=True)
    sys.exit()
if a.zs and a.matched:
    print("\n== matched missing modalities (MDAA Protocol 2+): heads trained and tested on the available modalities only; HTER/AUC: C P S W, mean", flush=True)
    def sub(d, l, nn, keep):
        Z = feats(d, l, nn); Z = Z.view(len(Z), len(MODALITIES), -1)
        return Z[:, [MODALITIES.index(m) for m in keep]].reshape(len(Z), -1)
    for nn, title in (("mean", "no text"), ("zs-ls", "text (LSTS)")):
        for k, keep in (("D", ("rgb", "ir")), ("I", ("rgb", "depth")), ("DI", ("rgb",))):
            r = []
            for t in DS:
                s_ = [d for d in DS if d != t]; y = torch.from_numpy(np.concatenate([Y[d] for d in s_])).to(dev)
                r.append(evaluate(np.mean([probe(torch.cat([sub(d, l, nn, keep) for d in s_]), y, sub(t + "t", l, nn, keep)) for l in LAYERS], 0), Y[t + "t"]))
            print(f"{title:12s} missing {k:3s} (trained on {'+'.join(keep):9s})", "  ".join(f"{z['HTER']:5.2f}/{z['AUC']:5.2f}" for z in r),
                  f"  mean {np.mean([z['HTER'] for z in r]):5.2f}/{np.mean([z['AUC'] for z in r]):5.2f}", flush=True)
    sys.exit()
if a.zs and a.boot:
    print(f"\n== paired bootstrap over test {a.boot_group}s ({a.boot} resamples" + (", live and spoof resampled separately" if a.boot_group == "image" else ", whole groups with all their images") + "): mean HTER over C P S W")
    rng = np.random.default_rng(0)
    if a.boot_group != "image":
        MEM = {}
        for t in DS:
            gi = {}
            for j, g in enumerate(G[t + "t"]): gi.setdefault(g[0 if a.boot_group == "subject" else 1], []).append(j)
            MEM[t] = [np.array(v) for v in gi.values()]
        print("groups per target: " + "  ".join(f"{t} {len(MEM[t])}" for t in DS), flush=True)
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
                yt = Y[t + "t"]; idx = (np.concatenate([rng.choice(np.flatnonzero(yt == c), (yt == c).sum()) for c in (0, 1)]) if a.boot_group == "image"
                       else np.concatenate([MEM[t][k] for k in rng.integers(0, len(MEM[t]), len(MEM[t]))]))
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
