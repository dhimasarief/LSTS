"""Why does fine-tuning generalize worse than the frozen readout?  Protocol 1, no text (the readout of Table VII, 'clip').

For each sub-protocol, CLIP ViT-B/16 (shared by RGB / depth / IR) is fine-tuned end to end on the three source train
splits with the four per-depth linear heads of the readout (layers 3, 6, 9, 12; class-balanced BCE per head):
  ft   : full fine-tuning, heads initialised at zero
  lpft : linear probe, then fine-tune (Kumar et al., ICLR 2022): heads initialised at the L-BFGS probe of the frozen model
Fixed recipe (not tuned): AdamW, lr 1e-5 backbone / 1e-3 heads, weight decay 0.1, batch 32 triplets, 3 epochs, cosine
schedule with 100 warm-up steps, fp16 autocast, horizontal flip.  The standardisation of each head input is
the one of the frozen source features, kept fixed.
After every epoch the backbone is frozen again and evaluated with
  (a) its own jointly trained heads,
  (b) the SAME heads as LSTS: L-BFGS class-balanced L2 logistic regression (lambda 1e-3) refitted on its features,
on the official source VAL splits (source-only epoch selection) and on the target TEST split (reported for every epoch,
never used for selection).  Feature drift: linear CKA (Kornblith et al., ICML 2019) between frozen and fine-tuned patch
averages per depth, on source train and on target test images.
Usage: python tools/finetune_analysis.py [--limit N] [--targets CPSW] [--epochs 3]
"""
import argparse, math, os, sys, time
import clip, numpy as np, torch, torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Subset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from lsts.data import MultiModalFAS, load_paths_config
from lsts.metrics import evaluate
from lsts.templates import MODALITIES

ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--targets", default="CPSW")
ap.add_argument("--epochs", type=int, default=3); ap.add_argument("--lam", type=float, default=1e-3)
ap.add_argument("--variants", default="ft,lpft")
ap.add_argument("--text", action="store_true", help="full LSTS input: each modality's patch average + its zero-shot live - spoof text score, computed by the encoder being fine-tuned (prompts of tools/layer_hter.py)"); a = ap.parse_args(); dev = "cuda"
LAYERS, DS = (3, 6, 9, 12), "CPSW"
cfg, bench = load_paths_config(os.path.join(ROOT, "configs", "paths.json")), os.path.join(ROOT, "MMDG-Benchmark")


def load(name, split, train=False):
    ds = MultiModalFAS(name, split, cfg, bench, train=train, aug="flip")
    return Subset(ds, np.random.default_rng(0).permutation(len(ds))[:a.limit].tolist()) if a.limit else ds


NOUN = {"rgb": "a photo", "depth": "a depth map", "ir": "an infrared image"}          # as tools/layer_hter.py
LIVE = ("a real human face", "a live person in front of the camera", "a genuine face with natural skin", "a three-dimensional face of a living person", "a bare face without any covering")
SPOOF = ("a face printed on paper", "a face shown on a screen", "a person wearing a mask", "a fake face made of plastic or silicone", "a flat picture of a face held in front of the camera")
if a.text:
    _cm = clip.load("ViT-B/16", device="cpu", jit=False)[0].float().to(dev).eval()
    with torch.no_grad():
        _enc = lambda m, ps: F.normalize(_cm.encode_text(clip.tokenize([f"{NOUN[m]} of {p}." for p in ps]).to(dev)), dim=-1)
        TXT = {m: _enc(m, LIVE).mean(0) - _enc(m, SPOOF).mean(0) for m in MODALITIES}
    del _cm


def new_visual():
    return clip.load("ViT-B/16", device="cpu", jit=False)[0].float().visual.to(dev)


def tokens(v, x, m=None):
    t = v.conv1(x).flatten(2).permute(0, 2, 1)
    t = v.ln_pre(torch.cat([v.class_embedding.to(t.dtype).expand(len(x), 1, -1), t], 1) + v.positional_embedding.to(t.dtype)); out = {}
    for l, b in enumerate(v.transformer.resblocks, 1):
        t = b(t.permute(1, 0, 2)).permute(1, 0, 2)
        if l in LAYERS: out[l] = t[:, 1:].mean(1)
    if a.text:                                                                       # zero-shot score of this (possibly fine-tuned) encoder
        o = v.ln_post(t[:, 0]) @ v.proj; sc = (o / o.norm(dim=-1, keepdim=True)).float() @ TXT[m]
        for l in LAYERS: out[l] = torch.cat([out[l], sc[:, None].to(out[l].dtype)], 1)
    return out


def forward(v, x):
    o = {m: tokens(v, x[m].to(dev, non_blocking=True), m) for m in MODALITIES}
    return {l: torch.cat([o[m][l] for m in MODALITIES], 1) for l in LAYERS}


@torch.no_grad()
def extract(v, ds):
    v.eval(); ft, ys = {l: [] for l in LAYERS}, []
    for x, y, _ in DataLoader(ds, 64, num_workers=7):
        with torch.autocast("cuda", torch.float16):
            o = forward(v, x)
        for l in LAYERS: ft[l].append(o[l].half())
        ys.append(y)
    return {l: torch.cat(ft[l]) for l in LAYERS}, torch.cat(ys).numpy()


def probe(tr, ytr, te_list, mu, sd):
    """as tools/layer_hter.py (standardisation given); returns weights and the logits of every te"""
    tr = (tr.float() - mu) / sd
    w = torch.zeros(tr.shape[1] + 1, device=dev, requires_grad=True)
    wt = torch.where(ytr == 1, 0.5 / (ytr == 1).float().mean(), 0.5 / (ytr == 0).float().mean())
    opt = torch.optim.LBFGS([w], max_iter=100, line_search_fn="strong_wolfe")
    def f():
        opt.zero_grad(); z = F.binary_cross_entropy_with_logits(tr @ w[1:] + w[0], ytr.float(), weight=wt) + a.lam * (w[1:] ** 2).sum(); z.backward(); return z
    opt.step(f); w = w.detach()
    return w, [(((te.float() - mu) / sd) @ w[1:] + w[0]).cpu().numpy() for te in te_list]


def cka(X, Y, n=3000):
    idx = torch.from_numpy(np.random.default_rng(0).permutation(len(X))[:n]).to(X.device)
    X, Y = X[idx].float(), Y[idx].float(); X, Y = X - X.mean(0), Y - Y.mean(0)
    return float((Y.T @ X).norm() ** 2 / ((X.T @ X).norm() * (Y.T @ Y).norm()))


def fmt(z): return f"{z['HTER']:5.2f}/{z['AUC']:5.2f}"


summary = {}
for t in a.targets:
    s = [d for d in DS if d != t]; t0 = time.time()
    trn = ConcatDataset([load(d, "train", train=True) for d in s])        # flip-augmented, for fine-tuning
    trn_eval, val, tst = ConcatDataset([load(d, "train") for d in s]), ConcatDataset([load(d, "val") for d in s]), load(t, "test")
    v = new_visual()
    F0 = {k: extract(v, ds) for k, ds in (("train", trn_eval), ("val", val), ("test", tst))}
    ytr = torch.from_numpy(F0["train"][1]).to(dev)
    MU = {l: F0["train"][0][l].float().mean(0) for l in LAYERS}; SD = {l: F0["train"][0][l].float().std(0) + 1e-6 for l in LAYERS}

    def assess(Fx, joint=None):
        """Fx: features of (train, val, test).  Refitted L-BFGS heads (as LSTS) and, if given, the jointly trained heads."""
        W, outv, outt = {}, [], []
        for l in LAYERS:
            W[l], (pv, pt) = probe(Fx["train"][0][l], ytr, [Fx["val"][0][l], Fx["test"][0][l]], MU[l], SD[l]); outv.append(pv); outt.append(pt)
        r = {"refit_val": evaluate(np.mean(outv, 0), Fx["val"][1]), "refit_test": evaluate(np.mean(outt, 0), Fx["test"][1])}
        if joint is not None:
            g = lambda k: np.mean([(((Fx[k][0][l].float() - MU[l]) / SD[l]) @ joint[l][1:] + joint[l][0]).cpu().numpy() for l in LAYERS], 0)
            r["joint_val"], r["joint_test"] = evaluate(g("val"), Fx["val"][1]), evaluate(g("test"), Fx["test"][1])
        return W, r

    W0, r0 = assess(F0)
    print(f"\n==== target {t} (sources {''.join(s)}): {len(trn_eval)} train, {len(val)} source val, {len(tst)} test triplets", flush=True)
    print(f"frozen       refit heads: source val {fmt(r0['refit_val'])}  target {fmt(r0['refit_test'])}", flush=True)
    summary.setdefault("frozen", {})[t] = (r0["refit_val"], r0["refit_test"])
    pos = (ytr == 1).float().mean(); wpos, wneg = 0.5 / pos, 0.5 / (1 - pos)

    for var in a.variants.split(","):
        torch.manual_seed(0); v = new_visual()
        heads = torch.nn.ParameterDict({str(l): torch.nn.Parameter(W0[l].clone() if var == "lpft" else torch.zeros_like(W0[l])) for l in LAYERS})
        opt = torch.optim.AdamW([{"params": v.parameters(), "lr": 1e-5}, {"params": heads.parameters(), "lr": 1e-3}], weight_decay=0.1)
        dl = DataLoader(trn, 32, shuffle=True, num_workers=7, drop_last=True, generator=torch.Generator().manual_seed(0))
        total, warm, step = a.epochs * len(dl), 100, 0
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(i, total) / total)))
        scaler = torch.amp.GradScaler("cuda"); hist = []
        for ep in range(1, a.epochs + 1):
            v.train(); run = 0.0
            for x, y, _ in dl:
                y = y.to(dev).float(); wt = torch.where(y == 1, wpos, wneg)
                with torch.autocast("cuda", torch.float16):
                    o = forward(v, x)
                loss = sum(F.binary_cross_entropy_with_logits(((o[l].float() - MU[l]) / SD[l]) @ heads[str(l)][1:] + heads[str(l)][0], y, weight=wt) for l in LAYERS) / len(LAYERS)
                opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step(); step += 1; run += loss.item()
            Fe = {k: extract(v, ds) for k, ds in (("train", trn_eval), ("val", val), ("test", tst))}
            _, r = assess(Fe, joint={l: heads[str(l)].detach() for l in LAYERS})
            c_tr = [cka(F0["train"][0][l], Fe["train"][0][l]) for l in LAYERS]; c_te = [cka(F0["test"][0][l], Fe["test"][0][l]) for l in LAYERS]
            hist.append((r, c_tr, c_te))
            print(f"{var:5s} ep {ep}  loss {run / len(dl):.4f} | joint heads: source val {fmt(r['joint_val'])}  target {fmt(r['joint_test'])}"
                  f" | refit heads: source val {fmt(r['refit_val'])}  target {fmt(r['refit_test'])}"
                  f" | CKA(frozen, ft) L3/6/9/12 source " + " ".join(f"{c:.3f}" for c in c_tr) + "  target " + " ".join(f"{c:.3f}" for c in c_te)
                  + f"  [{(time.time() - t0) / 60:.1f} min]", flush=True)
        b = int(np.argmin([h[0]["refit_val"]["HTER"] for h in hist]))           # epoch chosen on SOURCE val only
        summary.setdefault(var, {})[t] = (hist[b][0]["refit_val"], hist[b][0]["refit_test"], hist[b][0]["joint_test"], b + 1, hist[b][1], hist[b][2])
        print(f"{var:5s} epoch selected on source val: {b + 1}", flush=True)
        del v, opt, heads; torch.cuda.empty_cache()

print(f"\n== Summary, Protocol 1 {'with' if a.text else 'without'} text, epoch chosen on source val; HTER/AUC: " + " ".join(a.targets) + ", mean")
for k, d in summary.items():
    rows = [("refit heads, source val", 0), ("refit heads, target", 1)] + ([("joint heads, target", 2)] if k != "frozen" else [])
    for name, i in rows:
        z = [d[t][i] for t in a.targets]
        print(f"{k:6s} {name:24s}", "  ".join(fmt(q) for q in z), f"  mean {np.mean([q['HTER'] for q in z]):5.2f}/{np.mean([q['AUC'] for q in z]):5.2f}", flush=True)
    if k != "frozen":
        print(f"{k:6s} epochs {[d[t][3] for t in a.targets]}  CKA source (L3/6/9/12, mean over targets) "
              + " ".join(f"{np.mean([d[t][4][j] for t in a.targets]):.3f}" for j in range(4))
              + "  target " + " ".join(f"{np.mean([d[t][5][j] for t in a.targets]):.3f}" for j in range(4)), flush=True)
