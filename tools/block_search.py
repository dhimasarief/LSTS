"""Source-only search for the set of CLIP ViT-B/16 blocks read by the per-block heads (Protocol 1, C P S W).

Stage "extract": frozen CLIP ViT-B/16; for every image of every train and test split, all three modalities, the mean
  patch token after each of the 12 blocks.  Cached once in ../cache (outside the repository).
Stage "search": one class-balanced L2 logistic head per block (lambda 1e-3, full-batch L-BFGS, as in LSTS).  The
  per-block heads are averaged, so the LOSO score of any block set is the mean of cached per-block logits.  This lets
  every set of 4 blocks (495 sets) be evaluated exactly.  Optuna TPE (60 trials) is run on the same objective to check
  whether it finds the same set.  Test: heads trained on the three source datasets of each target, read once for the
  chosen sets.

Usage (from the LSTS folder):
  python tools/block_search.py --stage extract
  python tools/block_search.py --stage search
"""
import argparse
import itertools
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import clip
from torch.utils.data import DataLoader, Subset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lsts.data import MultiModalFAS, load_paths_config, MODALITIES  # noqa: E402
from lsts.metrics import evaluate  # noqa: E402

DS = ["C", "P", "S", "W"]
NB = 12          # blocks of ViT-B/16
SIZE = 4         # number of blocks per set (LSTS uses 4)
LAM = 1e-3       # L2 weight of the probe, as in LSTS
CACHE = os.path.join(os.path.dirname(ROOT), "cache")
OUT = os.path.join(os.path.dirname(ROOT), "results", "block_search")
dev = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------- extraction
def attn_parts(b, x, H):
    B, T, D = x.shape
    w, bi = b.attn.in_proj_weight, b.attn.in_proj_bias
    q, k, val = (z.view(B, T, H, D // H).transpose(1, 2) for z in F.linear(b.ln_1(x), w, bi).chunk(3, -1))
    return (q @ k.transpose(-1, -2) / (D // H) ** 0.5).softmax(-1), val


def block_out(b, x, H):
    A, val = attn_parts(b, x, H)
    B, T, D = x.shape
    x = x + b.attn.out_proj((A @ val).transpose(1, 2).reshape(B, T, D))
    return x + b.mlp(b.ln_2(x))


@torch.no_grad()
def block_means(v, x, H):
    """x [B,3,224,224] -> [B, 12, 768]: mean patch token after each block (CLS excluded), as LSTS' toks[l]."""
    t = v.conv1(x).flatten(2).permute(0, 2, 1)
    t = v.ln_pre(torch.cat([v.class_embedding.expand(len(x), 1, -1), t], 1) + v.positional_embedding)
    out = []
    for b in v.transformer.resblocks:
        t = block_out(b, t, H)
        out.append(t[:, 1:].mean(1))
    return torch.stack(out, 1)


def extract(cfg, bench, limit):
    cm, _ = clip.load("ViT-B/16", device="cpu", jit=False)
    v = cm.visual.float().to(dev).eval()
    for p in v.parameters():
        p.requires_grad_(False)
    H = v.transformer.resblocks[0].attn.num_heads
    # check the re-implemented block against CLIP's own residual block
    with torch.no_grad():
        t = torch.randn(2, 197, 768, device=dev)
        ref = v.transformer.resblocks[0](t.permute(1, 0, 2)).permute(1, 0, 2)
        print("block check max|diff| =", float((ref - block_out(v.transformer.resblocks[0], t, H)).abs().max()), flush=True)
    os.makedirs(CACHE, exist_ok=True)
    for d in DS:
        for split in ("train", "test"):
            path = os.path.join(CACHE, f"{d}_{split}.npz")
            if os.path.exists(path) and not limit:
                continue
            ds = MultiModalFAS(d, split, cfg, bench)
            if limit:
                ds = Subset(ds, range(min(limit, len(ds))))
            t0, feats, ys = time.time(), [], []
            for x, y, _ in DataLoader(ds, batch_size=64, num_workers=7):
                xs = torch.stack([x[m] for m in MODALITIES], 1).to(dev)
                B = xs.shape[0]
                f = block_means(v, xs.flatten(0, 1), H).view(B, len(MODALITIES), NB, -1)
                feats.append(f.half().cpu())
                ys.append(y)
            X = torch.cat(feats).numpy()
            Y = torch.cat(ys).numpy()
            print(f"{d} {split}: {len(Y)} images, {time.time() - t0:.0f}s", flush=True)
            if not limit:
                np.savez(path, feats=X, y=Y)


# ---------------------------------------------------------------- search
def load_split(d, split):
    z = np.load(os.path.join(CACHE, f"{d}_{split}.npz"))
    return torch.from_numpy(z["feats"]), z["y"]


def probe(tr, ytr, te):
    """class-balanced L2 logistic regression, full-batch L-BFGS (copied from tools/layer_hter.py)."""
    mu, sd = tr.mean(0), tr.std(0) + 1e-6
    tr, te = (tr - mu) / sd, (te - mu) / sd
    w = torch.zeros(tr.shape[1] + 1, device=dev, requires_grad=True)
    wt = torch.where(ytr == 1, 0.5 / (ytr == 1).float().mean(), 0.5 / (ytr == 0).float().mean())
    opt = torch.optim.LBFGS([w], max_iter=100, line_search_fn="strong_wolfe")

    def f():
        opt.zero_grad()
        z = F.binary_cross_entropy_with_logits(tr @ w[1:] + w[0], ytr.float(), weight=wt) + LAM * (w[1:] ** 2).sum()
        z.backward()
        return z

    opt.step(f)
    return (te @ w[1:] + w[0]).detach().cpu().numpy()


def block_logits(Xtr, ytr, Xte):
    """one head per block, all three modalities concatenated -> logits [12, N_te]"""
    yt = torch.from_numpy(ytr).to(dev)
    out = []
    for b in range(NB):
        tr = Xtr[:, :, b].flatten(1).float().to(dev)
        te = Xte[:, :, b].flatten(1).float().to(dev)
        out.append(probe(tr, yt, te))
    return np.stack(out)


def loso_folds(data):
    """12 folds as in LSTS run_loso: target t, validation source v, training on the other two sources."""
    folds = []
    for t in DS:
        s = [d for d in DS if d != t]
        for v_ in s:
            tr = [d for d in s if d != v_]
            Xtr = torch.cat([data[d][0] for d in tr])
            ytr = np.concatenate([data[d][1] for d in tr])
            folds.append((t, v_, block_logits(Xtr, ytr, data[v_][0]), data[v_][1]))
        print("LOSO target", t, "done", flush=True)
    return folds


def score_set(S, folds):
    per = [evaluate(L[list(S)].mean(0), y)["HTER"] for (_, _, L, y) in folds]
    return float(np.mean(per)), per


def test_logits(data, tests):
    res = {}
    for t in DS:
        s = [d for d in DS if d != t]
        Xtr = torch.cat([data[d][0] for d in s])
        ytr = np.concatenate([data[d][1] for d in s])
        res[t] = (block_logits(Xtr, ytr, tests[t][0]), tests[t][1])
    return res


def search(limit=None):
    import optuna

    cfg = load_paths_config(os.path.join(ROOT, "configs", "paths.json"))
    data = {d: load_split(d, "train") for d in DS}
    tests = {d: load_split(d, "test") for d in DS}
    os.makedirs(OUT, exist_ok=True)

    folds = loso_folds(data)
    per_block = {b: score_set((b,), folds)[0] for b in range(NB)}
    print("single-block LOSO HTER:", {b + 1: round(v, 2) for b, v in per_block.items()}, flush=True)

    combos = [tuple(c) for c in itertools.combinations(range(NB), SIZE)]
    t0 = time.time()
    scores = {c: score_set(c, folds)[0] for c in combos}
    print(f"exhaustive: {len(combos)} sets in {time.time() - t0:.0f}s", flush=True)
    ranked = sorted(scores.items(), key=lambda kv: kv[1])
    name = lambda c: ",".join(str(b + 1) for b in c)
    fixed = (2, 5, 8, 11)  # blocks 3, 6, 9, 12 (1-based) as in LSTS
    print("best 10 sets (LOSO HTER):", [(name(c), round(s, 2)) for c, s in ranked[:10]], flush=True)
    print("fixed 3,6,9,12 LOSO HTER:", round(scores[fixed], 2), "rank", [c for c, _ in ranked].index(fixed) + 1, flush=True)

    # Optuna TPE on the same objective, 60 trials
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=0))
    keys = {name(c): c for c in combos}
    study.optimize(lambda tr: scores[keys[tr.suggest_categorical("blocks", list(keys))]], n_trials=60)
    tpe_best = study.best_params["blocks"]
    tpe_first_hit = next((i + 1 for i, t in enumerate(study.trials) if t.params["blocks"] == name(ranked[0][0])), None)
    print(f"TPE 60 trials: best {tpe_best} LOSO {study.best_value:.2f}; exhaustive best {name(ranked[0][0])} "
          f"{ranked[0][1]:.2f}; exhaustive optimum first found at trial {tpe_first_hit}", flush=True)

    # test: heads trained on the three sources of each target, chosen sets read once
    T = test_logits(data, tests)
    sets = {"3,6,9,12 (LSTS)": fixed, "exhaustive best": ranked[0][0], "TPE best": keys[tpe_best]}
    test = {}
    for label, S in sets.items():
        per = {t: evaluate(T[t][0][list(S)].mean(0), T[t][1]) for t in DS}
        test[label] = {"blocks": name(S), "per_target": {t: {"HTER": r["HTER"], "AUC": r["AUC"]} for t, r in per.items()},
                       "mean_HTER": float(np.mean([r["HTER"] for r in per.values()])),
                       "mean_AUC": float(np.mean([r["AUC"] for r in per.values()]))}
        print(label, name(S), "test mean HTER", round(test[label]["mean_HTER"], 2), "AUC", round(test[label]["mean_AUC"], 2),
              {t: round(r["HTER"], 2) for t, r in per.items()}, flush=True)

    out = {"single_block_loso": {b + 1: v for b, v in per_block.items()},
           "fixed_3_6_9_12_loso": scores[fixed], "exhaustive_top10": [(name(c), s) for c, s in ranked[:10]],
           "tpe": {"best": tpe_best, "best_loso": study.best_value, "exhaustive_best": name(ranked[0][0]),
                   "exhaustive_best_loso": ranked[0][1], "first_hit_trial": tpe_first_hit},
           "test": test}
    with open(os.path.join(OUT, "block_search.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("saved", os.path.join(OUT, "block_search.json"), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["extract", "search"], required=True)
    ap.add_argument("--limit", type=int, default=0, help="extract only a few images per split (smoke test, no cache)")
    a = ap.parse_args()
    cfg = load_paths_config(os.path.join(ROOT, "configs", "paths.json"))
    bench = os.path.join(ROOT, "MMDG-Benchmark")
    if a.stage == "extract":
        extract(cfg, bench, a.limit)
    else:
        search()
