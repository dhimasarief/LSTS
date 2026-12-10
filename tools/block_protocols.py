"""Protocols 1, 2, 2+ and 3 for the readouts compared in the paper (cached features, same head as block_search_permod).

Readouts (identical features and loss; only the block placement and the number of heads differ):
  fixed_3_6_9_12 : one head per block 3, 6, 9, 12 reading all three modalities at that block; logits averaged
  uniform_9      : one head reading all three modalities at block 9
  chosen         : one head, RGB at block 9, depth at block 1, IR at block 1 (LOSO-selected, TPE seeds 0 and 1)

Protocols follow tools/layer_hter.py:
  P1  : complete test splits (leave-one-dataset-out, heads trained on the three sources of each target)
  P2  : one or more modalities missing at test (D, I, D&I); the missing block is set to 0 after standardisation.
        Reported per drop setting and as the mean of D, I, D&I.
  P2+ : depth and IR missing in training, each training image independently with p = 0.7 (one fixed draw, seed 0).
        Statistics come from the present images of each modality; missing blocks are set to 0 in training.
        Test splits complete.
  P3  : train C+W -> test P+S pooled, and P+S -> test C+W pooled (test sets pooled, one HTER).

HTER at the equal-error threshold of each evaluated set (lsts.metrics.evaluate); AUC is threshold-free.
No test data is used to choose anything here; the readouts are fixed before this script runs.

Usage (from the LSTS folder):  python tools/block_protocols.py
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from lsts.metrics import evaluate  # noqa: E402
from block_search_permod import DS, LAM, dev, load_split, feat  # noqa: E402

OUT = os.path.join(os.path.dirname(ROOT), "results", "block_protocols")
MODS = ["rgb", "depth", "ir"]
DROPS = {"D": ("depth",), "I": ("ir",), "DI": ("depth", "ir")}
READOUTS = {
    "fixed_3_6_9_12": [(3, 3, 3), (6, 6, 6), (9, 9, 9), (12, 12, 12)],
    "uniform_9": [(9, 9, 9)],
    "chosen_rgb9_d1_ir1": [(9, 1, 1)],
}


def probe(tr, ytr, te, drop=(), trmiss=None):
    """class-balanced L2 logistic regression (lambda 1e-3, L-BFGS strong-Wolfe), as tools/layer_hter.py.
    drop: modalities missing at test (block zeroed after standardisation).
    trmiss: [N, 3] bool, True = missing, for Protocol 2+ (statistics from present images only; zeroed in training)."""
    M, Dm = len(MODS), tr.shape[1] // len(MODS)
    if trmiss is None:
        mu, sd = tr.mean(0), tr.std(0) + 1e-6
    else:
        v = tr.view(len(tr), M, Dm)
        mu = torch.zeros(M, Dm, device=dev); sd = torch.ones(M, Dm, device=dev)
        for k in range(M):
            pr = v[~trmiss[:, k], k]
            mu[k] = pr.mean(0); sd[k] = pr.std(0) + 1e-6
        mu, sd = mu.flatten(), sd.flatten()
    tr, te = (tr - mu) / sd, (te - mu) / sd
    if trmiss is not None:
        tr = (tr.view(len(tr), M, Dm) * (~trmiss)[..., None]).flatten(1)
    if drop:
        te = te.view(len(te), M, Dm).clone()
        for m in drop:
            te[:, MODS.index(m)] = 0
        te = te.flatten(1)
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


def readout_logits(readout, Xtr, ytr, Xte, drop=(), trmiss=None):
    """mean of the per-head logits of one readout"""
    return np.mean([probe(feat(Xtr, c), ytr, feat(Xte, c), drop, trmiss) for c in readout], 0)


def cat_sources(data, srcs, part):
    return torch.cat([data[s][part] for s in srcs])


def summarise(per):
    """per: {target: (HTER, AUC)} -> dict with per-target values and the mean over targets"""
    return {"per_target": {t: {"HTER": h, "AUC": a} for t, (h, a) in per.items()},
            "mean_HTER": float(np.mean([h for h, _ in per.values()])),
            "mean_AUC": float(np.mean([a for _, a in per.values()]))}


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    tr_data = {d: load_split(d, "train") for d in DS}
    te_data = {d: load_split(d, "test") for d in DS}
    res = {}

    # P1 (complete test) and P2 (missing at test)
    for name, readout in READOUTS.items():
        res[name] = {"P1": {}, "P2": {}}
        for drop_name, drop in [("none", ())] + list(DROPS.items()):
            per = {}
            for t in DS:
                srcs = [s for s in DS if s != t]
                ytr = torch.from_numpy(np.concatenate([tr_data[s][1] for s in srcs])).to(dev)
                logits = readout_logits(readout, cat_sources(tr_data, srcs, 0), ytr, te_data[t][0], drop)
                r = evaluate(logits, te_data[t][1])
                per[t] = (r["HTER"], r["AUC"])
            key = "P1" if drop_name == "none" else "P2"
            if drop_name == "none":
                res[name]["P1"] = summarise(per)
            else:
                res[name]["P2"][drop_name] = summarise(per)
            print(f"{name:20s} {drop_name:4s} " + "  ".join(f"{t}:{h:5.2f}/{a:5.2f}" for t, (h, a) in per.items())
                  + f"  mean {np.mean([h for h, _ in per.values()]):5.2f}/{np.mean([a for _, a in per.values()]):5.2f}"
                  f"  ({time.time() - t0:.0f}s)", flush=True)
        p2 = res[name]["P2"]
        res[name]["P2_mean_D_I_DI"] = {
            "mean_HTER": float(np.mean([p2[k]["mean_HTER"] for k in DROPS])),
            "mean_AUC": float(np.mean([p2[k]["mean_AUC"] for k in DROPS]))}

    # P2+ (missing in training, depth and IR with p = 0.7 per image, fixed draw)
    g = torch.Generator().manual_seed(0)
    MS = {d: torch.cat([torch.zeros(len(tr_data[d][1]), 1, dtype=torch.bool),
                        torch.rand(len(tr_data[d][1]), 2, generator=g) < 0.7], 1).to(dev) for d in DS}
    for name, readout in READOUTS.items():
        per = {}
        for t in DS:
            srcs = [s for s in DS if s != t]
            ytr = torch.from_numpy(np.concatenate([tr_data[s][1] for s in srcs])).to(dev)
            ms = torch.cat([MS[s] for s in srcs])
            logits = readout_logits(readout, cat_sources(tr_data, srcs, 0), ytr, te_data[t][0], (), ms)
            r = evaluate(logits, te_data[t][1])
            per[t] = (r["HTER"], r["AUC"])
        res[name]["P2plus"] = summarise(per)
        print(f"{name:20s} P2+  " + "  ".join(f"{t}:{h:5.2f}/{a:5.2f}" for t, (h, a) in per.items())
              + f"  mean {np.mean([h for h, _ in per.values()]):5.2f}/{np.mean([a for _, a in per.values()]):5.2f}"
              f"  ({time.time() - t0:.0f}s)", flush=True)

    # P3 (two sources for training, two pooled targets)
    for name, readout in READOUTS.items():
        out = {}
        for src, tgt in ((("C", "W"), ("P", "S")), (("P", "S"), ("C", "W"))):
            ytr = torch.from_numpy(np.concatenate([tr_data[s][1] for s in src])).to(dev)
            Xte = torch.cat([te_data[t][0] for t in tgt])
            yte = np.concatenate([te_data[t][1] for t in tgt])
            logits = readout_logits(readout, cat_sources(tr_data, src, 0), ytr, Xte)
            r = evaluate(logits, yte)
            out["".join(src) + "->" + "".join(tgt)] = {"HTER": r["HTER"], "AUC": r["AUC"]}
        res[name]["P3"] = out
        print(f"{name:20s} P3   " + "  ".join(f"{k}: {v['HTER']:5.2f}/{v['AUC']:5.2f}" for k, v in out.items())
              + f"  ({time.time() - t0:.0f}s)", flush=True)

    with open(os.path.join(OUT, "protocols.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, default=float)
    print("saved", os.path.join(OUT, "protocols.json"), f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
