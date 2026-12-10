"""Data for the paper figures (Protocol 1, C P S W), source-only choices, test used only for reporting.

  1. single-depth curve: LOSO and test HTER of one head at uniform depth d = 1..12
  2. modality share: share of the score variance of each modality in the converged head of the
     chosen configuration (9, 1, 1), trained on the three sources of each target
  3. lambda sensitivity: LOSO and test HTER of the chosen configuration for several L2 weights.
     lambda is chosen on LOSO only; the test values are shown for the sensitivity curve.

Usage (from the LSTS folder):  python tools/paper_figs.py
"""
import json, os, sys
import numpy as np
import torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tools"))
import block_search_permod as bsp
from block_search_permod import DS, MOD, load_split, feat, probe, loso_score, test_score
from lsts.metrics import evaluate

OUT = os.path.join(os.path.dirname(ROOT), "results", "paper_figs")
CHOSEN = (9, 1, 1)
LAMS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]


def test_logits(cfg, data, tests):
    out = {}
    for t in DS:
        s = [d for d in DS if d != t]
        Xtr = torch.cat([feat(data[d][0], cfg) for d in s])
        ytr = torch.from_numpy(np.concatenate([data[d][1] for d in s])).to(bsp.dev)
        out[t] = (probe(Xtr, ytr, feat(tests[t][0], cfg)), tests[t][1])
    return out


def mean_test(cfg, data, tests):
    per = {t: evaluate(l, y) for t, (l, y) in test_logits(cfg, data, tests).items()}
    return float(np.mean([r["HTER"] for r in per.values()])), float(np.mean([r["AUC"] for r in per.values()])), {t: r["HTER"] for t, r in per.items()}


def share(cfg, data):
    """share of score variance per modality for the converged head; one value per held-out target"""
    res = {}
    for t in DS:
        s = [d for d in DS if d != t]
        Xtr = torch.cat([feat(data[d][0], cfg) for d in s]).float()
        ytr = torch.from_numpy(np.concatenate([data[d][1] for d in s])).to(bsp.dev)
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        Z = (Xtr - mu) / sd
        w = torch.zeros(Z.shape[1] + 1, device=bsp.dev, requires_grad=True)
        wt = torch.where(ytr == 1, 0.5 / (ytr == 1).float().mean(), 0.5 / (ytr == 0).float().mean())
        opt = torch.optim.LBFGS([w], max_iter=100, line_search_fn="strong_wolfe")
        def f():
            opt.zero_grad()
            z = torch.nn.functional.binary_cross_entropy_with_logits(Z @ w[1:] + w[0], ytr.float(), weight=wt) + bsp.LAM * (w[1:] ** 2).sum()
            z.backward(); return z
        for _ in range(3):
            opt.step(f)
        W = w[1:].detach().view(3, -1); Zv = Z.view(len(Z), 3, -1)
        v = torch.stack([(Zv[:, i] @ W[i]).var() for i in range(3)])
        res[t] = (v / v.sum()).tolist()
    return res


def main():
    os.makedirs(OUT, exist_ok=True)
    data = {d: load_split(d, "train") for d in DS}
    tests = {d: load_split(d, "test") for d in DS}
    res = {"uniform": {}, "share": {}, "lambda": {}}
    for d in range(1, 13):
        cfg = (d, d, d)
        loso = loso_score(cfg, data)[0]
        h, a, per = mean_test(cfg, data, tests)
        res["uniform"][d] = {"loso": loso, "test_HTER": h, "test_AUC": a, "per_target": per}
        print("uniform", d, round(loso, 2), round(h, 2), flush=True)
    res["share"] = share(CHOSEN, data)
    print("share", {t: [round(x, 3) for x in v] for t, v in res["share"].items()}, flush=True)
    for lam in LAMS:
        bsp.LAM = lam
        loso = loso_score(CHOSEN, data)[0]
        h, a, per = mean_test(CHOSEN, data, tests)
        res["lambda"][str(lam)] = {"loso": loso, "test_HTER": h, "test_AUC": a}
        print("lambda", lam, round(loso, 2), round(h, 2), flush=True)
    bsp.LAM = 1e-3
    with open(os.path.join(OUT, "paper_figs.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print("saved", flush=True)


if __name__ == "__main__":
    main()
