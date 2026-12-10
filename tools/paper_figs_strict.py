"""Data for the paper figures under the strict per-target protocol.

  1. single-block curve (one head, one block shared by all modalities, d = 1..12):
       per-target LOSO (the three folds that hold the target out, from results/block_exhaustive/loso_all.jsonl)
       and per-target test HTER (head trained on the three other datasets), averaged over the four targets.
  2. modality share for each target's own selected configuration, trained on the three other datasets.
     Share = Var(term_m) / sum_m Var(term_m), covariances ignored (as in the paper).

Writes results/block_strict/paper_figs_strict.json.

Usage (from the LSTS folder):  python tools/paper_figs_strict.py
"""
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import block_search_permod as B  # noqa: E402
import strict_protocols as S  # noqa: E402
from lsts.metrics import evaluate  # noqa: E402

OUT = os.path.join(os.path.dirname(ROOT), "results", "block_strict")
DS = B.DS


def share(cfg, Xtr_raw, ytr):
    Xtr = B.feat(Xtr_raw, cfg).float()
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Z = (Xtr - mu) / sd
    w = torch.zeros(Z.shape[1] + 1, device=B.dev, requires_grad=True)
    wt = torch.where(ytr == 1, 0.5 / (ytr == 1).float().mean(), 0.5 / (ytr == 0).float().mean())
    opt = torch.optim.LBFGS([w], max_iter=100, line_search_fn="strong_wolfe")

    def f():
        opt.zero_grad()
        z = torch.nn.functional.binary_cross_entropy_with_logits(Z @ w[1:] + w[0], ytr.float(), weight=wt) \
            + B.LAM * (w[1:] ** 2).sum()
        z.backward()
        return z

    for _ in range(3):
        opt.step(f)
    W = w[1:].detach().view(3, -1)
    Zv = Z.view(len(Z), 3, -1)
    v = torch.stack([(Zv[:, i] @ W[i]).var() for i in range(3)])
    return (v / v.sum()).tolist()


def main():
    rows = [json.loads(l) for l in open(os.path.join(os.path.dirname(ROOT), "results", "block_exhaustive",
                                                    "loso_all.jsonl"), encoding="utf-8")]
    uni = {r["cfg"][0]: r for r in rows if r["cfg"][0] == r["cfg"][1] == r["cfg"][2]}
    train = {d: B.load_split(d, "train") for d in DS}
    tests = {d: B.load_split(d, "test") for d in DS}
    sel = S.selections()
    res = {"uniform": {}, "share": {}}
    # 1. single-block curve
    for d in range(1, 13):
        loso_t = {}
        test_t = {}
        for i, t in enumerate(DS):
            loso_t[t] = float(np.mean(uni[d]["folds"][3 * i:3 * i + 3]))
            srcs = [s for s in DS if s != t]
            Xtr = torch.cat([train[s][0] for s in srcs])
            ytr = torch.from_numpy(np.concatenate([train[s][1] for s in srcs])).to(B.dev)
            L = S.P.readout_logits([(d, d, d)], Xtr, ytr, tests[t][0])
            test_t[t] = float(evaluate(L, tests[t][1])["HTER"])
        res["uniform"][d] = {"loso_per_target": loso_t, "loso_mean": float(np.mean(list(loso_t.values()))),
                             "test_per_target": test_t, "test_mean": float(np.mean(list(test_t.values())))}
        print("block", d, round(res["uniform"][d]["loso_mean"], 2), round(res["uniform"][d]["test_mean"], 2), flush=True)
    # 2. shares for each target's own configuration
    for t in DS:
        srcs = [s for s in DS if s != t]
        Xtr = torch.cat([train[s][0] for s in srcs])
        ytr = torch.from_numpy(np.concatenate([train[s][1] for s in srcs])).to(B.dev)
        res["share"][t] = {"cfg": list(sel[t]["search"]), "share": share(sel[t]["search"], Xtr, ytr)}
        print("share", t, sel[t]["search"], [round(x, 3) for x in res["share"][t]["share"]], flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "paper_figs_strict.json"), "w"), indent=1, default=float)
    print("saved", flush=True)


if __name__ == "__main__":
    main()
