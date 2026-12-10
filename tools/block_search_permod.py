"""Source-only search over a PER-MODALITY block position (Protocol 1, C P S W).

Each modality m gets its own block d_m in {1..12}.  One class-balanced L2 logistic head (lambda 1e-3, L-BFGS, as in
LSTS) reads the concatenation [z_rgb(d_rgb); z_depth(d_depth); z_ir(d_ir)], i.e. 3 x 768 dims.  Search space: 12^3 = 1728
configurations.  Objective: mean LOSO HTER on the source datasets (12 folds).  The chosen configuration is evaluated
once on the target test splits (heads trained on the three source datasets of each target).

Features come from ../cache written by tools/block_search.py (stage extract): mean patch token after each block.

Usage (from the LSTS folder):
  python tools/block_search_permod.py --time 1          # time a few configurations
  python tools/block_search_permod.py --trials 200 --seed 0
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lsts.metrics import evaluate  # noqa: E402

DS = ["C", "P", "S", "W"]
NB = 12
LAM = 1e-3
CACHE = os.path.join(os.path.dirname(ROOT), "cache")
OUT = os.path.join(os.path.dirname(ROOT), "results", "block_search_permod")
dev = "cuda" if torch.cuda.is_available() else "cpu"
MOD = {"rgb": 0, "depth": 1, "ir": 2}


def load_split(d, split):
    z = np.load(os.path.join(CACHE, f"{d}_{split}.npz"))
    return torch.from_numpy(z["feats"]).to(dev), z["y"]          # [N, 3, 12, 768] half on GPU


def feat(X, cfg):
    """cfg = (d_rgb, d_depth, d_ir), 1-based blocks -> [N, 3*768] float"""
    return torch.cat([X[:, MOD[m], cfg[MOD[m]] - 1].float() for m in ("rgb", "depth", "ir")], 1)


def probe(tr, ytr, te):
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


def loso_score(cfg, data):
    """mean HTER over the 12 LOSO folds (same folds as tools/block_search.py)"""
    r = []
    for t in DS:
        s = [d for d in DS if d != t]
        for v in s:
            tr = [d for d in s if d != v]
            Xtr = torch.cat([feat(data[d][0], cfg) for d in tr])
            ytr = torch.from_numpy(np.concatenate([data[d][1] for d in tr])).to(dev)
            logits = probe(Xtr, ytr, feat(data[v][0], cfg))
            r.append(evaluate(logits, data[v][1])["HTER"])
    return float(np.mean(r)), r


def test_score(cfg, data, tests):
    per = {}
    for t in DS:
        s = [d for d in DS if d != t]
        Xtr = torch.cat([feat(data[d][0], cfg) for d in s])
        ytr = torch.from_numpy(np.concatenate([data[d][1] for d in s])).to(dev)
        logits = probe(Xtr, ytr, feat(tests[t][0], cfg))
        per[t] = evaluate(logits, tests[t][1])
    return {"mean_HTER": float(np.mean([r["HTER"] for r in per.values()])),
            "mean_AUC": float(np.mean([r["AUC"] for r in per.values()])),
            "per_target": {t: {"HTER": r["HTER"], "AUC": r["AUC"]} for t, r in per.items()}}


def name(cfg):
    return f"rgb{cfg[0]}-d{cfg[1]}-ir{cfg[2]}"


def main():
    import optuna

    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--time", type=int, default=0, help="time this many configurations and exit")
    a = ap.parse_args()
    data = {d: load_split(d, "train") for d in DS}
    tests = {d: load_split(d, "test") for d in DS}
    if a.time:
        for cfg in [(3, 6, 9), (12, 12, 12), (9, 3, 3)][: a.time]:
            t0 = time.time()
            m, _ = loso_score(cfg, data)
            print(name(cfg), "LOSO", round(m, 2), f"{time.time() - t0:.1f}s per config", flush=True)
        return
    os.makedirs(OUT, exist_ok=True)
    cache, calls = {}, [0]

    def obj(trial):
        cfg = (trial.suggest_int("rgb", 1, NB), trial.suggest_int("depth", 1, NB), trial.suggest_int("ir", 1, NB))
        if cfg not in cache:
            cache[cfg] = loso_score(cfg, data)[0]
            calls[0] += 1
            if calls[0] % 25 == 0:
                print(f"  {calls[0]} configs evaluated, best so far {min(cache.values()):.2f}", flush=True)
        return cache[cfg]

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=a.seed))
    t0 = time.time()
    study.optimize(obj, n_trials=a.trials)
    best = (study.best_params["rgb"], study.best_params["depth"], study.best_params["ir"])
    print(f"TPE seed {a.seed}: {a.trials} trials ({len(cache)} distinct configs, {time.time() - t0:.0f}s); "
          f"best {name(best)} LOSO {study.best_value:.2f}", flush=True)
    res = {"seed": a.seed, "trials": a.trials, "distinct_configs": len(cache), "best": name(best),
           "loso_best": study.best_value,
           "first_trial_at_best": next(i + 1 for i, t in enumerate(study.trials) if t.value == study.best_value),
           "test": test_score(best, data, tests)}
    print("test (chosen config):", round(res["test"]["mean_HTER"], 2), round(res["test"]["mean_AUC"], 2),
          {t: round(r["HTER"], 2) for t, r in res["test"]["per_target"].items()}, flush=True)
    with open(os.path.join(OUT, f"tpe_seed{a.seed}.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
