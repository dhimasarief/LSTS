"""Strict per-target protocols 1, 2 and 2+ for the readouts in the paper.

Each held-out target t gets its own selection, made only from the LOSO folds whose validation set is one of the
other three datasets (the three folds of target t in results/block_exhaustive/loso_all.jsonl). The training
split of t is never used for the selection of t. Readouts:
  search   : one head, the block of each modality chosen per target from all 1,728 configurations
  uniform  : one head, one block shared by all modalities, chosen per target from the 12 uniform configurations
  fixed12  : one head, all modalities at block 12 (no selection)
  fixed4   : four heads at blocks 3, 6, 9, 12 (all modalities at each block), logits averaged (no selection)
Conditions: P1 complete test; P2 depth, IR or both missing at test (zero after standardisation);
P2+ depth and IR missing in training with p = 0.7 per image (same fixed draw as tools/block_protocols.py).

Writes results/block_strict/strict_protocols.json (selections, metrics) and logits.npz (test logits, for bootstrap).

Usage (from the LSTS folder):  python tools/strict_protocols.py
"""
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import block_search_permod as B  # noqa: E402
import block_protocols as P  # noqa: E402
from lsts.metrics import evaluate  # noqa: E402

OUT = os.path.join(os.path.dirname(ROOT), "results", "block_strict")
DS = B.DS
CONDS = {"P1": (), "P2_D": ("depth",), "P2_I": ("ir",), "P2_DI": ("depth", "ir"), "P2plus": None}


def selections():
    rows = [json.loads(l) for l in open(os.path.join(os.path.dirname(ROOT), "results", "block_exhaustive",
                                                    "loso_all.jsonl"), encoding="utf-8")]
    uni = [r for r in rows if r["cfg"][0] == r["cfg"][1] == r["cfg"][2]]
    assert len(rows) == 1728 and len(uni) == 12
    sel = {}
    for i, t in enumerate(DS):
        sl = slice(3 * i, 3 * i + 3)  # folds of target t: validation on each of the other three datasets
        best = min(rows, key=lambda r: np.mean(r["folds"][sl]))
        best_u = min(uni, key=lambda r: np.mean(r["folds"][sl]))
        sel[t] = {"search": tuple(best["cfg"]), "search_src_HTER": float(np.mean(best["folds"][sl])),
                  "uniform": best_u["cfg"][0], "uniform_src_HTER": float(np.mean(best_u["folds"][sl]))}
    return sel


def readout(name, t, sel):
    if name == "search":
        return [sel[t]["search"]]
    if name == "uniform":
        b = sel[t]["uniform"]
        return [(b, b, b)]
    if name == "fixed12":
        return [(12, 12, 12)]
    if name == "fixed4":
        return [(3, 3, 3), (6, 6, 6), (9, 9, 9), (12, 12, 12)]
    raise ValueError(name)


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    sel = selections()
    for t in DS:
        print(t, "search", sel[t]["search"], "uniform", sel[t]["uniform"], flush=True)
    train = {d: B.load_split(d, "train") for d in DS}
    tests = {d: B.load_split(d, "test") for d in DS}
    # same fixed missing-in-training draw as tools/block_protocols.py (generator seed 0, DS order)
    g = torch.Generator().manual_seed(0)
    MS = {d: torch.cat([torch.zeros(len(train[d][1]), 1, dtype=torch.bool),
                        torch.rand(len(train[d][1]), 2, generator=g) < 0.7], 1).to(B.dev) for d in DS}

    res = {"selection": {t: sel[t] for t in DS}, "results": {}}
    logits = {}
    for rname in ["search", "uniform", "fixed12", "fixed4"]:
        res["results"][rname] = {}
        for cname, drop in CONDS.items():
            per = {}
            for t in DS:
                srcs = [s for s in DS if s != t]
                ytr = torch.from_numpy(np.concatenate([train[s][1] for s in srcs])).to(B.dev)
                Xtr = torch.cat([train[s][0] for s in srcs])
                if drop is None:
                    ms = torch.cat([MS[s] for s in srcs])
                    L = P.readout_logits(readout(rname, t, sel), Xtr, ytr, tests[t][0], (), ms)
                else:
                    L = P.readout_logits(readout(rname, t, sel), Xtr, ytr, tests[t][0], drop, None)
                r = evaluate(L, tests[t][1])
                per[t] = (float(r["HTER"]), float(r["AUC"]))
                logits[f"{rname}__{cname}__{t}"] = np.asarray(L)
            res["results"][rname][cname] = P.summarise(per)
            print(f"{rname:8s} {cname:7s} " + "  ".join(f"{t}:{h:6.2f}" for t, (h, _) in per.items())
                  + f"  mean {res['results'][rname][cname]['mean_HTER']:6.2f}  ({time.time() - t0:.0f}s)", flush=True)
    json.dump(res, open(os.path.join(OUT, "strict_protocols.json"), "w"), indent=1, default=float)
    np.savez_compressed(os.path.join(OUT, "logits.npz"), **logits)
    print("saved", flush=True)


if __name__ == "__main__":
    main()
