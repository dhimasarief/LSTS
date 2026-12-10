"""Paired bootstrap for the strict per-target results (Protocols 1, 2, 2+ and 3).

Contrasts (HTER(a) - HTER(b), negative = a better):
  search - uniform   (per-modality block vs one block shared by all modalities, both one head, both per target)
  search - fixed12   (per-target search vs fixed block 12, one head)
  search - fixed4    (per-target search, one head, vs fixed four-block readout with four heads)

Two intervals for each contrast, both with B = 1000 resamples and a fixed seed:
  subject : for each target, resample test subjects with replacement; the statistic is the mean over the four
            targets of the per-target HTER difference.
  two-level: resample the four targets with replacement, then resample subjects inside each drawn target;
            the statistic is the mean over the four drawn targets. This also carries target-level variation.
p-values are two-sided: 2 * min(P(d <= 0), P(d >= 0)). Holm correction over the three contrasts of each protocol.
Protocol 3 has two targets per direction, so only the subject-level bootstrap is run there (pooled test set,
subjects keyed by dataset and subject ID).

Reads results/block_strict/logits.npz, strict_protocols.json, and p3_strict logits (if present).
Writes results/block_strict/bootstrap.json.

Usage (from the LSTS folder):  python tools/strict_bootstrap.py
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import block_baseline as BB  # noqa: E402  (subject_ids, rows_of)
import block_search_permod as B  # noqa: E402
from lsts.metrics import evaluate  # noqa: E402

RES = os.path.join(os.path.dirname(ROOT), "results", "block_strict")
NB = 1000
DS = B.DS
CONTRASTS = [("search", "uniform"), ("search", "fixed12"), ("search", "fixed4")]
CONDS = ["P1", "P2_D", "P2_I", "P2_DI", "P2plus"]


def hter(L, y):
    return float(evaluate(L, y)["HTER"])


def groups_of(t, subj):
    g = defaultdict(list)
    for i, s in enumerate(subj):
        g[s].append(i)
    return {k: np.array(v) for k, v in g.items()}


def pval(d):
    return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))


def run(A, Bm, labels, groups, two_level, rng):
    """A, Bm: dict target -> logits; labels: dict target -> y; groups: dict target -> {subject: idx}"""
    keys = list(A.keys())
    diffs = np.empty(NB)
    for r in range(NB):
        if two_level:
            picks = rng.choice(len(keys), size=len(keys), replace=True)
            vals = []
            for k in picks:
                t = keys[k]
                vals.append(sub_diff(t, A, Bm, labels, groups, rng))
            diffs[r] = np.mean(vals)
        else:
            diffs[r] = np.mean([sub_diff(t, A, Bm, labels, groups, rng) for t in keys])
    point = np.mean([hter(A[t], labels[t]) - hter(Bm[t], labels[t]) for t in keys])
    return point, diffs


def sub_diff(t, A, Bm, labels, groups, rng):
    g = groups[t]
    names = list(g.keys())
    pick = rng.choice(len(names), size=len(names), replace=True)
    idx = np.concatenate([g[names[k]] for k in pick])
    return hter(A[t][idx], labels[t][idx]) - hter(Bm[t][idx], labels[t][idx])


def main():
    rng = np.random.default_rng(0)
    Z = np.load(os.path.join(RES, "logits.npz"))
    labels, groups = {}, {}
    for t in DS:
        labels[t] = B.load_split(t, "test")[1]
        groups[t] = groups_of(t, BB.subject_ids(t, BB.rows_of(t, "test")))
    out = {"P1_P2_P2plus": {}, "P3": {}}
    for cond in CONDS:
        out["P1_P2_P2plus"][cond] = {}
        for a, b in CONTRASTS:
            A = {t: Z[f"{a}__{cond}__{t}"] for t in DS}
            Bm = {t: Z[f"{b}__{cond}__{t}"] for t in DS}
            sub_pt, sub_d = run(A, Bm, labels, groups, False, rng)
            two_pt, two_d = run(A, Bm, labels, groups, True, rng)
            out["P1_P2_P2plus"][cond][f"{a}-{b}"] = {
                "mean_diff": float(sub_pt),
                "subject_ci95": [float(np.percentile(sub_d, 2.5)), float(np.percentile(sub_d, 97.5))],
                "subject_p": pval(sub_d),
                "two_level_ci95": [float(np.percentile(two_d, 2.5)), float(np.percentile(two_d, 97.5))],
                "two_level_p": pval(two_d),
                "two_level_point": float(two_pt),
            }
        # Holm over the three contrasts of this condition (two-level p)
        items = sorted(out["P1_P2_P2plus"][cond].items(), key=lambda kv: kv[1]["two_level_p"])
        m = len(items)
        running = 0.0
        for i, (k, v) in enumerate(items):
            running = max(running, min(1.0, (m - i) * v["two_level_p"]))
            out["P1_P2_P2plus"][cond][k]["two_level_holm_p"] = running
        print(cond, {k: (round(v["mean_diff"], 2), round(v["two_level_p"], 3), round(v["two_level_holm_p"], 3))
                     for k, v in out["P1_P2_P2plus"][cond].items()}, flush=True)

    # Protocol 3: pooled test sets, subject-level bootstrap only
    P3RES = os.path.join(os.path.dirname(ROOT), "results", "block_p3_strict")
    p3 = os.path.join(P3RES, "p3_strict.json")
    if os.path.exists(p3):
        for name in ["CW_to_PS", "PS_to_CW"]:
            Z3 = np.load(os.path.join(P3RES, f"logits_{name}.npz"))
            y = Z3["y"]
            tgt = ["P", "S"] if name == "CW_to_PS" else ["C", "W"]
            subj = []
            for t in tgt:
                subj += [f"{t}/{s}" for s in BB.subject_ids(t, BB.rows_of(t, "test"))]
            g = groups_of(name, subj)
            out["P3"][name] = {}
            for a, b in CONTRASTS:
                A = {name: Z3[a]}
                Bm = {name: Z3[b]}
                labs = {name: y}
                gg = {name: g}
                pt, d = run(A, Bm, labs, gg, False, rng)
                out["P3"][name][f"{a}-{b}"] = {
                    "diff": float(pt),
                    "subject_ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                    "subject_p": pval(d),
                }
                print("P3", name, a, b, round(pt, 2), round(out["P3"][name][f"{a}-{b}"]["subject_p"], 3), flush=True)
    json.dump(out, open(os.path.join(RES, "bootstrap.json"), "w"), indent=1)
    print("saved", flush=True)


if __name__ == "__main__":
    main()
