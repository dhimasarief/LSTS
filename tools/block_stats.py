"""Statistics for the Protocol 1 comparisons (C, P, S, W), reusing the models of block_baseline.py.

For each pair of readouts (a, b) it reports
  - the point difference of the mean HTER (a - b) over the four targets,
  - a per-target subject-level paired bootstrap CI (B resamples, as in block_baseline.py),
  - a two-level bootstrap CI: targets are resampled with replacement, and within each drawn target
    the test subjects are resampled (captures the between-target variance that the subject-only
    bootstrap ignores),
  - two-sided p-values from the two-level bootstrap, Holm-adjusted over the pairs.
Output: results/block_stats/stats.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import block_baseline as bb  # noqa: E402

OUT = os.path.join(os.path.dirname(bb.ROOT), "results", "block_stats")
DS = bb.DS
B = bb.B


def groups_for(t, tests):
    from collections import defaultdict
    g = defaultdict(list)
    for i, s in enumerate(bb.subject_ids(t, bb.rows_of(t, "test"))):
        g[s].append(i)
    return {k: np.array(v) for k, v in g.items()}


def two_level(a, b, groups, y, sc_a, sc_b, rng):
    """targets resampled with replacement, then subjects within each drawn target"""
    diffs = np.empty(B)
    for i in range(B):
        picks = rng.choice(len(DS), size=len(DS), replace=True)
        vals = []
        for k in picks:
            t = DS[k]
            subj = list(groups[t].keys())
            pick = rng.choice(len(subj), size=len(subj), replace=True)
            idx = np.concatenate([groups[t][subj[j]] for j in pick])
            vals.append(bb.hter(sc_a[t][idx], y[t][idx]) - bb.hter(sc_b[t][idx], y[t][idx]))
        diffs[i] = np.mean(vals)
    return diffs


def holm(pvals):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj = [0.0] * len(pvals)
    running = 0.0
    m = len(pvals)
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(0)
    data = {d: bb.load_split(d, "train") for d in DS}
    tests = {d: bb.load_split(d, "test") for d in DS}
    y = {d: tests[d][1] for d in DS}
    lsts = bb.lsts_logits(data, tests)
    chosen = bb.chosen_logits(data, tests, (9, 1, 1))
    uni9 = bb.uniform_logits(data, tests, 9)
    uni12 = bb.uniform_logits(data, tests, 12)
    models = {"chosen": chosen, "fixed": lsts, "uniform9": uni9, "uniform12": uni12}
    groups = {t: groups_for(t, tests) for t in DS}
    pairs = [("chosen", "fixed"), ("chosen", "uniform9"), ("fixed", "uniform12")]

    res = {"B": B, "pairs": {}}
    pvals = []
    for a, b in pairs:
        per_target = {}
        for t in DS:
            diffs = bb.bootstrap(a, b, groups[t], y[t], models[a][t], models[b][t])
            point = bb.hter(models[a][t], y[t]) - bb.hter(models[b][t], y[t])
            per_target[t] = {"point": float(point),
                             "ci95": [float(x) for x in np.percentile(diffs, [2.5, 97.5])]}
        point_mean = float(np.mean([per_target[t]["point"] for t in DS]))
        tl = two_level(a, b, groups, y, {t: models[a][t] for t in DS}, {t: models[b][t] for t in DS}, rng)
        lo, hi = np.percentile(tl, [2.5, 97.5])
        p = float(2 * min((tl <= 0).mean(), (tl >= 0).mean()))
        pvals.append(p)
        wins = int(sum(per_target[t]["point"] < 0 for t in DS))
        res["pairs"][f"{a} - {b}"] = {"mean_point": point_mean, "two_level_ci95": [float(lo), float(hi)],
                                      "p_two_sided": p, "per_target": per_target,
                                      "targets_where_a_lower_HTER": wins}
        print(f"{a} - {b}: {point_mean:+.2f} two-level CI [{lo:+.2f}, {hi:+.2f}] p={p:.3f}  "
              f"lower on {wins}/4 targets", flush=True)
    for (k, v), padj in zip(res["pairs"].items(), holm(pvals)):
        v["p_holm"] = padj
    with open(os.path.join(OUT, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, default=float)
    print("saved", os.path.join(OUT, "stats.json"), flush=True)


if __name__ == "__main__":
    main()
