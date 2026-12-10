"""Baselines for the per-modality depth search, and paired subject-level bootstrap (Protocol 1, C P S W).

Models compared on the four target test splits (heads trained on the three sources of each target):
  - uniform(d):  one head on [z_rgb(d); z_depth(d); z_ir(d)] for every d in 1..12 (same head form as the search)
  - lsts:        four heads at blocks 3, 6, 9, 12, one per block (all modalities), logits averaged (LSTS design)
  - chosen:      the per-modality configuration found by TPE, rgb 9, depth 1, ir 1 (one head)
The best uniform depth is chosen on LOSO (source only), never on test.
Paired bootstrap: resample test SUBJECTS with replacement within each target (B = 1000), compute HTER of two models on
the same resample, report the mean over the four targets and its 95% interval.

Usage (from the LSTS folder):  python tools/block_baseline.py
"""
import json
import os
import re
import sys
import time
from collections import defaultdict

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from lsts.metrics import evaluate  # noqa: E402
from lsts.data import read_list  # noqa: E402
from block_search_permod import DS, load_split, feat, probe, loso_score  # noqa: E402

OUT = os.path.join(os.path.dirname(ROOT), "results", "block_baseline")
BENCH = os.path.join(ROOT, "MMDG-Benchmark")
CACHE_P_IDS = None
B = 1000
rng = np.random.default_rng(0)


def subject_ids(d, rows):
    """subject id of every test row (list order = cache order)"""
    if d == "C":
        return [r[0].split("/")[2] + "/" + r[0].split("/")[3] for r, _ in rows]  # e.g. AF/AF-000, 3D-Mask/001
    if d == "S":
        out = []
        for r, _ in rows:
            m = [p for p in r[0].split("/") if re.fullmatch(r"[A-Z]{4}_[A-Z]{2}\d{4}", p)]
            out.append(m[0])
        return out
    if d == "W":
        return [r[0].split("/")[2].split("_")[0] for r, _ in rows]
    if d == "P":
        code2subj = {}
        root = r"F:\Dataset_Fas\DATASET CPSW\PADISI_USC\padisi_USC_FACE_MULTI_SPECTRAL_preprocessed"
        for f in os.listdir(root):
            m = re.match(r"ID_([0-9a-f]+)_([0-9a-z]{8})_", f)
            if m:
                code2subj[m.group(2) + ".npz"] = m.group(1)
        return [code2subj[r[0]] for r, _ in rows]
    raise ValueError(d)


def rows_of(d, split):
    return read_list(os.path.join(BENCH, f"{d}-{split}.txt"))


def uniform_logits(data, tests, d):
    """for each target: logits on its test split from the single head at uniform depth d"""
    out = {}
    for t in DS:
        s = [x for x in DS if x != t]
        Xtr = torch.cat([feat(data[x][0], (d, d, d)) for x in s])
        ytr = torch.from_numpy(np.concatenate([data[x][1] for x in s])).cuda()
        out[t] = probe(Xtr, ytr, feat(tests[t][0], (d, d, d)))
    return out


def lsts_logits(data, tests):
    """LSTS: heads at blocks 3, 6, 9, 12 (uniform in modality), logits averaged"""
    out = {}
    for t in DS:
        s = [x for x in DS if x != t]
        per = []
        for b in (3, 6, 9, 12):
            Xtr = torch.cat([feat(data[x][0], (b, b, b)) for x in s])
            ytr = torch.from_numpy(np.concatenate([data[x][1] for x in s])).cuda()
            per.append(probe(Xtr, ytr, feat(tests[t][0], (b, b, b))))
        out[t] = np.mean(per, 0)
    return out


def chosen_logits(data, tests, cfg):
    out = {}
    for t in DS:
        s = [x for x in DS if x != t]
        Xtr = torch.cat([feat(data[x][0], cfg) for x in s])
        ytr = torch.from_numpy(np.concatenate([data[x][1] for x in s])).cuda()
        out[t] = probe(Xtr, ytr, feat(tests[t][0], cfg))
    return out


def hter(scores, y):
    return evaluate(scores, y)["HTER"]


def bootstrap(a, b, groups, y, sc_a, sc_b):
    """paired subject bootstrap for one target; returns array of HTER(a)-HTER(b) per resample"""
    subj = list(groups.keys())
    diffs = np.empty(B)
    for i in range(B):
        pick = rng.choice(len(subj), size=len(subj), replace=True)
        idx = np.concatenate([groups[subj[k]] for k in pick])
        diffs[i] = hter(sc_a[idx], y[idx]) - hter(sc_b[idx], y[idx])
    return diffs


def main():
    os.makedirs(OUT, exist_ok=True)
    data = {d: load_split(d, "train") for d in DS}
    tests = {d: load_split(d, "test") for d in DS}
    y_test = {d: tests[d][1] for d in DS}
    t0 = time.time()

    # LOSO and test for each uniform depth
    uni_loso, uni_test = {}, {}
    for d in range(1, 13):
        uni_loso[d] = loso_score((d, d, d), data)[0]
        L = uniform_logits(data, tests, d)
        uni_test[d] = {t: L[t] for t in DS}
        print(f"uniform {d}: LOSO {uni_loso[d]:.2f}  ({time.time() - t0:.0f}s)", flush=True)
    best_uni = min(uni_loso, key=uni_loso.get)
    print("best uniform depth on LOSO:", best_uni, flush=True)

    lsts = lsts_logits(data, tests)
    chosen = chosen_logits(data, tests, (9, 1, 1))
    models = {"lsts_3_6_9_12": lsts, "chosen_rgb9_d1_ir1": chosen, f"uniform_{best_uni}": uni_test[best_uni],
              "uniform_12": uni_test[12]}

    summary = {}
    for name, sc in models.items():
        per = {t: hter(sc[t], y_test[t]) for t in DS}
        summary[name] = {"per_target_HTER": per, "mean_HTER": float(np.mean(list(per.values())))}
        print(name, {k: round(v, 2) for k, v in per.items()}, "mean", round(summary[name]["mean_HTER"], 2), flush=True)

    # paired subject bootstrap: chosen vs lsts, chosen vs best uniform, lsts vs uniform 12
    groups = {}
    for t in DS:
        g = defaultdict(list)
        for i, s in enumerate(subject_ids(t, rows_of(t, "test"))):
            g[s].append(i)
        groups[t] = {k: np.array(v) for k, v in g.items()}
        print(t, "test subjects:", len(g), flush=True)
    pairs = [("chosen_rgb9_d1_ir1", "lsts_3_6_9_12"), ("chosen_rgb9_d1_ir1", f"uniform_{best_uni}"),
             ("lsts_3_6_9_12", "uniform_12")]
    boot = {}
    for a_name, b_name in pairs:
        per_t = {}
        for t in DS:
            per_t[t] = bootstrap(a_name, b_name, groups[t], y_test[t], models[a_name][t], models[b_name][t])
        mean_diff = np.mean([per_t[t] for t in DS], axis=0)   # mean over the four targets per resample
        point = np.mean([hter(models[a_name][t], y_test[t]) - hter(models[b_name][t], y_test[t]) for t in DS])
        lo, hi = np.percentile(mean_diff, [2.5, 97.5])
        boot[f"{a_name} - {b_name}"] = {"point": float(point), "ci95": [float(lo), float(hi)],
                                        "p_two_sided": float(2 * min((mean_diff <= 0).mean(), (mean_diff >= 0).mean()))}
        print(f"{a_name} - {b_name}: {point:+.2f} [{lo:+.2f}, {hi:+.2f}]", flush=True)

    out = {"loso_uniform": uni_loso, "best_uniform_by_loso": best_uni, "test": summary, "bootstrap": boot, "B": B}
    with open(os.path.join(OUT, "baseline_bootstrap.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, default=float)
    print("saved", os.path.join(OUT, "baseline_bootstrap.json"), f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
