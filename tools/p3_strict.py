"""Strict Protocol 3: block search for each limited-source direction, using only that direction's two training sources.

Direction CW->PS: sources C and W. Validation folds: train on W, validate on C; train on C, validate on W.
Direction PS->CW: sources P and S. Validation folds: train on S, validate on P; train on P, validate on S.
The objective of a configuration is the mean of its two validation HTERs. All 1,728 configurations are scored,
so the uniform choice is the best of the 12 uniform configurations under the same objective.
The test splits are not used for any choice. After selection, each readout is trained on both sources of the
direction and evaluated once on the pooled test splits of the other two datasets.

Writes:
  results/block_p3_strict/search.jsonl          one line per (direction, configuration), resumable
  results/block_p3_strict/p3_strict.json        selections and test metrics (set by --finish)
  results/block_p3_strict/logits_<dir>.npz      test logits for bootstrap (set by --finish)

Usage (from the LSTS folder):  python tools/p3_strict.py          (search, resumable)
                               python tools/p3_strict.py --finish (select and test)
"""
import itertools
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
from lsts.metrics import evaluate  # noqa: E402

OUT = os.path.join(os.path.dirname(ROOT), "results", "block_p3_strict")
DIRS = {"CW_to_PS": (("C", "W"), ("P", "S")), "PS_to_CW": (("P", "S"), ("C", "W"))}
CONFIGS = list(itertools.product(range(1, 13), repeat=3))


def search(train, only):
    """one process per direction (only = 'CW_to_PS' or 'PS_to_CW'); each writes search_<dir>.jsonl"""
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"search_{only}.jsonl")
    done = set()
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            done.add((r["dir"], tuple(r["cfg"])))
    t0 = time.time()
    n = 0
    with open(path, "a", encoding="utf-8") as f:
        for name, (src, _) in [(only, DIRS[only])]:
            for cfg in CONFIGS:
                if (name, cfg) in done:
                    continue
                folds = []
                for v in src:
                    tr = [s for s in src if s != v]
                    Xtr = torch.cat([B.feat(train[s][0], cfg) for s in tr])
                    ytr = torch.from_numpy(np.concatenate([train[s][1] for s in tr])).to(B.dev)
                    logits = B.probe(Xtr, ytr, B.feat(train[v][0], cfg))
                    folds.append(float(evaluate(logits, train[v][1])["HTER"]))
                f.write(json.dumps({"dir": name, "cfg": list(cfg), "folds": folds, "obj": float(np.mean(folds))}) + "\n")
                f.flush()
                n += 1
                if n % 100 == 0:
                    print(f"{n} new configs, {time.time() - t0:.0f}s", flush=True)
    print("search complete", flush=True)


def finish():
    train = {d: B.load_split(d, "train") for d in ["C", "P", "S", "W"]}
    tests = {d: B.load_split(d, "test") for d in ["C", "P", "S", "W"]}
    rows = []
    for name in DIRS:
        rows += [json.loads(l) for l in open(os.path.join(OUT, f"search_{name}.jsonl"), encoding="utf-8")]
    res = {}
    for name, (src, tgt) in DIRS.items():
        rr = [r for r in rows if r["dir"] == name]
        assert len(rr) == 1728, (name, len(rr))
        best = min(rr, key=lambda r: r["obj"])
        uni = [r for r in rr if r["cfg"][0] == r["cfg"][1] == r["cfg"][2]]
        best_uni = min(uni, key=lambda r: r["obj"])
        readouts = {
            "search": [tuple(best["cfg"])],
            "uniform": [tuple(best_uni["cfg"])],
            "fixed12": [(12, 12, 12)],
            "fixed4": [(3, 3, 3), (6, 6, 6), (9, 9, 9), (12, 12, 12)],
        }
        ytr = torch.from_numpy(np.concatenate([train[s][1] for s in src])).to(B.dev)
        Xte_all = torch.cat([tests[t][0] for t in tgt])
        yte = np.concatenate([tests[t][1] for t in tgt])
        logits_out = {}
        res[name] = {"sources": list(src), "targets": list(tgt), "search_obj": best["obj"],
                     "selected": {"search": best["cfg"], "uniform": best_uni["cfg"]}, "readouts": {}}
        for rname, readout in readouts.items():
            per = []
            for c in readout:
                Xtr = torch.cat([B.feat(train[s][0], c) for s in src])
                per.append(B.probe(Xtr, ytr, B.feat(Xte_all, c)))
            logits = np.mean(per, 0)
            logits_out[rname] = logits
            r = evaluate(logits, yte)
            res[name]["readouts"][rname] = {"HTER": float(r["HTER"]), "AUC": float(r["AUC"]), "heads": len(readout)}
            print(name, rname, round(float(r["HTER"]), 2), round(float(r["AUC"]), 2), flush=True)
        np.savez(os.path.join(OUT, f"logits_{name}.npz"), **logits_out, y=yte)
    json.dump(res, open(os.path.join(OUT, "p3_strict.json"), "w"), indent=1, default=float)
    print("saved", flush=True)


if __name__ == "__main__":
    if "--finish" in sys.argv:
        finish()
    else:
        only = sys.argv[1]
        assert only in DIRS, only
        search({d: B.load_split(d, "train") for d in ["C", "P", "S", "W"]}, only)
