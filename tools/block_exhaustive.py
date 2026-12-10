"""Exhaustive source-only LOSO search over all 12^3 = 1728 per-modality configurations.

Same objective as block_search_permod.py (mean LOSO HTER over the 12 folds on C, P, S, W sources, lambda 1e-3).
No test split is read.  Results are appended per configuration to
  results/block_exhaustive/loso_all.jsonl   (resumable: configurations already present are skipped)
and the ranking is written to
  results/block_exhaustive/summary.json

Usage (from the LSTS folder):
  python tools/block_exhaustive.py
"""
import itertools
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import block_search_permod as bs  # noqa: E402

OUT = os.path.join(os.path.dirname(bs.ROOT), "results", "block_exhaustive")


def main():
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "loso_all.jsonl")
    done = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                done.add(tuple(json.loads(line)["cfg"]))
    data = {d: bs.load_split(d, "train") for d in bs.DS}
    cfgs = list(itertools.product(range(1, bs.NB + 1), repeat=3))
    t0 = time.time()
    with open(path, "a", encoding="utf-8") as f:
        for k, cfg in enumerate(cfgs):
            if cfg in done:
                continue
            m, folds = bs.loso_score(cfg, data)
            f.write(json.dumps({"cfg": list(cfg), "loso": m, "folds": folds}) + "\n")
            f.flush()
            if k % 25 == 0:
                print(f"{k}/{len(cfgs)} {cfg} LOSO {m:.2f} ({time.time() - t0:.0f}s)", flush=True)

    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    rows.sort(key=lambda r: r["loso"])
    rank = {tuple(r["cfg"]): i + 1 for i, r in enumerate(rows)}
    summary = {
        "n_configs": len(rows),
        "top10": [{"cfg": r["cfg"], "loso": r["loso"]} for r in rows[:10]],
        "best": rows[0]["cfg"],
        "best_loso": rows[0]["loso"],
        "chosen_9_1_1": {"loso": next(r["loso"] for r in rows if r["cfg"] == [9, 1, 1]),
                         "rank": rank[(9, 1, 1)]},
        "uniform": {str(d): {"loso": next(r["loso"] for r in rows if r["cfg"] == [d, d, d]),
                             "rank": rank[(d, d, d)]} for d in range(1, bs.NB + 1)},
    }
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("done", json.dumps(summary["top10"][:3]), "chosen", summary["chosen_9_1_1"], flush=True)


if __name__ == "__main__":
    main()
