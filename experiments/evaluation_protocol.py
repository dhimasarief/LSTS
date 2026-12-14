"""Source-only threshold calibration, ROC operating metrics, and Protocol 2+ mask sensitivity."""
import argparse
import itertools
from pathlib import Path

import numpy as np
import torch

from decompose import DEPTHS, DOMAINS, HERE, ROOT, evaluate, fit, table, write_csv

CACHE = ROOT / "outputs/feat_mean.pt"
MODS = ("rgb", "depth", "ir")
CONDITIONS = {"complete": (0, 1, 2), "D missing": (0, 2), "IR missing": (0, 1), "RGB only": (0,)}
SEEDS = range(5)
METRICS = ("target_eer_hter_pct", "source_hter_pct", "complete_threshold_hter_pct", "auc_pct", "tpr_at_1pct_fpr_pct")


def masks(labels, seed):
    rng = torch.Generator().manual_seed(seed)
    return {d: torch.cat((torch.zeros(len(labels[d, "train"]), 1, dtype=torch.bool),
                          torch.rand(len(labels[d, "train"]), 2, generator=rng) < 0.7), dim=1)
            for d in DOMAINS}


def fit_predict(labels, text, sources, requests, missing):
    train_keys = [(d, "train") for d in sources]
    y = torch.cat([labels[k] for k in train_keys]).float()
    weight = torch.where(y == 1, .5 / (y == 1).float().mean(), .5 / (y == 0).float().mean())
    present = torch.cat([~missing[d] for d in sources]) if missing is not None else None
    outputs = {k: np.zeros((len(labels[k]), 3), dtype=np.float64) for k in requests}
    biases = []

    for depth in DEPTHS:
        # Release the mapped patch features after each depth to limit memory use.
        cache, _ = torch.load(CACHE, map_location="cpu", weights_only=True, mmap=True)
        x = torch.empty((len(y), 3, 769))
        offset = 0
        for key in train_keys:
            end = offset + len(labels[key])
            x[offset:end, :, :768].copy_(cache[key][depth].reshape(-1, 3, 768))
            x[offset:end, :, 768].copy_(text[key])
            offset = end
        mu, sd = x.mean(0), x.std(0) + 1e-6
        if present is not None:
            # RGB is always present. Compute each optional modality's statistics from observed rows.
            for m in (1, 2):
                observed = x[present[:, m], m]
                mu[m], sd[m] = observed.mean(0), observed.std(0) + 1e-6
        x.sub_(mu).div_(sd)
        if present is not None:
            x.mul_(present[:, :, None])
        w = fit(x.flatten(1), y, weight)
        del x
        biases.append(w[0].item())
        coeff = w[1:].reshape(3, 769).double()
        for key in requests:
            for start in range(0, len(labels[key]), 256):
                stop = start + 256
                image = cache[key][depth][start:stop].reshape(-1, 3, 768).float()
                x = torch.cat((image, text[key][start:stop, :, None]), dim=2)
                x.sub_(mu).div_(sd)
                outputs[key][start:stop] += (x.double() * coeff).sum(dim=2).numpy() / len(DEPTHS)
        del cache
    return outputs, float(np.mean(biases))


def scores(predictions, keys, condition):
    parts, bias = predictions
    return np.concatenate([parts[k][:, CONDITIONS[condition]].sum(axis=1) + bias for k in keys])


def metric_row(protocol, sources, targets, condition, seed, final, folds, labels):
    target_keys = [(d, "test") for d in targets]
    y_target = np.concatenate([labels[k].numpy() for k in target_keys])
    y_val = np.concatenate([labels[d, "train"].numpy() for d in sources])
    thresholds = {}
    for mode in {condition, "complete"}:
        out_of_fold = np.concatenate([scores(folds[d], [(d, "train")], mode) for d in sources])
        thresholds[mode] = evaluate(out_of_fold, y_val)["thr"]
    target = scores(final, target_keys, condition)
    metric = evaluate(target, y_target)
    fixed = {mode: evaluate(target, y_target, threshold=t)["HTER"]
             for mode, t in thresholds.items()}
    return {
        "protocol": protocol, "sources": sources, "target": targets, "condition": condition, "seed": seed,
        "target_eer_threshold": metric["thr"], "source_threshold": thresholds[condition],
        "complete_source_threshold": thresholds["complete"],
        "target_eer_hter_pct": metric["HTER"], "source_hter_pct": fixed[condition],
        "complete_threshold_hter_pct": fixed["complete"], "auc_pct": metric["AUC"],
        "tpr_at_1pct_fpr_pct": metric["TPR@FPR=1%"],
    }


def run(labels, text, seed=None, only_target=None):
    missing = masks(labels, seed) if seed is not None else None
    test = [(d, "test") for d in DOMAINS]
    train = [(d, "train") for d in DOMAINS]
    fold_domains = DOMAINS.replace(only_target, "") if only_target else DOMAINS
    pairs = ["".join(group) for group in itertools.combinations(fold_domains, 2)]
    if seed is None:
        singles = {d: fit_predict(labels, text, d, [k for k in train if k[0] != d], None)
                   for d in DOMAINS}
    fold_keys = train + test if seed is None else train
    fits = {pair: fit_predict(labels, text, pair, [k for k in fold_keys if k[0] not in pair], missing)
            for pair in pairs}
    rows = []
    for target in ((only_target,) if only_target else reversed(DOMAINS)):
        sources = "".join(d for d in DOMAINS if d != target)
        final = fit_predict(labels, text, sources, [(target, "test")], missing)
        folds = {d: fits[sources.replace(d, "")] for d in sources}
        conditions = CONDITIONS if seed is None else ("complete",)
        for condition in conditions:
            protocol = "2+" if seed is not None else ("1" if condition == "complete" else "2")
            rows.append(metric_row(protocol, sources, target, condition, seed, final, folds, labels))
        print(f"Verified scores for target {target}, mask seed {seed}", flush=True)
    if seed is None:
        for sources, targets in (("CW", "PS"), ("PS", "CW")):
            folds = {d: singles[sources.replace(d, "")] for d in sources}
            rows.append(metric_row("3", sources, targets, "complete", None, fits[sources], folds, labels))
    return rows


def load():
    _, labels = torch.load(CACHE, map_location="cpu", weights_only=True, mmap=True)
    text = {}
    with np.load(ROOT / "outputs/figdata/zeroshot_scores.npz") as archive:
        for key, y in labels.items():
            domain, split = key
            stem = domain + ("t" if split == "test" else "")
            np.testing.assert_array_equal(archive[f"{stem}_y"], y)
            text[key] = torch.from_numpy(np.stack([archive[f"{stem}_{m}"] for m in MODS], axis=1)).float()
    return labels, text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "evaluation_results")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--target", choices=DOMAINS, help="Run one target of a Protocol 2+ draw")
    args = parser.parse_args()
    if args.target and args.seed is None:
        parser.error("--target requires --seed")
    torch.set_num_threads(args.threads)
    args.out.mkdir(exist_ok=True)
    suffix = f"_{args.target}" if args.target else ""
    output = args.out / ("p1_p2_p3.csv" if args.seed is None else f"p2plus_seed_{args.seed}{suffix}.csv")
    if output.exists():
        raise FileExistsError(output)
    write_csv(output, run(*load(), seed=args.seed, only_target=args.target))


if __name__ == "__main__":
    main()
