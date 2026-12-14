"""Fit the regularization-matched concatenated readout and compare all three models."""
import argparse
import csv

import numpy as np
import torch

from decompose import DEPTHS, DOMAINS, HERE, LAM, ROOT, TOL, decompose, fit, table, write_csv


def matched_rows(features, labels, archived, device):
    rows, coefficients = [], {}
    depth_count = len(DEPTHS)
    for target in reversed(DOMAINS):
        sources = "".join(d for d in DOMAINS if d != target)
        source = [(d, "train") for d in sources]
        test = (target, "test")
        mu = torch.from_numpy(archived[f"{target}_mu"]).to(device)
        sd = torch.from_numpy(archived[f"{target}_sd"]).to(device)
        width = features[test][DEPTHS[0]].shape[1]

        def standardized(keys):
            x = torch.empty((sum(len(labels[k]) for k in keys), len(mu)), device=device)
            offset = 0
            for key in keys:
                end = offset + len(labels[key])
                for i, depth in enumerate(DEPTHS):
                    x[offset:end, i * width:(i + 1) * width].copy_(features[key][depth])
                offset = end
            return x.sub_(mu).div_(sd)

        train = standardized(source)
        y = torch.cat([labels[key] for key in source]).to(device).float()
        w1 = 0.5 / (y == 1).float().mean()
        w0 = 0.5 / (y == 0).float().mean()
        w = fit(train, y, torch.where(y == 1, w1, w0), lam=depth_count * LAM)
        coefficients[f"{target}_concat"] = w.cpu().numpy()
        effective = w[1:].double()
        bias = w[0].double()
        reconstructed = depth_count * effective.reshape(depth_count, width)
        effective_penalty = (depth_count * LAM * effective.square().sum()).item()
        reconstructed_penalty = (LAM * reconstructed.square().sum(dim=1).mean()).item()
        penalty_residual = abs(effective_penalty - reconstructed_penalty)
        assert penalty_residual <= TOL

        ind = torch.stack([
            torch.from_numpy(archived[f"{target}_depth_{depth}"]).to(device, torch.float64)
            for depth in DEPTHS
        ])
        independent_penalty = (LAM * ind[:, 1:].square().sum(dim=1).mean()).item()
        ind_effective_penalty = (depth_count * LAM * (ind[:, 1:] / depth_count).square().sum()).item()
        assert abs(independent_penalty - ind_effective_penalty) <= TOL

        for split, labels_eval in (("source_train", y.cpu().numpy()), ("target_test", labels[test].numpy())):
            if split == "target_test":
                del train
                train = standardized([test])
            logits = np.empty((len(train), depth_count))
            scores = np.empty(len(train))
            for start in range(0, len(train), 256):
                stop = min(start + 256, len(train))
                x = train[start:stop].double()
                scores[start:stop] = (x @ effective + bias).cpu().numpy()
                logits[start:stop] = ((x.reshape(-1, depth_count, width) * reconstructed).sum(dim=2) + bias).cpu().numpy()
            metrics = decompose(logits, labels_eval, np.where(labels_eval == 1, w1.item(), w0.item()), scores)
            rows.append({
                "sources": sources, "target": target, "split": split, "model": "concatenated_matched",
                "n": len(labels_eval), "n_live": int(labels_eval.sum()), "weight_spoof": w0.item(),
                "weight_live": w1.item(), "lambda": depth_count * LAM, **metrics,
                "matched_l2_penalty": effective_penalty,
                "independent_l2_penalty": independent_penalty,
                "max_l2_mapping_error": max(penalty_residual, abs(independent_penalty - ind_effective_penalty)),
            })
        print(f"Verified matched readout for target {target}", flush=True)
    return rows, coefficients


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    original = HERE / "results"
    output = HERE / "matched_results"
    if output.exists():
        raise FileExistsError(output)
    features, labels = torch.load(ROOT / "outputs/feat_mean.pt", map_location="cpu", weights_only=True, mmap=True)
    with np.load(original / "readouts.npz") as archived:
        matched, coefficients = matched_rows(features, labels, archived, args.device)
    with (original / "decomposition.csv").open() as stream:
        baseline = {(r["target"], r["split"], r["model"]): r for r in csv.DictReader(stream)}

    comparison = []
    models = {"independent": "Independent", "concatenated": "Concatenated",
              "concatenated_matched": "Concatenated (matched)"}
    columns = ("mean_individual_bce", "ensemble_bce", "delta", "upper_bound", "second_order",
               "mean_depth_variance", "hter_pct", "auc_pct")
    for row in matched:
        for model in models:
            key = (row["target"], row["split"], model)
            reference = row if model == "concatenated_matched" else baseline[key]
            for field in ("n", "n_live", "weight_spoof", "weight_live"):
                assert float(reference[field]) == row[field], (key, field)
            penalty = {"independent": row["independent_l2_penalty"],
                       "concatenated_matched": row["matched_l2_penalty"]}.get(model)
            comparison.append({
                **{field: reference[field] for field in ("sources", "target", "split", "model")},
                "lambda": float(reference["lambda"]),
                **{field: float(reference[field]) for field in columns},
                "source_joint_objective_matched_l2": (
                    float(reference["ensemble_bce"]) + penalty
                    if row["split"] == "source_train" and penalty is not None else ""
                ),
            })

    objective = {(r["target"], r["model"]): r["source_joint_objective_matched_l2"]
                 for r in comparison if r["split"] == "source_train"}
    for target in DOMAINS:
        assert objective[target, "concatenated_matched"] < objective[target, "independent"]
    output.mkdir()
    write_csv(output / "matched_decomposition.csv", matched)
    write_csv(output / "comparison.csv", comparison)
    np.savez(output / "matched_readouts.npz", **coefficients)
    for split, split_name in (("source_train", "source training"), ("target_test", "target test")):
        table(output / f"{split}.tex",
              rf"Protocol 1 on {split_name} data, without text scores. HTER and AUC are percentages. The L2 column gives the per-head coefficient for independent training and the single-head coefficient for concatenation.",
              "llrrrrrrrrr",
              [(rf"${r['sources']}\to {r['target']}$", models[r["model"]], r["lambda"],
                *(r[field] for field in columns)) for r in comparison if r["split"] == split],
              ["Protocol", "Readout", "L2", "Mean depth BCE", "Ensemble BCE", r"$\Delta$",
               "Upper bound", "Second order", "Mean variance", "HTER", "AUC"],
              ["{}"] * 2 + ["{:.6g}"] * 7 + ["{:.2f}"] * 2)


if __name__ == "__main__":
    main()
