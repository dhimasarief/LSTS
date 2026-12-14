"""Protocol 1 subject bootstrap and depth diagnostics from the archived no-text fits."""
import csv
import os


import numpy as np
import torch
from sklearn.metrics import roc_curve

from decompose import DEPTHS, DOMAINS, HERE, ROOT, evaluate, table, write_csv
from lsts.data import MultiModalFAS, load_paths_config

REPLICATES = 1000
SUBJECT_COUNTS = (499, 302, 600, 34)  # Original subject-bootstrap log, runs/tool-34351.out.


def subject_groups(domain, y, config):
    dataset = MultiModalFAS(domain, "test", config, ROOT / "MMDG-Benchmark")
    np.testing.assert_array_equal(y, [label for _, label in dataset.rows])
    groups = {}
    for i, (paths, _) in enumerate(dataset.rows):
        parts = paths[0].replace("\\", "/").split("/")
        # Match the subject convention in layer_hter.py::group_id.
        if domain in "CS":
            subject = parts[-4]
        elif domain == "W":
            subject = parts[-3].split("_")[0]
        else:
            subject = os.path.basename(dataset.npz_index[parts[-1]]).split("_")[1]
        groups.setdefault(subject, []).append(i)
    assert len(groups) == SUBJECT_COUNTS[DOMAINS.index(domain)]
    return [np.asarray(indices) for indices in groups.values()]


def scores(target, data, archive, matched):
    blocks = {model: [] for model in ("independent", "concatenated", "concatenated_matched")}
    for i, depth in enumerate(DEPTHS):
        width = data[depth].shape[1]
        block = slice(i * width, (i + 1) * width)
        mu = torch.from_numpy(archive[f"{target}_mu"][block])
        sd = torch.from_numpy(archive[f"{target}_sd"][block])
        ind = archive[f"{target}_depth_{depth}"]
        weights = {
            "independent": (ind[1:], ind[0]),
            "concatenated": (archive[f"{target}_concat"][1:][block], 0.0),
            "concatenated_matched": (matched[f"{target}_concat"][1:][block], 0.0),
        }
        depth_scores = {model: [] for model in weights}
        for batch in data[depth].split(256):
            x = batch.float().sub_(mu).div_(sd).double()
            for model, (w, bias) in weights.items():
                depth_scores[model].append((x @ torch.from_numpy(w).double()).numpy() + bias)
        for model in blocks:
            blocks[model].append(np.concatenate(depth_scores[model]))
    blocks = {model: np.stack(parts, axis=1) for model, parts in blocks.items()}
    ensemble = {
        "independent": blocks["independent"].mean(axis=1),
        "concatenated": blocks["concatenated"].sum(axis=1) + archive[f"{target}_concat"][0],
        "concatenated_matched": blocks["concatenated_matched"].sum(axis=1) + matched[f"{target}_concat"][0],
    }
    return blocks, ensemble


def diagnostics(target, parts, y, archive, matched):
    rows = []
    widths = [archive[f"{target}_depth_{depth}"].size - 1 for depth in DEPTHS]
    boundaries = np.cumsum(widths)[:-1]
    weights = {
        "independent": [archive[f"{target}_depth_{depth}"][1:] / len(DEPTHS) for depth in DEPTHS],
        "concatenated": np.split(archive[f"{target}_concat"][1:], boundaries),
        "concatenated_matched": np.split(matched[f"{target}_concat"][1:], boundaries),
    }
    for model, blocks in weights.items():
        norms = np.array([np.linalg.norm(w.astype(np.float64)) for w in blocks])
        for i, depth in enumerate(DEPTHS):
            h = evaluate(parts[model][:, i], y)
            rows.append({"target": target, "model": model, "depth": depth,
                         "block_l2_norm": norms[i], "norm_share": norms[i] / norms.sum(),
                         "depth_only_hter_pct": h["HTER"], "depth_only_auc_pct": h["AUC"]})
    return rows


def hter(scores, labels):
    # Same ROC threshold and error convention as evaluate(), without the extra AUC calculation.
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=1)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return 50 * (fpr[i] + fnr[i])


def bootstrap(by_target):
    rng = np.random.default_rng(0)
    differences = np.empty((REPLICATES, len(DOMAINS), 2))
    for b in range(REPLICATES):
        for i, target in enumerate(DOMAINS):
            groups, y, score = by_target[target]
            while True:
                idx = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
                if np.unique(y[idx]).size == 2:
                    break
            ind = hter(score["independent"][idx], y[idx])
            for col, model in enumerate(("concatenated", "concatenated_matched")):
                differences[b, i, col] = hter(score[model][idx], y[idx]) - ind
    rows = []
    for col, model in enumerate(("concatenated", "concatenated_matched")):
        points = []
        for i, target in enumerate(DOMAINS):
            groups, y, score = by_target[target]
            ind = evaluate(score["independent"], y)["HTER"]
            cat = evaluate(score[model], y)["HTER"]
            points.append((ind, cat))
            rows.append(interval_row(target, model, len(groups), ind, cat, differences[:, i, col]))
        for targets, ids in (("macro_mean", np.arange(4)), ("macro_without_cefa", np.arange(1, 4))):
            ind, cat = np.asarray(points)[ids].mean(axis=0)
            rows.append(interval_row(targets, model, "", ind, cat, differences[:, ids, col].mean(axis=1)))
    return rows


def interval_row(target, model, subjects, ind, cat, draws):
    lower, upper = np.percentile(draws, [2.5, 97.5])
    return {"target": target, "comparator": model, "subjects": subjects, "independent_hter_pct": ind,
            "comparator_hter_pct": cat, "gain_pp": cat - ind, "lower_95_pp": lower, "upper_95_pp": upper}


def main():
    torch.set_num_threads(2)
    out = HERE / "depth_results"
    if out.exists():
        raise FileExistsError(out)
    cache, labels = torch.load(ROOT / "outputs/feat_mean.pt", map_location="cpu", mmap=True, weights_only=True)
    config = load_paths_config(ROOT / "configs/paths.json")
    baseline = {}
    for path in ("results/decomposition.csv", "matched_results/matched_decomposition.csv"):
        with (HERE / path).open() as stream:
            for row in csv.DictReader(stream):
                if row["split"] == "target_test":
                    baseline[row["target"], row["model"]] = row
    by_target, depth_rows = {}, []
    with np.load(HERE / "results/readouts.npz") as archive, np.load(
        HERE / "matched_results/matched_readouts.npz"
    ) as matched:
        for target in DOMAINS:
            y = labels[target, "test"].numpy()
            groups = subject_groups(target, y, config)
            parts, ensemble = scores(target, cache[target, "test"], archive, matched)
            for model, score in ensemble.items():
                metrics = evaluate(score, y)
                np.testing.assert_allclose(
                    [metrics["HTER"], metrics["AUC"]],
                    [float(baseline[target, model][f"{m}_pct"]) for m in ("hter", "auc")],
                    rtol=0, atol=1e-10,
                )
            by_target[target] = groups, y, ensemble
            depth_rows.extend(diagnostics(target, parts, y, archive, matched))
            print(f"Verified scores and {len(groups)} subject groups for {target}", flush=True)
    del cache, labels
    rows = bootstrap(by_target)
    out.mkdir()
    write_csv(out / "subject_bootstrap.csv", rows)
    write_csv(out / "depth_diagnostics.csv", depth_rows)
    table(out / "subject_bootstrap.tex",
          r"Paired cluster-bootstrap intervals (1,000 replicates) for the HTER difference in percentage points, concatenation minus independent heads. The two concatenated fits use coefficients of $10^{-3}$ and $4\times10^{-3}$, respectively.",
          "llrrrrr",
          [(r["target"].replace("macro_mean", "Macro mean").replace("macro_without_cefa", "Macro without CeFA"), "Original" if r["comparator"] == "concatenated" else "Matched",
            r["subjects"], r["independent_hter_pct"], r["comparator_hter_pct"], r["gain_pp"],
            f"[{r['lower_95_pp']:.2f}, {r['upper_95_pp']:.2f}]") for r in rows],
          ["Target", "Concatenation", "Clusters", "Independent", "Concatenated", "Difference", r"95\% interval"],
          ["{}"] * 3 + ["{:.2f}"] * 3 + ["{}"])
    table(out / "cefa_depths.tex",
          r"CeFA diagnostics by depth under PSW$\to$C. Norm share sums to 100\% within each readout. For concatenation, depth-only HTER evaluates the fitted block contribution in isolation.",
          "llrrr",
          [(r["model"].replace("_", " ").capitalize(), r["depth"], 100 * r["norm_share"],
            r["depth_only_hter_pct"], r["depth_only_auc_pct"]) for r in depth_rows if r["target"] == "C"],
          ["Readout", "Depth", r"Norm share (\%)", r"Depth-only HTER (\%)", r"Depth-only AUC (\%)"],
          ["{}"] * 2 + ["{:.2f}"] * 3)


if __name__ == "__main__":
    main()
