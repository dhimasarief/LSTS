"""Evaluate the no-text Protocol 1 decomposition on the cached CLIP features."""
import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import expit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from lsts.metrics import evaluate

DEPTHS = (3, 6, 9, 12)
DOMAINS = "CPSW"
COUNTS = {
    "train": [(4800, 1200), (1090, 597), (6297, 900), (1695, 372)],
    "test": [(6739, 1200), (666, 362), (12564, 1800), (1671, 345)],
}
LAM = 1e-3
TOL = 1e-10


def fit(x, y, weight, lam=LAM):
    # Match tools/layer_hter.py::probe, including float32 and unpenalized bias.
    w = x.new_zeros(x.shape[1] + 1, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(x @ w[1:] + w[0], y, weight=weight)
        loss = loss + lam * w[1:].square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach()


def decompose(logits, y, weights, score):
    mean = logits.mean(axis=1)
    variance = ((logits - mean[:, None]) ** 2).mean(axis=1)
    signed = 1 - 2 * y
    depth_bce = weights[:, None] * np.logaddexp(0, signed[:, None] * logits)
    ensemble_bce = weights * np.logaddexp(0, signed * mean)
    # The label-dependent linear terms cancel. Compute the softplus gap independently.
    gap = weights * (np.logaddexp(0, logits).mean(axis=1) - np.logaddexp(0, mean))
    bound = weights * variance / 8
    delta = depth_bce.mean() - ensemble_bce.mean()
    residual = max(abs(delta - gap.mean()), np.max(abs(depth_bce.mean(axis=1) - ensemble_bce - gap)))
    score_residual = np.max(abs(score - mean))
    np.testing.assert_allclose(score, mean, rtol=0, atol=TOL)
    assert residual <= TOL
    assert np.min(gap) >= -TOL and np.min(bound - gap) >= -TOL
    metrics = evaluate(score, y)
    return {
        "delta": delta,
        "upper_bound": bound.mean(),
        "second_order": (weights * expit(mean) * expit(-mean) * variance / 2).mean(),
        "mean_depth_variance": variance.mean(),
        **{f"bce_depth_{d}": value for d, value in zip(DEPTHS, depth_bce.mean(axis=0))},
        "mean_individual_bce": depth_bce.mean(),
        "ensemble_bce": ensemble_bce.mean(),
        "hter_pct": metrics["HTER"],
        "auc_pct": metrics["AUC"],
        "threshold": metrics["thr"],
        "max_identity_error": residual,
        "max_score_error": score_residual,
        "min_sample_gap": gap.min(),
        "min_sample_bound_slack": (bound - gap).min(),
    }


def evaluate_protocol(features, labels, target, device, fitted):
    sources = [d for d in DOMAINS if d != target]
    source = [(d, "train") for d in sources]
    test = (target, "test")
    y = torch.cat([labels[key] for key in source]).to(device).float()
    w1 = 0.5 / (y == 1).float().mean()
    w0 = 0.5 / (y == 0).float().mean()
    sample_weight = torch.where(y == 1, w1, w0)
    # Use depth-major ordering as in layer_hter.py::run and standardize each
    # coordinate on the pooled source training data, with sample std (ddof=1).
    width = features[test][DEPTHS[0]].shape[1]
    blocks = [slice(i * width, (i + 1) * width) for i in range(len(DEPTHS))]

    def assemble(keys):
        matrix = torch.empty((sum(len(labels[key]) for key in keys), width * len(DEPTHS)), device=device)
        offset = 0
        for key in keys:
            end = offset + len(labels[key])
            for depth, block in zip(DEPTHS, blocks):
                matrix[offset:end, block].copy_(features[key][depth])
            offset = end
        return matrix

    train = assemble(source)
    mu, sd = train.mean(0), train.std(0) + 1e-6
    train.sub_(mu).div_(sd)
    independent = [fit(train[:, block].contiguous(), y, sample_weight) for block in blocks]
    concat = fit(train, y, sample_weight)
    for depth, w in zip(DEPTHS, independent):
        fitted[f"{target}_depth_{depth}"] = w.cpu().numpy()
    for name, value in {"concat": concat, "mu": mu, "sd": sd}.items():
        fitted[f"{target}_{name}"] = value.cpu().numpy()

    rows = []
    joint_w, bias = concat[1:].double(), concat[0].double()
    for split, y_split in (("source_train", y.cpu().numpy()), ("target_test", labels[test].numpy())):
        if split == "target_test":
            del train
            train = assemble([test]).sub_(mu).div_(sd)
        sample_weight_eval = np.where(y_split == 1, w1.item(), w0.item())
        separate_batches, joint_batches, direct_batches = [], [], []
        for batch in train.split(256):
            x = batch.double()
            separate_batches.append(torch.stack(
                [x[:, block] @ w[1:].double() + w[0].double() for block, w in zip(blocks, independent)], dim=1
            ).cpu().numpy())
            joint_batches.append(torch.stack(
                [len(DEPTHS) * (x[:, block] @ joint_w[block]) + bias for block in blocks], dim=1
            ).cpu().numpy())
            direct_batches.append((x @ joint_w + bias).cpu().numpy())
        del batch
        separate = np.concatenate(separate_batches)
        joint = np.concatenate(joint_batches)
        direct = np.concatenate(direct_batches)
        for model, logits, score in (
            ("independent", separate, separate.mean(axis=1)),
            ("concatenated", joint, direct),
        ):
            rows.append({
                "sources": "".join(sources), "target": target, "split": split, "model": model,
                "n": len(y_split), "n_live": int(y_split.sum()), "weight_spoof": w0.item(),
                "weight_live": w1.item(), "lambda": LAM,
                **decompose(logits, y_split, sample_weight_eval, score),
            })
    return rows


def compare_reference(rows, log):
    refs = {}
    for line in log.read_text().splitlines():
        match = re.match(r"no map, layers 3,6,9,12\s+(concat|heads)\s+(.*?)\s+mean", line)
        if match:
            model = {"concat": "concatenated", "heads": "independent"}[match[1]]
            refs[model] = dict(zip(DOMAINS, [tuple(map(float, pair.split("/"))) for pair in match[2].split()]))
    result = []
    for row in rows:
        if row["split"] == "target_test":
            hter, auc = refs[row["model"]][row["target"]]
            result.append({
                **{key: row[key] for key in ("sources", "target", "model", "hter_pct", "auc_pct")},
                "reference_hter_pct": hter, "reference_auc_pct": auc,
                "hter_difference_pp": row["hter_pct"] - hter,
                "auc_difference_pp": row["auc_pct"] - auc,
            })
    return result


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def table(path, caption, columns, rows, headers, formats):
    lines = [
        r"% Requires booktabs and graphicx.",
        r"\begin{table*}[t]", r"\centering", r"\footnotesize",
        rf"\caption{{{caption}}}",
        r"\resizebox{\textwidth}{!}{%",
        rf"\begin{{tabular}}{{{columns}}}", r"\toprule",
        " & ".join(headers) + r" \\", r"\midrule",
    ]
    lines.extend(" & ".join(fmt.format(value) for fmt, value in zip(formats, row)) + r" \\" for row in rows)
    lines.extend([r"\bottomrule", r"\end{tabular}%", "}", r"\end{table*}"])
    path.write_text("\n".join(lines) + "\n")


def export(out, rows, reference):
    write_csv(out / "decomposition.csv", rows)
    write_csv(out / "manuscript_comparison.csv", reference)
    keys = ["mean_individual_bce", "ensemble_bce", "delta", "upper_bound",
            "second_order", "mean_depth_variance", "hter_pct", "auc_pct"]
    table(
        out / "decomposition.tex",
        r"Protocol 1 without text scores. BCE, disagreement, and the curvature diagnostics use source-derived class weights. HTER and AUC are percentages.",
        "lllrrrrrrrr",
        [(rf"${r['sources']}\to {r['target']}$",
          {"source_train": "Source train", "target_test": "Target test"}[r["split"]],
          r["model"].capitalize(), *(r[k] for k in keys)) for r in rows],
        ["Protocol", "Split", "Readout", "Mean depth BCE", "Ensemble BCE", r"$\Delta$",
         "Upper bound", "Second order", "Mean variance", "HTER", "AUC"],
        ["{}"] * 3 + ["{:.6g}"] * 6 + ["{:.2f}"] * 2,
    )
    table(
        out / "depth_bce.tex",
        r"Source-weighted BCE by depth for Protocol 1 without text scores. The concatenated depth logits include the shared bias and four times each standardized block's contribution.",
        "lllrrrr",
        [(rf"${r['sources']}\to {r['target']}$",
          {"source_train": "Source train", "target_test": "Target test"}[r["split"]],
          r["model"].capitalize(), *(r[f"bce_depth_{d}"] for d in DEPTHS)) for r in rows],
        ["Protocol", "Split", "Readout", *(f"Depth {d}" for d in DEPTHS)],
        ["{}"] * 3 + ["{:.6g}"] * 4,
    )
    table(
        out / "manuscript_comparison.tex",
        r"Recomputed Protocol 1 target test HTER and AUC (\%) compared with the manuscript's no-text ablation.",
        "llrrrr",
        [(rf"${r['sources']}\to {r['target']}$", r["model"].capitalize(),
          *(r[key] for key in ("hter_pct", "reference_hter_pct", "auc_pct", "reference_auc_pct")))
         for r in reference],
        ["Protocol", "Readout", "HTER", "Manuscript HTER", "AUC", "Manuscript AUC"],
        ["{}"] * 2 + ["{:.2f}"] * 4,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    features, labels = torch.load(ROOT / "outputs/feat_mean.pt", map_location="cpu", weights_only=True, mmap=True)
    for split, counts in COUNTS.items():
        for domain, (n, live) in zip(DOMAINS, counts):
            key = (domain, split)
            np.testing.assert_array_equal(np.bincount(labels[key].numpy()), [n - live, live])
            for d in DEPTHS:
                assert features[key][d].shape == (n, 2304)
                assert features[key][d].dtype == torch.float16
    rows, fitted = [], {}
    for target in reversed(DOMAINS):
        rows.extend(evaluate_protocol(features, labels, target, args.device, fitted))
        print(f"Verified source and target decomposition for target {target}", flush=True)
    reference = compare_reference(rows, HERE / "reference_no_text.txt")
    args.out.mkdir(parents=True, exist_ok=False)
    export(args.out, rows, reference)
    np.savez(args.out / "readouts.npz", **fitted)
    print(f"Wrote {len(rows)} decomposition rows and {len(reference)} reference comparisons to {args.out}")


if __name__ == "__main__":
    main()
