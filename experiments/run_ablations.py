"""Protocol 1 comparisons on frozen features. Outputs one CSV per analysis."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, softmax
import torch
from torch import nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from lsts.metrics import evaluate

DOMAINS = "WSPC"
DEPTHS = (3, 6, 9, 12)


def linear(x, y, weights, dtype=np.float32):
    features, labels = x.numpy().astype(dtype, copy=False), y.numpy()
    weights = weights.numpy() / len(labels)

    def objective(w):
        w = w.astype(dtype, copy=False)
        z = features @ w[1:] + w[0]
        errors = weights * (expit(z) - labels)
        return (
            np.sum(weights * (np.logaddexp(0, z) - labels * z), dtype=np.float64)
            + .001 * np.dot(w[1:], w[1:]),
            np.r_[errors.sum(), features.T @ errors + .002 * w[1:]],
        )

    result = minimize(objective, np.zeros(x.shape[1] + 1), method="L-BFGS-B", jac=True,
                      options={"maxiter": 1200, "ftol": 1e-9, "gtol": 1e-6})
    if not result.success:
        if dtype == np.float32:
            return linear(x, y, torch.from_numpy(weights * len(labels)), dtype=np.float64)
        raise RuntimeError(result.message)
    return torch.from_numpy(result.x).float()


def nonlinear(x, y, weights, queries, adapter=False):
    torch.manual_seed(0)
    if adapter:
        # Visual CLIP-Adapter: bottleneck residual plus fixed text prototypes.
        # x contains three normalized visual embeddings and two text prototypes
        # per modality are supplied by the caller.
        net = nn.Sequential(nn.Linear(512, 128, bias=False), nn.ReLU(),
                            nn.Linear(128, 512, bias=False), nn.ReLU())
        train, test, directions = x, queries[0], queries[1]

        def logits(features):
            mixed = F.normalize(.8 * features + .2 * net(features), dim=-1)
            return 100 * (mixed * directions).sum(-1).mean(-1)
    else:
        net = nn.Sequential(nn.Linear(x.shape[-1], 16), nn.GELU(), nn.Linear(16, 1))
        train, test = x, queries

        def logits(features):
            return net(features).squeeze(-1)

    optimizer = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.01)
    for _ in range(20):
        for batch in torch.randperm(len(y)).split(256):
            optimizer.zero_grad()
            F.binary_cross_entropy_with_logits(logits(train[batch]), y[batch], weight=weights[batch]).backward()
            optimizer.step()
    with torch.no_grad():
        if adapter:
            return logits(test).numpy()
        return [torch.cat([logits(part) for part in target.split(512)]).numpy() for target in test]


def class_weights(y):
    return torch.where(y == 1, .5 / (y == 1).float().mean(), .5 / (y == 0).float().mean())


def readouts(features, labels, text, keys, sources, queries, mode):
    train_keys = [(d, "train") for d in sources]
    y = torch.cat([labels[k] for k in train_keys]).float()
    predictions = {q: [] for q in queries}

    def feature(key, depth):
        f = features[key][depth].float()
        return torch.cat((f, text[key]), dim=1) if mode != "linear_no_text" else f

    for depth in keys:
        x = torch.cat([feature(k, depth) for k in train_keys])
        mu, sd = x.mean(0), x.std(0) + 1e-6
        x.sub_(mu).div_(sd)
        xt = [(feature(q, depth) - mu) / sd for q in queries]
        if mode == "mlp":
            outputs = nonlinear(x, y, class_weights(y), xt)
        else:
            w = linear(x, y, class_weights(y))
            outputs = [(f.double() @ w[1:].double() + w[0]).numpy() for f in xt]
        for q, z in zip(queries, outputs):
            predictions[q].append(z)
    return {q: np.stack(v, axis=1) for q, v in predictions.items()}


def depth_weights(folds, y):
    weights = class_weights(torch.from_numpy(y).float()).numpy() / len(y)

    def objective(theta):
        z = folds @ softmax(theta)
        return np.sum(weights * (np.logaddexp(0, z) - y * z))

    result = minimize(objective, np.zeros(folds.shape[1]), method="BFGS")
    if not result.success:
        raise RuntimeError(result.message)
    return softmax(result.x)


def load_extract(output, backbone, kind, labels):
    features = {}
    for key, expected in labels.items():
        d, split = key
        data, actual = torch.load(output / f"{backbone}_{d}_{split}.pt", weights_only=True, mmap=True)
        np.testing.assert_array_equal(expected, actual)
        features[key] = {depth: x for (name, depth), x in data.items() if name == kind}
    return features


def attack_rows(target, labels, score, no_text, thresholds):
    if target not in "CS":
        return []
    path = ROOT / f"MMDG-Benchmark/{target}-test.txt"
    paths = [line.split()[0] for line in path.read_text().splitlines() if line.strip()]
    np.testing.assert_array_equal(labels, [int(line.split()[-1]) for line in path.read_text().splitlines() if line.strip()])
    groups = []
    for name, label in zip(paths, labels):
        parts = Path(name).parts
        if label == 1:
            groups.append("live")
        elif target == "S":
            groups.append("print")
        elif parts[1] == "CeFA-Mask":
            groups.append("mask")
        else:
            groups.append({"2": "print", "4": "replay"}[parts[4].split("_")[-1]])
    groups = np.array(groups)
    rows = []
    for group in sorted(set(groups) - {"live"}):
        selected = (groups == "live") | (groups == group)
        for mode, z, threshold in zip(("no_text", "lsts"), (no_text, score), thresholds):
            y = labels[selected]
            for operating_point, cutoff in (("source_eer", threshold),
                                            ("target_eer", evaluate(z, labels)["thr"])):
                pred = z[selected] >= cutoff
                rows.append(dict(target=target, attack=group, readout=mode,
                                 operating_point=operating_point, threshold=cutoff,
                                 n_attacks=int((y == 0).sum()), n_live=int((y == 1).sum()),
                                 apcer=100 * pred[y == 0].mean(), bpcer=100 * (~pred[y == 1]).mean(),
                                 hter=evaluate(z[selected], y, cutoff)["HTER"]))
    return rows


def save(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("cached", "clip", "dinov2"))
    parser.add_argument("--out", type=Path, default=HERE / "ablation_runs")
    args = parser.parse_args()
    torch.set_num_threads(2)
    features, labels = torch.load(ROOT / "outputs/feat_mean.pt", weights_only=True, mmap=True)
    text = {}
    with np.load(ROOT / "outputs/figdata/zeroshot_scores.npz") as archive:
        for key, y in labels.items():
            d, split = key
            stem = d + ("t" if split == "test" else "")
            np.testing.assert_array_equal(archive[f"{stem}_y"], y)
            text[key] = torch.from_numpy(np.stack([archive[f"{stem}_{m}"] for m in ("rgb", "depth", "ir")], 1)).float()
    rows, attacks = [], []
    if args.group == "clip":
        patch = load_extract(args.out, "clip", "patch", labels)
        cls = load_extract(args.out, "clip", "cls", labels)
        embedding = load_extract(args.out, "clip", "embedding", labels)
        directions = torch.from_numpy(np.load(args.out / "clip_directions.npy")).float()
    elif args.group == "dinov2":
        patch = load_extract(args.out, "dinov2", "patch", labels)
    for t in DOMAINS:
        sources = DOMAINS.replace(t, "")
        target = (t, "test")
        y = labels[target].numpy()
        methods = {}
        if args.group == "cached":
            methods["zero_shot"] = text[target].mean(1).numpy()
            for mode in ("linear", "linear_no_text", "mlp"):
                methods[mode] = readouts(features, labels, text, DEPTHS, sources, [target], mode)[target].mean(1)
            # Learn a simplex combination on source-domain out-of-fold logits only.
            pooled = {mode: [] for mode in ("linear", "linear_no_text")}
            source_y = np.concatenate([labels[(d, "train")].numpy() for d in sources])
            for d in sources:
                query = (d, "train")
                for mode in pooled:
                    pred = readouts(features, labels, text, DEPTHS, sources.replace(d, ""), [query], mode)[query]
                    pooled[mode].append(pred)
            raw = readouts(features, labels, text, DEPTHS, sources, [target], "linear")[target]
            out_of_fold = np.concatenate(pooled["linear"])
            mix = depth_weights(out_of_fold, source_y)
            methods["learned_weights"] = raw @ mix
            thresholds = [evaluate(np.concatenate(pooled[mode]).mean(1), source_y)["thr"]
                          for mode in ("linear_no_text", "linear")]
            attacks.extend(attack_rows(t, y, methods["linear"], methods["linear_no_text"], thresholds))
        elif args.group == "clip":
            patch_logits = readouts(patch, labels, text, range(1, 13), sources, [target], "linear")[target]
            for name, depths in (("patch_4", DEPTHS), ("patch_4_8_12", (4, 8, 12)),
                                 ("patch_12", range(1, 13))):
                methods[name] = patch_logits[:, [d - 1 for d in depths]].mean(1)
            cls_logits = readouts(cls, labels, text, DEPTHS, sources, [target], "linear")[target]
            methods["cls_4"] = cls_logits.mean(1)
            keys = [(d, "train") for d in sources]
            x = F.normalize(torch.cat([embedding[k][12].float() for k in keys]).reshape(-1, 3, 512), dim=-1)
            test_x = F.normalize(embedding[target][12].float().reshape(-1, 3, 512), dim=-1)
            train_y = torch.cat([labels[k] for k in keys]).float()
            methods["clip_adapter"] = nonlinear(x, train_y, class_weights(train_y), (test_x, directions), adapter=True)
        else:
            methods["dinov2"] = readouts(patch, labels, text, DEPTHS, sources, [target], "linear_no_text")[target].mean(1)
        for method, score in methods.items():
            result = evaluate(score, y)
            rows.append(dict(method=method, target=t, hter=result["HTER"], auc=result["AUC"],
                             hter_zero=evaluate(score, y, 0)["HTER"] if method == "zero_shot" else ""))
        save(args.out / f"{args.group}_results.csv", rows)
        print(t, [(r["method"], round(r["hter"], 2)) for r in rows if r["target"] == t], flush=True)
    if attacks:
        save(args.out / "attack_results.csv", attacks)


if __name__ == "__main__":
    main()
