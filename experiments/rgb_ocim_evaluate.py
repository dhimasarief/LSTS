"""Compare final-layer and multi-depth CLIP readouts on locally available RGB OCIM data."""
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from decompose import evaluate, fit, table, write_csv

HERE = Path(__file__).resolve().parent
OUT = HERE / "ocim_results"
DOMAINS = "CIMO"
READOUTS = {
    "embedding": "Final CLIP embedding",
    "depth12": "Final patch average (block 12)",
    "multidepth": "Four depths, no text",
    "lsts": "RGB-only LSTS",
}


@dataclass
class Samples:
    x: dict
    y: np.ndarray
    keys: np.ndarray
    subjects: np.ndarray
    protocol1: np.ndarray
    crop: np.ndarray

    def take(self, chosen):
        return Samples({name: x[chosen] for name, x in self.x.items()}, self.y[chosen],
                       self.keys[chosen], self.subjects[chosen], self.protocol1[chosen], self.crop[chosen])


def load():
    data = {}
    for domain in DOMAINS:
        with np.load(OUT / f"features_{domain}.npz") as f:
            vectors = f["embedding"]
            patches = f["patch"]
            x = {
                "embedding": vectors[:, None, :],
                "depth12": patches[:, 3:4, :],
                "multidepth": patches,
                "lsts": np.concatenate((patches, np.broadcast_to(f["text"][:, None, None], (*patches.shape[:2], 1))), 2),
            }
            samples = Samples(x, f["label"], f["key"], f["subject"], f["protocol1"], f["crop"])
            for split in np.unique(f["split"]):
                data[domain, split] = samples.take(f["split"] == split)
    return data


def train_model(sources, data, model):
    y = torch.from_numpy(np.concatenate([data[d].y for d in sources])).float()
    x = torch.from_numpy(np.concatenate([data[d].x[model] for d in sources]))
    w0 = .5 / (y == 0).float().mean()
    w1 = .5 / (y == 1).float().mean()
    weights = torch.where(y == 1, w1, w0)
    heads = []
    for features in x.unbind(dim=1):
        mu, sd = features.mean(0), features.std(0) + 1e-6
        w = fit((features - mu) / sd, y, weights)
        heads.append((mu.double(), sd.double(), w.double()))
    return heads


def predict(heads, samples, model):
    x = torch.from_numpy(samples.x[model]).double()
    return torch.stack([
        ((features - mu) / sd) @ w[1:] + w[0]
        for features, (mu, sd, w) in zip(x.unbind(dim=1), heads)
    ]).mean(dim=0).numpy()


def source_dev(data):
    train, dev, test = {}, {}, {}
    for d in DOMAINS:
        split = data[d, "train"]
        test[d] = data[d, "test"]
        if d == "O":
            train[d] = split.take(split.protocol1)
            dev[d] = data[d, "dev"].take(data[d, "dev"].protocol1)
            test[d] = test[d].take(test[d].protocol1)
        else:
            # Deterministic, subject-disjoint holdout from source training only.
            subjects = np.unique(split.subjects)
            rng = np.random.default_rng(0)
            held_out = np.isin(split.subjects, rng.permutation(subjects)[:round(len(subjects) / 4)])
            train[d], dev[d] = split.take(~held_out), split.take(held_out)
        assert not set(train[d].subjects) & set(dev[d].subjects)
        assert all(np.unique(group.y).size == 2 for group in (train[d], dev[d], test[d]))
    return train, dev, test


def metrics(protocol, sources, target, model, y, score, threshold, n_train, n_val):
    result = evaluate(score, y)
    return {
        "evaluation": protocol, "sources": sources, "target": target, "readout": model,
        "train_n": n_train, "calibration_n": n_val, "test_n": len(y),
        "hter_at_target_eer_pct": result["HTER"],
        "acer_at_source_threshold_pct": evaluate(score, y, threshold)["HTER"],
        "auc_pct": result["AUC"], "target_eer_threshold": result["thr"],
        "source_threshold": threshold,
    }


def loo(data):
    train = {d: data[d, "train"] for d in DOMAINS}
    test = {d: data[d, "test"] for d in DOMAINS}
    rows = []
    for model in READOUTS:
        folds = {"".join(pair): train_model(pair, train, model) for pair in combinations(DOMAINS, 2)}
        for target in DOMAINS:
            sources = DOMAINS.replace(target, "")
            heads = train_model(sources, train, model)
            y_val = np.concatenate([train[d].y for d in sources])
            oof = np.concatenate([predict(folds[sources.replace(d, "")], train[d], model) for d in sources])
            threshold = evaluate(oof, y_val)["thr"]
            rows.append(metrics("ocim_loo", sources, target, model, test[target].y,
                                predict(heads, test[target], model), threshold,
                                sum(len(train[d].y) for d in sources), len(y_val)))
    return rows


def single(data):
    train, dev, test = source_dev(data)
    rows = []
    for model in READOUTS:
        for src in DOMAINS:
            heads = train_model(src, train, model)
            threshold = evaluate(predict(heads, dev[src], model), dev[src].y)["thr"]
            for tgt in DOMAINS:
                rows.append(metrics("local_single_source", src, tgt, model, test[tgt].y,
                                    predict(heads, test[tgt], model), threshold, len(train[src].y), len(dev[src].y)))
    return rows


def export(results):
    write_csv(OUT / "rgb_transfer.csv", results)
    summaries = []
    for protocol in ("ocim_loo", "local_single_source"):
        for readout in READOUTS:
            rows = [r for r in results if r["evaluation"] == protocol and r["readout"] == readout]
            for split in ("off_diagonal", "intra") if protocol == "local_single_source" else ("cross",):
                chosen = [r for r in rows if (r["sources"] == r["target"]) == (split == "intra")]
                summaries.append({
                    "evaluation": protocol, "split": split, "readout": readout,
                    **{key: np.mean([r[key] for r in chosen]) for key in (
                        "hter_at_target_eer_pct", "acer_at_source_threshold_pct", "auc_pct"
                    )},
                })
    write_csv(OUT / "rgb_summary.csv", summaries)
    table(
        OUT / "ocim_loo.tex",
        r"RGB-only OCIM leave-one-out comparison with frozen CLIP ViT-B/16. Each target cell reports HTER/AUC in percent at the benchmark operating point (HTER at target EER; AUC is threshold-free). The last column gives mean HTER at source-only thresholds.",
        "lcccccc",
        [(name,
          *(f"{r['hter_at_target_eer_pct']:.2f}/{r['auc_pct']:.2f}"
            for r in results if r["evaluation"] == "ocim_loo" and r["readout"] == key),
          f"{row['hter_at_target_eer_pct']:.2f}/{row['auc_pct']:.2f}",
          f"{row['acer_at_source_threshold_pct']:.2f}")
         for key, name in READOUTS.items()
         for row in summaries if row["evaluation"] == "ocim_loo" and row["readout"] == key],
        ["Readout", r"$IMO\to C$", r"$CMO\to I$", r"$CIO\to M$", r"$CIM\to O$", "Mean", "Source-fixed HTER"],
        ["{}"]*7,
    )
    table(
        OUT / "single_source.tex",
        r"Local RGB-only single-source transfers. Each cell reports source-calibrated ACER in percent. The diagonal is within-domain testing. The last column averages all 12 off-diagonal transfers.",
        "llccccc",
        [(name, source,
          *(f"{r['acer_at_source_threshold_pct']:.2f}" for r in results
            if r["evaluation"] == "local_single_source" and r["sources"] == source and r["readout"] == name_key),
          f"{row['acer_at_source_threshold_pct']:.2f}" if source == DOMAINS[0] else "")
         for name_key, name in READOUTS.items()
         for row in summaries if row["evaluation"] == "local_single_source" and row["readout"] == name_key
         and row["split"] == "off_diagonal"
         for source in DOMAINS],
        ["Readout", "Source", "C", "I", "M", "O", "Cross mean"],
        ["{}"]*7,
    )


def main():
    torch.set_num_threads(3)
    data = load()
    for (d, split), samples in data.items():
        print(d, split, len(samples.y), np.bincount(samples.y).tolist(),
              dict(zip(*np.unique(samples.crop, return_counts=True))), flush=True)
    rows = loo(data) + single(data)
    assert len(rows) == 80
    export(rows)


if __name__ == "__main__":
    main()
