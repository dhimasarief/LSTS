"""Aggregate evaluation exports and produce the revision's LaTeX operating-point tables."""
import csv
from collections import defaultdict

import numpy as np

from decompose import HERE, table, write_csv
from evaluation_protocol import METRICS, SEEDS

ROOT = HERE / "evaluation_results"
TABLES = HERE / "manuscript" / "tables"
GROUPS = (
    ("1", "complete", "Protocol 1"),
    ("2", "D missing", "Protocol 2, depth missing"),
    ("2", "IR missing", "Protocol 2, IR missing"),
    ("2", "RGB only", "Protocol 2, RGB only"),
    ("3", "complete", "Protocol 3"),
    ("2+", "complete", "Protocol 2+"),
)
SPLIT = {"W": r"$CPS\to W$", "S": r"$CPW\to S$", "P": r"$CSW\to P$", "C": r"$PSW\to C$",
         "PS": r"$CW\to PS$", "CW": r"$PS\to CW$", "Macro mean": "Macro mean"}
HEADERS = ["Setting", "Split", "Target EER HTER", "Source HTER", "Complete threshold HTER", "AUC",
           r"TPR at 1\% FPR"]


def read(path):
    with path.open() as source:
        return list(csv.DictReader(source))


def summary(grouped):
    rows = []
    for key, values in grouped.items():
        protocol, condition, target = key
        result = {"protocol": protocol, "condition": condition, "target": target, "draws": len(values)}
        for metric in METRICS:
            samples = [float(row[metric]) for row in values]
            result[f"{metric}_mean"] = float(np.mean(samples))
            result[f"{metric}_std"] = float(np.std(samples, ddof=1)) if len(samples) > 1 else ""
        rows.append(result)
    return rows


def formatted(row, metric):
    mean = row[f"{metric}_mean"]
    sd = row[f"{metric}_std"]
    return f"{mean:.2f}" if sd == "" else rf"\({mean:.2f}\pm{sd:.2f}\)"


def main():
    inputs = read(ROOT / "p1_p2_p3.csv")
    for seed in SEEDS:
        complete = ROOT / f"p2plus_seed_{seed}.csv"
        rows = (read(complete) if complete.exists() else
                [row for target in "WSPC" for row in read(ROOT / f"p2plus_seed_{seed}_{target}.csv")])
        assert len(rows) == 4 and all(r["seed"] == str(seed) for r in rows)
        inputs.extend(rows)
    assert len(inputs) == 38
    assert all(0 <= float(r[k]) <= 100 for r in inputs for k in METRICS)
    for r in inputs:
        if r["condition"] == "complete":
            assert r["source_threshold"] == r["complete_source_threshold"]
            assert r["source_hter_pct"] == r["complete_threshold_hter_pct"]
    write_csv(ROOT / "operating_points.csv", inputs)
    grouped = defaultdict(list)
    for protocol, condition, _ in GROUPS:
        candidates = [r for r in inputs if (r["protocol"], r["condition"]) == (protocol, condition)]
        for r in candidates:
            grouped[protocol, condition, r["target"]].append(r)
        for seed in dict.fromkeys(r["seed"] for r in candidates):
            chosen = [r for r in candidates if r["seed"] == seed]
            assert len(chosen) == (2 if protocol == "3" else 4)
            grouped[protocol, condition, "Macro mean"].append(
                {k: np.mean([float(r[k]) for r in chosen]) for k in METRICS}
            )
    # Protocol 2's standard summary averages the three missing conditions as well as targets.
    grouped["2", "missing mean", "Macro mean"].append(
        {k: np.mean([float(r[k]) for r in inputs if r["protocol"] == "2"]) for k in METRICS}
    )
    by_seed = []
    for seed in SEEDS:
        draw = [r for r in inputs if r["protocol"] == "2+" and r["seed"] == str(seed)]
        by_seed.append({"seed": seed, **{k: np.mean([float(r[k]) for r in draw]) for k in METRICS}})
    write_csv(ROOT / "p2plus_by_seed.csv", by_seed)
    rows = summary(grouped)
    write_csv(ROOT / "operating_summary.csv", rows)
    titles = {(p, c): name for p, c, name in GROUPS}
    titles["2", "missing mean"] = "Protocol 2, missing mean"

    def make_table(path, chosen, metadata_columns):
        display = []
        for r in chosen:
            metrics = [formatted(r, m) for m in METRICS]
            if r["protocol"] != "2":
                metrics[2] = "--"
            metadata = [titles[r["protocol"], r["condition"]]]
            if metadata_columns == 2:
                metadata.append(SPLIT[r["target"]])
            display.append(metadata + metrics)
        columns = "l" * metadata_columns + "r" * len(METRICS)
        headers = (HEADERS if metadata_columns == 2 else [HEADERS[0], *HEADERS[2:]])
        table(path,
              r"Operating points for LSTS with text scores. Metrics are percentages. Source HTER uses the condition-specific source threshold. Complete threshold HTER transfers the source threshold from complete modalities. Protocol~2+ reports mean $\pm$ sample standard deviation across five mask draws.",
              columns, display, headers, ["{}"] * len(headers))

    make_table(ROOT / "operating_detail.tex", rows, 2)
    make_table(ROOT / "operating_macro.tex", [r for r in rows if r["target"] == "Macro mean"], 1)
    for kind in ("detail", "macro"):
        content = (ROOT / f"operating_{kind}.tex").read_text()
        content = content.replace(r"\resizebox", rf"\label{{tab:operating-{kind}}}" + "\n" + r"\resizebox", 1)
        (TABLES / f"operating_{kind}.tex").write_text(content)


if __name__ == "__main__":
    main()
