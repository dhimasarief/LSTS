"""Render the efficiency figure using the measurements in table8_complexity.tex."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

output = Path(__file__).resolve().parents[1] / "outputs" / "figures"
output.mkdir(parents=True, exist_ok=True)

models = ["ViT", "MMDG", "CLIP", "MMDG++", "Frozen LaTRA", "Two-stage LaTRA"]
macs = [52.69, 52.90, 52.69, 53.01, 52.69, 52.6903]
trainable = [86.10e6, 2.31e6, 150.07e6, 2.45e6, 9232, 86_226_448]
parameter_labels = ["86.10 M", "2.31 M", "150.07 M", "2.45 M", "9,232", "86.23 M"]
rows = np.arange(len(models))
colors = ["#235CAA"] * 4 + ["#D86523", "#91456E"]

plt.rcParams.update({"font.size": 7, "axes.titlesize": 8, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#A5AEBD", "pdf.fonttype": 42})
fig, (compute, size) = plt.subplots(1, 2, figsize=(3.45, 1.78), sharey=True,
                                    gridspec_kw={"width_ratios": [1, 1.28]}, layout="constrained")
for ax in (compute, size):
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E0E6EF", linewidth=.6)
    ax.tick_params(axis="both", length=2, pad=2)
    ax.set_ylim(len(models) - .4, -.6)

compute.scatter(macs[:-1], rows[:-1], c=colors[:-1], s=16, zorder=3)
compute.scatter(macs[-1], rows[-1], edgecolors=colors[-1], facecolors="none", s=16, zorder=3)
for value, y in zip(macs, rows):
    compute.annotate(f"{value:.2f}", (value, y), xytext=(4, 0), textcoords="offset points",
                     va="center", fontsize=6.5)
compute.set(xlim=(52.60, 53.25), xticks=[52.7, 52.9, 53.1],
            title="Inference MACs (G)", yticks=rows, yticklabels=models)
size.scatter(trainable, rows, c=colors, s=16, zorder=3)
for value, y, label in zip(trainable, rows, parameter_labels):
    size.annotate(label, (value, y), xytext=(4, 0), textcoords="offset points",
                  va="center", fontsize=6.5)
size.set(xscale="log", xlim=(4e3, 1.5e10), xticks=[1e4, 1e6, 1e8],
         xticklabels=["10 K", "1 M", "100 M"], title="Trainable parameters")
size.tick_params(axis="y", left=False)
fig.savefig(output / "efficiency.pdf")
