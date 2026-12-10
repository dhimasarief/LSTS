"""Figures for the strict per-target paper: fig_depth.pdf (single-block curve) and fig_share.pdf (modality shares),
written to paper_tifs/figs/. Data: results/block_strict/paper_figs_strict.json (tools/paper_figs_strict.py).
Usage (from the LSTS folder):  python tools/make_figs_strict.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = os.path.join(os.path.dirname(ROOT), "paper_tifs", "figs")
D = json.load(open(os.path.join(os.path.dirname(ROOT), "results", "block_strict", "paper_figs_strict.json")))

plt.rcParams.update({"font.size": 8, "font.family": "serif"})

# 1. single-block curve: per-target LOSO mean (dashed) and test mean (solid), one head, one block for all modalities
blocks = np.arange(1, 13)
loso = [D["uniform"][str(b)]["loso_mean"] for b in blocks]
test = [D["uniform"][str(b)]["test_mean"] for b in blocks]
fig, ax = plt.subplots(figsize=(3.5, 2.4))
ax.plot(blocks, loso, "--o", ms=3, color="#0072B2", label="source LOSO (per target, mean)")
ax.plot(blocks, test, "-s", ms=3, color="#D55E00", label="test HTER (mean over targets)")
ax.set_xlabel("CLIP block (all modalities)")
ax.set_ylabel("HTER (%)")
ax.set_xticks(blocks)
ax.grid(alpha=0.3, lw=0.5)
ax.legend(frameon=False, fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(PAPER, "fig_depth.pdf"))

# 2. modality shares for each target's own configuration
targets = ["C", "P", "S", "W"]
names = {"C": "CPS$\\to$W", "P": "CPW$\\to$S", "S": "CSW$\\to$P", "W": "PSW$\\to$C"}
share = np.array([D["share"][t]["share"] for t in targets])  # [4 targets, 3 modalities]
labels = ["RGB", "Depth", "IR"]
fig, ax = plt.subplots(figsize=(3.5, 2.4))
x = np.arange(len(targets))
w = 0.26
for i, (lab, col) in enumerate(zip(labels, ["#E69F00", "#56B4E9", "#009E73"])):
    ax.bar(x + (i - 1) * w, 100 * share[:, i], w, color=col, label=lab)
ax.set_xticks(x)
ax.set_xticklabels([names[t] + "\n" + "(%d,%d,%d)" % tuple(D["share"][t]["cfg"]) for t in targets], fontsize=6.5)
ax.set_ylabel("share of score variance (%)")
ax.set_ylim(0, 75)
ax.grid(axis="y", alpha=0.3, lw=0.5)
ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper center")
fig.tight_layout()
fig.savefig(os.path.join(PAPER, "fig_share.pdf"))
print("wrote", os.path.join(PAPER, "fig_depth.pdf"), os.path.join(PAPER, "fig_share.pdf"))
