"""Render the main ablation panels from the Protocol 1 and supplement results."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

output = Path(__file__).resolve().parents[1] / "outputs" / "figures"
output.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, TEAL, PURPLE, GRAY = "#235CAA", "#D86523", "#00836B", "#874EA4", "#606D7F"
plt.rcParams.update({
    "font.size": 7, "axes.titlesize": 8, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#A5AEBD", "axes.labelcolor": "#243349",
    "text.color": "#243349", "pdf.fonttype": 42,
})
# Each figure is single-column with stacked panels.
fig_readout, axes_readout = plt.subplots(3, 1, figsize=(3.45, 4.05), layout="constrained",
                                         gridspec_kw={"height_ratios": [1.12, 1, 1]})
fig_text, axes_text = plt.subplots(3, 1, figsize=(3.45, 3.75), layout="constrained",
                                   gridspec_kw={"height_ratios": [.8, 1, 1.15]})
fig_transfer, axes_transfer = plt.subplots(3, 1, figsize=(3.45, 3.85), layout="constrained",
                                           gridspec_kw={"height_ratios": [.85, .85, 1.25]})
axes = np.array([axes_readout, axes_text, axes_transfer])


def panel(ax, caption, axis="y"):
    ax.set_title(caption, loc="left", pad=5)
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color="#E0E6EF", linewidth=.55)
    ax.tick_params(length=2, pad=2, color="#8390A1")


def bars(ax, labels, vals, colors):
    y = np.arange(len(vals))
    ax.barh(y, vals, color=colors, height=.62)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, max(vals) * 1.24)
    for i, v in enumerate(vals):
        ax.text(v + max(vals) * .025, i, f"{v:.2f}", va="center", fontsize=6.5)


ax = axes[0, 1]
panel(ax, "(b) Readout by target")
for x, values, color, marker, label in (
    (-.15, [.47, 4.27, 6.60, 15.61, 6.74], GRAY, "s", "Concat."),
    (0, [1.07, 5.27, 9.91, 6.60, 5.71], BLUE, "^", "Independent"),
    (.15, [.26, 5.07, 7.81, 6.43, 4.89], ORANGE, "o", "LaTRA"),
):
    ax.plot(np.arange(5) + x, values, marker, color=color, markersize=3.8, label=label)
ax.axvline(3.5, color="#A5AEBD", ls=":", lw=.7)
ax.set_xticks(range(5), ["WMCA", "SURF", "PADISI", "CeFA", "Mean"], fontsize=6)
ax.set_ylim(-.3, 17.5)
ax.legend(frameon=False, fontsize=5.8, loc="upper left", handletextpad=.2)
ax.set_ylabel("HTER (%)")

ax = axes[0, 0]
panel(ax, "(a) Readout and adaptation", "x")
bars(ax, ["4 linear heads", "3 blocks", "All blocks", "MLP heads", "Class token",
          "Learned weights", "CLIP-Adapter"], [4.89, 4.78, 4.92, 5.46, 6.76, 6.83, 19.27],
     [ORANGE, BLUE, BLUE, TEAL, TEAL, TEAL, GRAY])
ax.set_xlabel("Mean HTER (%)")

ax = axes[0, 2]
panel(ax, "(c) Regularization sweep")
for values, color, marker, label in (
    ([5.54, 5.71, 5.93, 7.30, 10.72], BLUE, "^", "No text"),
    ([4.73, 4.89, 5.44, 6.81, 10.35], ORANGE, "o", "With text"),
):
    ax.plot(range(5), values, color=color, marker=marker, ms=3, lw=1.25, label=label)
ax.axvline(1, color=GRAY, ls=":", lw=.75)
ax.set_xticks(range(5), [r"$10^{-4}$", r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$", r"$1$"])
ax.set_xlabel(r"Penalty $\lambda$")
ax.set_ylabel("Mean HTER (%)")
ax.legend(frameon=False, fontsize=6, loc="upper left")

ax = axes[1, 0]
panel(ax, "(a) Ways to use text", "x")
bars(ax, ["No text", "Map halves", "Map pooling", "Text scalar"], [5.71, 5.23, 5.87, 4.89],
     [GRAY, PURPLE, PURPLE, ORANGE])
ax.set_xlabel("Mean HTER (%)")

ax = axes[1, 1]
panel(ax, "(b) Prompt count")
for vals, color, marker, label in (
    ([5.71, 5.37, 5.24, 4.89], ORANGE, "o", "Protocol 1"),
    ([12.66, 12.43, 12.14, 11.96], BLUE, "s", "LOSO"),
):
    ax.plot([0, 1, 3, 5], vals, marker=marker, color=color, lw=1.2, ms=3.5, label=label)
ax.set_xticks([0, 1, 3, 5])
ax.set_ylim(4, 14)
ax.set_xlabel("Prompts per class")
ax.set_ylabel("Mean HTER (%)")
ax.legend(frameon=False, fontsize=6, loc="center right")

ax = axes[1, 2]
panel(ax, "(c) Semantic controls", "x")
labels = ["Full embedding", "Random dirs.", "Face attributes", "Object prompts", "Generic",
          "Paraphrased", "Live/spoof"]
lo = np.array([7.23, 5.60, 5.62, 5.41, 5.37, 4.98, 4.89])
hi = [7.23, 5.98, 5.79, 5.97, 5.37, 4.98, 4.89]
ax.axvline(5.71, color=GRAY, ls=":", lw=.8)
for i, (a, b) in enumerate(zip(lo, hi)):
    color = ORANGE if i >= 5 else PURPLE
    if a == b:
        ax.scatter(a, i, s=13, color=color)
    else:
        ax.plot([a, b], [i, i], "|-", color=color, lw=1.25, ms=4)
ax.set_yticks(range(len(labels)), labels)
ax.invert_yaxis()
ax.set_xlim(4.65, 7.5)
ax.set_xlabel("Mean HTER (%)")

ax = axes[2, 0]
panel(ax, "(a) Attack-type change", "x")
vals = [-.38, -.08, .04, -.26]
ax.axvline(0, color=GRAY, lw=.75)
ax.barh(range(4), vals, height=.56, color=[TEAL, TEAL, ORANGE, TEAL])
ax.set_yticks(range(4), ["CeFA print", "CeFA replay", "CeFA mask", "SURF print"])
ax.invert_yaxis()
ax.set_xlim(-.45, .13)
ax.set_xlabel("HTER change with text (pp)")

ax = axes[2, 1]
panel(ax, "(b) Paired text gain", "x")
ax.axvline(0, color=GRAY, ls=":", lw=.85)
for i, (a, b) in enumerate([(0.27, 1.15), (-.07, .90), (.54, 1.51), (.10, 1.30)]):
    ax.plot([a, b], [i, i], "|-", color=TEAL if a > 0 else GRAY, lw=2, ms=6)
ax.set_xlim(-.20, 1.68)
ax.set_yticks(range(4), ["Complete", "No depth", "No IR", "RGB only"])
ax.invert_yaxis()
ax.set_xlabel("95% interval (pp)")

ax = axes[2, 2]
panel(ax, "(c) Encoder comparison", "x")
labels = ["ViT-B/16", "DINO", "DINOv2", "CLIP-B/16", "SigLIP", "CLIP-L/14"]
for i, (a, b) in enumerate(zip([6.27, 10.32, 9.06, 5.71, 5.62, 3.89],
                               [None, None, None, 4.89, 5.18, 3.56])):
    if b is not None:
        ax.plot([b, a], [i, i], color="#A5AEBD", lw=1)
        ax.scatter(b, i, color=ORANGE, s=14)
    ax.scatter(a, i, color=BLUE, marker="^", s=17)
ax.set_xlim(3, 13.2)
ax.set_yticks(range(6), labels)
ax.invert_yaxis()
ax.scatter([], [], marker="^", color=BLUE, s=12, label="No text")
ax.scatter([], [], color=ORANGE, s=12, label="With text")
ax.legend(loc="lower right", frameon=False, fontsize=5.5, handletextpad=.15, borderpad=.1)
ax.set_xlabel("Mean HTER (%)")

for name, figure in (("readout", fig_readout), ("text", fig_text), ("transfer", fig_transfer)):
    figure.savefig(output / f"ablation_{name}.pdf")
