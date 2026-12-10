"""Exact evidence maps of the per-modality readout (RGB block 9, depth block 1, IR block 1), as the LSTS evidence figure.

Same test images as tools/evidence_maps.py: for each target t, one spoof image of the target TEST split drawn with
np.random.default_rng(0) (not selected).  The head is the one trained on the three source datasets of t, with the
class-balanced L2 logistic regression (lambda 1e-3, L-BFGS) on the cached patch averages (block_search_permod.py).

The head is linear in the patch average, so the score splits exactly into
  g = sum_m sum_i P[m,i] + b,      P[m,i] = (1/196) (w_m / sd_m)^T (h_{m,i} - mu_m),
where h_{m,i} is patch token i of modality m at its block l_m, and b is the bias.  The check |g - sum| is printed.

Usage (from the LSTS folder): python tools/evidence_ours.py
Writes outputs/figures/evidence_ours/*.png and outputs/figures/fig_evidence_ours.tex.
"""
import os, sys
import clip, numpy as np, torch, torch.nn.functional as F
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from lsts.data import CLIP_MEAN, CLIP_STD, MultiModalFAS, load_paths_config
from lsts.templates import MODALITIES
sys.path.insert(0, os.path.join(ROOT, "tools"))
from block_search_permod import load_split, feat, MOD, LAM, DS, dev  # noqa: E402

from strict_protocols import selections  # noqa: E402  (per-target configuration, strict protocol)
SEL = {t: selections()[t]["search"] for t in "WSPC"}  # (rgb, depth, ir) blocks per held-out target, 1-based
BLK = {}
torch.manual_seed(0)
cm = clip.load("ViT-B/16", device="cpu", jit=False)[0].float().to(dev).eval(); v = cm.visual


@torch.no_grad()
def tokens(x, m):
    """patch tokens after block BLK[m] of the frozen encoder -> [196, 768]"""
    t = v.conv1(x).flatten(2).permute(0, 2, 1)
    t = v.ln_pre(torch.cat([v.class_embedding.expand(len(x), 1, -1), t], 1) + v.positional_embedding)
    for l, b in enumerate(v.transformer.resblocks, 1):
        t = b(t.permute(1, 0, 2)).permute(1, 0, 2)
        if l == BLK[m]:
            return t[0, 1:]
    raise ValueError(m)


def fit(tr, y):
    """same probe as tools/block_search_permod.py: returns w [D+1], mu, sd"""
    mu, sd = tr.mean(0), tr.std(0) + 1e-6; z = (tr - mu) / sd
    w = torch.zeros(tr.shape[1] + 1, device=dev, requires_grad=True)
    wt = torch.where(y == 1, 0.5 / (y == 1).float().mean(), 0.5 / (y == 0).float().mean())
    opt = torch.optim.LBFGS([w], max_iter=100, line_search_fn="strong_wolfe")

    def f():
        opt.zero_grad()
        o = F.binary_cross_entropy_with_logits(z @ w[1:] + w[0], y.float(), weight=wt) + LAM * (w[1:] ** 2).sum()
        o.backward(); return o
    opt.step(f); return w.detach(), mu, sd


cfg, bench = load_paths_config(os.path.join(ROOT, "configs", "paths.json")), os.path.join(ROOT, "MMDG-Benchmark")
MEAN, STD = torch.tensor(CLIP_MEAN).view(3, 1, 1), torch.tensor(CLIP_STD).view(3, 1, 1)
OUT = os.path.join(ROOT, "outputs", "figures", "evidence_ours"); os.makedirs(OUT, exist_ok=True)
info = {}
for t in "WSPC":
    s = [d for d in DS if d != t]
    CFG = SEL[t]; BLK.clear(); BLK.update({"rgb": CFG[0], "depth": CFG[1], "ir": CFG[2]})
    Xs, Ys = [], []
    for d in s:
        Xd, yd = load_split(d, "train")
        Xs.append(feat(Xd, CFG)); Ys.append(torch.from_numpy(yd).to(dev))
    w, mu, sd = fit(torch.cat(Xs), torch.cat(Ys))
    te = MultiModalFAS(t, "test", cfg, bench)
    spoof = [i for i, (_, lab) in enumerate(te.rows) if int(lab) == 0]
    k = spoof[np.random.default_rng(0).integers(len(spoof))]; x, lab, _ = te[k]; assert int(lab) == 0
    P, b = {}, float(w[0])
    for m_i, m in enumerate(MODALITIES):
        sl = slice(m_i * 768, (m_i + 1) * 768)
        h = tokens(x[m][None].to(dev), m)                                   # [196, 768]
        wm = w[1:][sl] / sd[sl]
        P[m] = ((h - mu[sl]) * wm).sum(1) / 196
    g = float(((torch.cat([tokens(x[m][None].to(dev), m).mean(0) for m in MODALITIES]) - mu) / sd) @ w[1:] + w[0])
    tot = sum(float(P[m].sum()) for m in MODALITIES) + b
    print(f"{t}: test index {k} ({te.rows[k][0][0]}), score {g:.4f}, decomposition {tot:.4f}, |diff| {abs(g - tot):.2e}", flush=True)
    vmax = max(float(P[m].abs().max()) for m in MODALITIES)
    for m in MODALITIES:
        img = (x[m] * STD + MEAN).clamp(0, 1)
        Image.fromarray((img.permute(1, 2, 0).numpy() * 255).astype("uint8")).save(os.path.join(OUT, f"{t}_{m}_img.png"))
        mp = F.interpolate((P[m] / vmax).view(1, 1, 14, 14).cpu(), size=224, mode="bilinear", align_corners=False)[0, 0].numpy()
        gray = img.mean(0).numpy()[..., None].repeat(3, -1) * 0.55
        ov = gray.copy(); ov[..., 0] += 0.75 * np.clip(mp, 0, 1); ov[..., 2] += 0.75 * np.clip(-mp, 0, 1); ov[..., 1] += 0.15 * np.abs(mp)
        Image.fromarray((np.clip(ov, 0, 1) * 255).astype("uint8")).save(os.path.join(OUT, f"{t}_{m}_map.png"))
        print(f"   {m:5s} patches {float(P[m].sum()):+.3f}", flush=True)
    info[t] = {"g": g, "b": b, "P": {m: float(P[m].sum()) for m in MODALITIES}, "cfg": CFG}

NAME = {"rgb": "RGB", "depth": "D", "ir": "I"}
TASK = {"W": "CPS$\\rightarrow$W", "S": "CPW$\\rightarrow$S", "P": "CSW$\\rightarrow$P", "C": "PSW$\\rightarrow$C"}
L = ["% Generated by tools/evidence_ours.py. Exact per-patch evidence of the per-modality readout on one random spoof test image per sub-protocol.",
     "\\begin{figure*}[t]", "\\centering\\scriptsize\\setlength{\\tabcolsep}{1pt}\\renewcommand{\\arraystretch}{0.6}",
     "\\begin{tabular}{c" + "cc@{\\hspace{6pt}}" * 3 + "cc}",
     " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{\\textbf{{{TASK[t]}}} $({info[t]['cfg'][0]},{info[t]['cfg'][1]},{info[t]['cfg'][2]})$, $g={info[t]['g']:.2f}$, $b={info[t]['b']:.2f}$}}" for t in "WSPC") + " \\\\",
     " & " + " & ".join("Spoof & Evidence" for _ in "WSPC") + " \\\\"]
for m in MODALITIES:
    L.append(f"\\raisebox{{0.045\\textwidth}}{{\\rotatebox{{90}}{{{NAME[m]}}}}} & " + " & ".join(
        f"\\includegraphics[width=0.112\\textwidth]{{figs/evidence/{t}_{m}_img.png}} & \\includegraphics[width=0.112\\textwidth]{{figs/evidence/{t}_{m}_map.png}}" for t in "WSPC") + " \\\\")
    L.append(" & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{patches {info[t]['P'][m]:+.2f}}}" for t in "WSPC") + " \\\\[2pt]")
L += ["\\end{tabular}",
      "\\caption{Exact evidence of the per-modality readout on one spoof test image per sub-protocol, drawn at random (seed 0, not selected). Each column uses the blocks selected for that held-out target, shown in its header. "
      "Because the head is linear in the patch average, the score $g$ is exactly the sum of one term per patch and modality plus a bias $b$. The evidence maps show the patch terms "
      "(red: towards live, blue: towards spoof; one colour scale per image, shared by its three modalities). The terms are measured relative to the average source training image, "
      "whose score is collected in $b$.}",
      "\\label{fig:evidence}", "\\end{figure*}"]
open(os.path.join(ROOT, "outputs", "figures", "fig_evidence_ours.tex"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("wrote outputs/figures/fig_evidence_ours.tex", flush=True)
