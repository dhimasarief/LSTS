"""Exact evidence maps of LaTRA (paper figure analogous to MMDG++ Fig. 8).

The method of tools/layer_hter.py --zs (lambda 1e-3): per layer l in 3, 6, 9, 12 and modality m the average of the 196 patch
tokens after block l, plus the zero-shot live - spoof text score c_m; standardized; one class-balanced L2 logistic head per
layer; the four scores averaged.  Because each head is linear in the patch AVERAGE, the final score splits exactly into
  g = sum_m sum_i  P[m, i]  +  sum_m  T[m]  +  b,
  P[m, i] = 1/4 sum_l (1/196) w_{l,m}^T (h_{l,m,i} - mu_{l,m}) / sd_{l,m}     (patch i of modality m)
  T[m]    = 1/4 sum_l w_{l,m,text} (c_m - mu) / sd                            (text-score term)
  b       = 1/4 sum_l b_l
(the check |g - sum| is printed).  For every sub-protocol, one spoof image of the target TEST split is drawn at random
(seed 0, not hand-picked; visualization only, nothing is selected).  Writes paper/figures/evidence/*.png and
paper/figures/fig7_evidence.tex.  Red = pushes towards live, blue = towards spoof; one colour scale per sample (all
modalities), so the three maps of a sample are comparable.
"""
import os, sys
import clip, numpy as np, torch, torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from latra.data import CLIP_MEAN, CLIP_STD, MultiModalFAS, load_paths_config
from latra.templates import MODALITIES

dev, LAYERS, DS, LAM = "cuda", (3, 6, 9, 12), "CPSW", 1e-3
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 0                      # smoke test: images per train split
torch.manual_seed(0)
NOUN = {"rgb": "a photo", "depth": "a depth map", "ir": "an infrared image"}           # as tools/layer_hter.py
LIVE = ("a real human face", "a live person in front of the camera", "a genuine face with natural skin", "a three-dimensional face of a living person", "a bare face without any covering")
SPOOF = ("a face printed on paper", "a face shown on a screen", "a person wearing a mask", "a fake face made of plastic or silicone", "a flat picture of a face held in front of the camera")
cm = clip.load("ViT-B/16", device="cpu", jit=False)[0].float().to(dev).eval(); v = cm.visual
with torch.no_grad():
    enc = lambda m, ps: F.normalize(cm.encode_text(clip.tokenize([f"{NOUN[m]} of {p}." for p in ps]).to(dev)), dim=-1)
    TXT = {m: enc(m, LIVE).mean(0) - enc(m, SPOOF).mean(0) for m in MODALITIES}


@torch.no_grad()
def forward(x, m):
    """-> {layer: patch tokens [B, 196, 768]}, text score [B]"""
    t = v.conv1(x).flatten(2).permute(0, 2, 1)
    t = v.ln_pre(torch.cat([v.class_embedding.expand(len(x), 1, -1), t], 1) + v.positional_embedding); toks = {}
    for l, b in enumerate(v.transformer.resblocks, 1):
        t = b(t.permute(1, 0, 2)).permute(1, 0, 2)
        if l in LAYERS: toks[l] = t[:, 1:]
    out = v.ln_post(t[:, 0]) @ v.proj
    return toks, (out / out.norm(dim=-1, keepdim=True)) @ TXT[m]


cfg, bench = load_paths_config(os.path.join(ROOT, "configs", "paths.json")), os.path.join(ROOT, "MMDG-Benchmark")
X, Y = {}, {}
for d in DS:
    ds = MultiModalFAS(d, "train", cfg, bench)
    if LIMIT: ds = torch.utils.data.Subset(ds, np.random.default_rng(0).permutation(len(ds))[:LIMIT].tolist())
    ft, ys = {l: [] for l in LAYERS}, []
    for x, y, _ in DataLoader(ds, 64, num_workers=7):
        ys.append(y); R = {m: forward(x[m].to(dev), m) for m in MODALITIES}
        for l in LAYERS: ft[l].append(torch.cat([torch.cat([R[m][0][l].mean(1), R[m][1][:, None]], 1) for m in MODALITIES], 1).half().cpu())
    X[d], Y[d] = {l: torch.cat(ft[l]).float() for l in LAYERS}, torch.cat(ys)
    print(f"{d}: {len(Y[d])} train images", flush=True)


def fit(tr, y):
    """tools/layer_hter.py probe(): returns w [D+1], mu, sd"""
    mu, sd = tr.mean(0), tr.std(0) + 1e-6; z = (tr - mu) / sd
    w = torch.zeros(tr.shape[1] + 1, device=dev, requires_grad=True)
    wt = torch.where(y == 1, 0.5 / (y == 1).float().mean(), 0.5 / (y == 0).float().mean())
    opt = torch.optim.LBFGS([w], max_iter=100, line_search_fn="strong_wolfe")
    def f():
        opt.zero_grad(); o = F.binary_cross_entropy_with_logits(z @ w[1:] + w[0], y.float(), weight=wt) + LAM * (w[1:] ** 2).sum(); o.backward(); return o
    opt.step(f); return w.detach(), mu, sd


MEAN, STD = torch.tensor(CLIP_MEAN).view(3, 1, 1), torch.tensor(CLIP_STD).view(3, 1, 1)
OUT = os.path.join(ROOT, "outputs", "figures", "evidence"); os.makedirs(OUT, exist_ok=True)
TASK = {"W": "CPS$\\rightarrow$W", "S": "CPW$\\rightarrow$S", "P": "CSW$\\rightarrow$P", "C": "PSW$\\rightarrow$C"}
info = {}
for t in "WSPC":
    s = [d for d in DS if d != t]; y = torch.cat([Y[d] for d in s]).to(dev)
    H = {l: fit(torch.cat([X[d][l] for d in s]).to(dev), y) for l in LAYERS}
    te = MultiModalFAS(t, "test", cfg, bench); spoof = [i for i, (_, lab) in enumerate(te.rows) if int(lab) == 0]
    k = spoof[np.random.default_rng(0).integers(len(spoof))]; x, lab, _ = te[k]; assert int(lab) == 0
    P, T, b, g = {}, {}, 0.0, 0.0
    for m_i, m in enumerate(MODALITIES):
        toks, c = forward(x[m][None].to(dev), m); P[m] = torch.zeros(196, device=dev); T[m] = 0.0
        for l in LAYERS:
            w, mu, sd = H[l]; sl = slice(m_i * 769, (m_i + 1) * 769); wm = w[1:][sl] / sd[sl]
            P[m] += (((toks[l][0] - mu[sl][:768]) * wm[:768]).sum(1) / 196) / len(LAYERS)
            T[m] += float(wm[768] * (c[0] - mu[sl][768])) / len(LAYERS)
    for l in LAYERS:
        w, mu, sd = H[l]; b += float(w[0]) / len(LAYERS)
        f = torch.cat([torch.cat([forward(x[m][None].to(dev), m)[0][l].mean(1), forward(x[m][None].to(dev), m)[1][:, None]], 1) for m in MODALITIES], 1)
        g += float(((f - mu) / sd) @ w[1:] + w[0]) / len(LAYERS)
    tot = sum(float(P[m].sum()) + T[m] for m in MODALITIES) + b
    print(f"{t}: test index {k} ({te.rows[k][0][0]}), score {g:.4f}, decomposition {tot:.4f}, |diff| {abs(g - tot):.2e}", flush=True)
    vmax = max(float(P[m].abs().max()) for m in MODALITIES)
    for m in MODALITIES:
        img = (x[m] * STD + MEAN).clamp(0, 1); Image.fromarray((img.permute(1, 2, 0).numpy() * 255).astype("uint8")).save(os.path.join(OUT, f"{t}_{m}_img.png"))
        mp = F.interpolate((P[m] / vmax).view(1, 1, 14, 14).cpu(), size=224, mode="bilinear", align_corners=False)[0, 0].numpy()
        gray = img.mean(0).numpy()[..., None].repeat(3, -1) * 0.55
        ov = gray.copy(); ov[..., 0] += 0.75 * np.clip(mp, 0, 1); ov[..., 2] += 0.75 * np.clip(-mp, 0, 1); ov[..., 1] += 0.15 * np.abs(mp)
        Image.fromarray((np.clip(ov, 0, 1) * 255).astype("uint8")).save(os.path.join(OUT, f"{t}_{m}_map.png"))
        print(f"   {m:5s} patches {float(P[m].sum()):+.3f}  text {T[m]:+.3f}", flush=True)
    info[t] = {"g": g, "b": b, "P": {m: float(P[m].sum()) for m in MODALITIES}, "T": T}

# ---- LaTeX figure
NAME = {"rgb": "RGB", "depth": "D", "ir": "I"}
L = ["% Generated by tools/evidence_maps.py (runs/tool-<job>.out).  Exact per-patch evidence of LaTRA on one random spoof test image per sub-protocol.",
     "\\begin{figure*}[!t]", "\\centering\\scriptsize\\setlength{\\tabcolsep}{1pt}\\renewcommand{\\arraystretch}{0.6}",
     "\\begin{tabular}{c" + "cc@{\\hspace{6pt}}" * 3 + "cc}",
     " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{\\textbf{{{TASK[t]}}} ($g={info[t]['g']:.2f}$, $b={info[t]['b']:.2f}$)}}" for t in "WSPC") + " \\\\",
     " & " + " & ".join("Spoof & Evidence" for _ in "WSPC") + " \\\\"]
for m in MODALITIES:
    L.append(f"\\raisebox{{0.045\\textwidth}}{{\\rotatebox{{90}}{{{NAME[m]}}}}} & " + " & ".join(
        f"\\includegraphics[width=0.112\\textwidth]{{figures/evidence/{t}_{m}_img.png}} & \\includegraphics[width=0.112\\textwidth]{{figures/evidence/{t}_{m}_map.png}}" for t in "WSPC") + " \\\\")
    L.append(" & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{patches {info[t]['P'][m]:+.2f}, text {info[t]['T'][m]:+.2f}}}" for t in "WSPC") + " \\\\[2pt]")
L += ["\\end{tabular}",
      "\\caption{Exact evidence of \\method{} on one spoof test image per sub-protocol, drawn at random (seed 0, not selected). Because every head is linear in the patch average, "
      "the score $g$ of an image is exactly the sum of one term per patch and modality, one text-score term per modality and a bias $b$. The evidence maps show the patch terms "
      "(red: towards live, blue: towards spoof; one colour scale per image, shared by its three modalities). Each term is measured relative to the average source training image, "
      "whose score is collected in $b$. Below each modality are the sums of its patch terms and its text-score term.}",
      "\\label{fig:evidence}", "\\end{figure*}"]
open(os.path.join(ROOT, "outputs", "figures", "fig7_evidence.tex"), "w").write("\n".join(L) + "\n")
print("wrote paper/figures/fig7_evidence.tex", flush=True)
