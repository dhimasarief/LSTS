# LSTS: A Frozen Multi-Depth Vision-Language Readout with Live/Spoof Text Scores for Generalized Multimodal Face Anti-Spoofing

LSTS is a deliberately simple model for generalized multimodal (RGB, depth, infrared) face anti-spoofing on the MMDG
benchmark (CASIA-CeFA, PADISI-Face, CASIA-SURF, WMCA):

1. A **frozen CLIP ViT-B/16** image encoder, shared by the three modalities.
2. For each modality, the **average patch token at blocks 3, 6, 9 and 12**.
3. For each modality, **one zero-shot text score**: the cosine similarity of the CLIP image embedding to five "live"
   descriptions minus that to five "spoof" descriptions (fixed prompts, computed once).
4. **One linear head per block** (class-balanced, L2-regularized logistic regression, full-batch L-BFGS,
   lambda = 1e-3 chosen by leave-one-source-out validation), and the four scores are averaged.

A missing modality is handled by zeroing its standardized block, which removes exactly its term from the linear
score. The model has 9,232 trainable parameters and needs one pass of the frozen image encoder per modality
(52.69 G MACs per RGB-D-IR triplet).

| Protocol (mean HTER %) | LSTS |
|---|---|
| 1: complete modalities | 4.89 |
| 2: missing at test time (mean of D, I, D&I) | 10.04 |
| 2+: missing during training (five draws) | 7.45 ± 0.13 |
| 3: two sources, CW->PS / PS->CW | 12.13 / 10.29 |

With the larger CLIP ViT-L/14 (blocks 6, 12, 18, 24), the Protocol 1 mean HTER is 3.56%.

## Installation

```bash
pip install -r requirements.txt
```

Developed with Python 3.12, PyTorch 2.5 (CUDA 11.8 / 12.1) on NVIDIA V100 and A100 GPUs.

## Data

1. Obtain the four datasets from their owners (CASIA-CeFA, PADISI-Face, CASIA-SURF, WMCA); we cannot redistribute them.
2. Get the official MMDG protocol lists (`C/P/S/W-train.txt`, `-val.txt`, `-test.txt`) from the MMDG++ authors
   (https://github.com/lxbuaa/mmdg_plus_plus) and place them in `MMDG-Benchmark/`.
3. Copy `configs/paths.example.json` to `configs/paths.json` and set the dataset roots. `remap` rules rewrite the
   relative paths of the lists to your folder layout; WMCA is read from the official preprocessed HDF5 files and
   PADISI-Face from the preprocessed `.npz` files (see the docstring of `lsts/data.py`).

For the backbone comparison only, put the ViT (`vit_base_patch16_224.orig_in21k_ft_in1k.bin`, timm) and DINO
(`dino_vitbase16_pretrain.pth`, official release) ViT-B/16 weights in `weights/`. CLIP ViT-L/14 is downloaded by the
`clip` package; SigLIP (`--backbone siglip`) additionally needs `pip install open_clip_torch timm transformers`.

## Reproducing the paper

```bash
bash scripts/run_all.sh
```

runs the original GPU experiment suite and writes logs to `outputs/logs/`; each command is annotated with the table or figure it
produces. The main results come from

```bash
python tools/layer_hter.py --zs           # source-only LOSO validation, Protocols 1, 2 and 2+
python tools/layer_hter.py --zs --p3      # Protocol 3
```

Training is deterministic (convex objective, full-batch L-BFGS, no sampling, no augmentation). HTER is computed at
the equal-error threshold of each test set, following SSDG; AUC is threshold-free. No design choice uses the target
test sets: the layers are fixed by citation, the prompts were written before the experiments, and the use of text
and lambda were chosen by leave-one-source-out validation on the source datasets.

## Revision experiments

Run these commands from the repository root. Prepare the four datasets and protocol lists first.

```bash
python tools/layer_hter.py --cache-only
python experiments/evaluation_protocol.py
for seed in 0 1 2 3 4; do python experiments/evaluation_protocol.py --seed "$seed"; done
python experiments/summarize_evaluation.py
python experiments/decompose.py
python experiments/matched_control.py
python experiments/depth_analysis.py
python experiments/run_ablations.py cached
python experiments/extract_ablations.py clip experiments/ablation_runs
python experiments/run_ablations.py clip
python experiments/extract_ablations.py dinov2 experiments/ablation_runs
python experiments/run_ablations.py dinov2
python tools/layer_hter.py --zs --textctl
python tools/layer_hter.py --padisi-auc
python tools/layer_hter.py --zs --boot 1000 --boot_group subject
python tools/plot_ablations.py
python tools/plot_efficiency.py
```

The cache command writes frozen patch features and text scores to `outputs/`. The numerical decomposition
compares regenerated results with the two original rounded no-text rows in `experiments/reference_no_text.txt`.
Small numerical differences may occur across hardware and library versions. The plot scripts redraw the
published panels from the values used in the manuscript. DINOv2 extraction needs `timm` and either a
local `dinov2_vitb14_pretrain.pth` in the extraction output directory or access to the pretrained model.

For MAC measurements, run `python experiments/inference_complexity.py lsts` (or `clip`, `vit`, `mmdg`,
`mmdg_plus_plus`). For MMDG and MMDG++, set `MMDG_MODELS_DIR` to the directory containing the official
`mmdg.py` and `mmdg_plus_plus.py` model definitions from the MMDG++ repository.

For the supplementary RGB-only experiments, set `OCIM_DATA_ROOT` to the directory containing the
CASIA-FASD, Replay-Attack, MSU-MFSD, and OULU-NPU dataset folders. See
`python experiments/rgb_ocim_extract.py --help` for extraction options. Use the default output
directory when running `python experiments/rgb_ocim_evaluate.py`.

## Repository layout

```
lsts/data.py         MMDG data loader (CASIA-CeFA, PADISI-Face, CASIA-SURF, WMCA)
lsts/metrics.py      HTER / AUC
tools/layer_hter.py  feature extraction, text scores, heads, all protocols, ablations, bootstrap, figure data
tools/backbone_heads.py  ViT / DINO / CLIP / CLIP ViT-L/14 / SigLIP backbones with the same heads (+ text for CLIP, SigLIP)
tools/finetune_analysis.py  frozen readout vs. full fine-tuning and LP-FT of the same encoder, feature drift (CKA)
tools/complexity.py  FLOPs, parameters, speed
tools/evidence_maps.py   exact per-patch evidence maps
tools/evidence_stats.py  the same decomposition averaged over all test images by class, modality and region
tools/make_figs.py   PGFPlots figures from the logs
```

## Citation

If you use this code, please cite the paper (citation details will be added on publication).

## Acknowledgments

This research was funded by the International Partnership Research Program (Program Riset Kemitraan Internasional)
2026 of the Directorate of Downstreaming and Partnership, Directorate General of Research and Development, under
contract No. 312/SPK/C.C4/PPK.DHK/IX/2026 with Universitas Pembangunan Nasional "Veteran" Yogyakarta. Computational
resources were provided by the National Research and Innovation Agency of Indonesia (BRIN).

## License

MIT, see [LICENSE](LICENSE).
