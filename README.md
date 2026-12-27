# LaTRA: Layer-wise Text-Guided Readout and Adaptation for Generalized Multimodal Face Anti-Spoofing

LaTRA is a two-stage method for generalized multimodal (RGB, depth, infrared) face anti-spoofing on the MMDG benchmark
(CASIA-CeFA, PADISI-Face, CASIA-SURF, WMCA). It extends the frozen readout previously released here as LSTS.

**Stage 1: text-guided readout on frozen CLIP ViT-B/16**

1. For each modality, the average patch token is read at blocks 3, 6, 9 and 12.
2. For each modality, a live/spoof text score is computed from the final CLIP image embedding: its mean cosine similarity
   to five "live" descriptions minus that to five "spoof" descriptions (fixed prompts). The score is passed back to all
   four depths, where it is appended to the patch features.
3. One linear head per depth is fitted independently (class-balanced, L2-regularized logistic regression, full-batch
   L-BFGS, lambda = 1e-3 chosen by leave-one-source-out validation), and the four logits are averaged.

**Stage 2: encoder adaptation**

The Stage 1 heads initialize the fine-tuning of the CLIP image encoder with a shared rank-16 residual adapter. The heads
are refitted on the adapted features after each epoch, and source validation selects the final epoch.

A missing modality is handled by zeroing its standardized block, which removes exactly its term from the linear score.
Stage 1 trains 9,232 parameters and Stage 2 trains 86.23 M. Inference needs one pass of the image encoder per modality
(52.69 G MACs per RGB-D-IR triplet).

| Protocol (mean HTER %) | Frozen LaTRA (Stage 1) | Two-stage LaTRA |
|---|---|---|
| 1: complete modalities | 4.89 | 3.17 |
| 2: missing at test time (mean of D, I, D&I) | 10.04 | 6.76 |
| 2+: missing during training (five draws) | 7.45 ± 0.13 | 5.39 ± 0.28 |
| 3: two sources, CW->PS / PS->CW | 12.13 / 10.29 | 6.31 / 7.21 |

With the larger CLIP ViT-L/14 (blocks 6, 12, 18, 24), the Protocol 1 mean HTER of the frozen model is 3.56%.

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
   PADISI-Face from the preprocessed `.npz` files (see the docstring of `latra/data.py`).

For the backbone comparison only, put the ViT (`vit_base_patch16_224.orig_in21k_ft_in1k.bin`, timm) and DINO
(`dino_vitbase16_pretrain.pth`, official release) ViT-B/16 weights in `weights/`. CLIP ViT-L/14 is downloaded by the
`clip` package; SigLIP (`--backbone siglip`) additionally needs `pip install open_clip_torch timm transformers`.

## Available scripts

This repository contains the feature extraction, visualization, and plotting scripts. The classifier fitting and Stage 2
training code is not included.

- Frozen feature extraction for the multimodal and RGB-only datasets lives in
  [experiments](experiments). Use the scripts' help options for dataset and output settings.
- The [tools directory](tools) contains scripts for evidence visualization and for redrawing
  the manuscript's ablation and efficiency plots. The plotting scripts write PDFs to
  `outputs/figures/`.
- For MAC measurements, run `python experiments/inference_complexity.py latra`.
  To measure MMDG or MMDG++, set `MMDG_MODELS_DIR` to the directory containing the
  corresponding official model definitions.

## Citation

If you use this code, please cite the paper (citation details will be added on publication).

## Acknowledgments

This research was funded by the International Partnership Research Program (Program Riset Kemitraan Internasional)
2026 of the Directorate of Downstreaming and Partnership, Directorate General of Research and Development, under
contract No. 312/SPK/C.C4/PPK.DHK/IX/2026 with Universitas Pembangunan Nasional "Veteran" Yogyakarta. Computational
resources were provided by the National Research and Innovation Agency of Indonesia (BRIN).

## License

MIT, see [LICENSE](LICENSE).
