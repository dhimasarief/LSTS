#!/bin/bash
# Reproduce the experiments of the paper (one GPU).  Run from the repository root.
set -euo pipefail
mkdir -p outputs/logs
python -u tools/layer_hter.py --zs              | tee outputs/logs/zs.log          # LOSO validation, Protocols 1, 2, 2+ (Tables II-IV)
python -u tools/layer_hter.py --zs --p3         | tee outputs/logs/p3.log          # Protocol 3 (Table V)
python -u tools/layer_hter.py --zs --nprompts   | tee outputs/logs/nprompts.log    # number of prompts (Table VII)
python -u tools/layer_hter.py --zs --boot 1000  | tee outputs/logs/boot.log        # paired bootstrap of the text gain
python -u tools/layer_hter.py --zs --nprompts --extra | tee outputs/logs/extra.log  # zero-shot CLIP alone, text per modality, LOSO of every ablation row (Table VI)
python -u tools/layer_hter.py --zs --textoff    | tee outputs/logs/textoff.log     # text score switched off at test time
python -u tools/layer_hter.py --zs --prompts generic       | tee outputs/logs/generic.log     # generic prompts (no attack type named)
python -u tools/layer_hter.py --zs --p3 --prompts generic  | tee outputs/logs/generic_p3.log
python -u tools/layer_hter.py                   | tee outputs/logs/layers.log      # single depths vs. four heads (Table VI)
python -u tools/layer_hter.py --map4 --mapctl --p2 --p2plus | tee outputs/logs/mapctl.log   # text as a spatial map + controls
python -u tools/layer_hter.py --wpool           | tee outputs/logs/wpool.log       # text as pooling weights + controls
python -u tools/layer_hter.py --zs --figdata    | tee outputs/logs/figdata.log     # lambda sweep, per-depth heads, modality share
LAM=1e-3 python tools/make_figs.py outputs/logs/figdata.log                         # PGFPlots figures
for b in clip vit dino clip-l14 siglip; do python -u tools/backbone_heads.py --backbone $b | tee outputs/logs/bb_$b.log; done   # Table IX
python -u tools/complexity.py                   | tee outputs/logs/complexity.log  # Table VIII
python -u tools/evidence_maps.py                | tee outputs/logs/evidence.log    # Fig. 5
python -u tools/evidence_stats.py               | tee outputs/logs/evidence_stats.log   # evidence over all test images
python -u tools/finetune_analysis.py            | tee outputs/logs/finetune.log    # Table X, without text (several GPU hours)
python -u tools/finetune_analysis.py --text --variants lpft | tee outputs/logs/finetune_text.log   # Table X, with text
