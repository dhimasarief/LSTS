"""Extract frozen features for the CPSW readout comparisons."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from latra.data import CLIP_MEAN, CLIP_STD, MultiModalFAS, load_paths_config

DEPTHS = (3, 6, 9, 12)
MODS = ("rgb", "depth", "ir")
NOUN = {"rgb": "a photo", "depth": "a depth map", "ir": "an infrared image"}
LIVE = ("a real human face", "a live person in front of the camera", "a genuine face with natural skin", "a three-dimensional face of a living person", "a bare face without any covering")
SPOOF = ("a face printed on paper", "a face shown on a screen", "a person wearing a mask", "a fake face made of plastic or silicone", "a flat picture of a face held in front of the camera")


def clip_features(model, x):
    visual = model.visual
    tokens = visual.conv1(x).flatten(2).transpose(1, 2)
    cls = visual.class_embedding.expand(len(x), 1, -1)
    tokens = visual.ln_pre(torch.cat((cls, tokens), dim=1) + visual.positional_embedding)
    patch, classes = {}, {}
    for depth, block in enumerate(visual.transformer.resblocks, 1):
        tokens = block(tokens.transpose(0, 1)).transpose(0, 1)
        patch[depth] = tokens[:, 1:].mean(1)
        if depth in DEPTHS:
            classes[depth] = tokens[:, 0]
    embedding = visual.ln_post(tokens[:, 0]) @ visual.proj
    return {"patch": patch, "cls": classes, "embedding": {12: embedding}}


def dino_features(model, x):
    x = model._pos_embed(model.patch_embed(x))
    x = model.norm_pre(x)
    patch = {}
    for depth, block in enumerate(model.blocks, 1):
        x = block(x)
        if depth in DEPTHS:
            patch[depth] = x[:, model.num_prefix_tokens:].mean(1)
    return {"patch": patch}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backbone", choices=("clip", "dinov2"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    if args.backbone == "clip":
        import clip

        model = clip.load("ViT-B/16", device="cuda", jit=False)[0].float().eval()
        extract = clip_features
        mean, std = CLIP_MEAN, CLIP_STD
    else:
        import timm

        checkpoint = args.output / "dinov2_vitb14_pretrain.pth"
        overlay = {"file": str(checkpoint)} if checkpoint.is_file() else None
        model = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True,
                                  img_size=224, pretrained_cfg_overlay=overlay)
        model = model.cuda().eval()
        extract = dino_features
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

    def channels(values):
        return torch.tensor(values, device="cuda").reshape(1, 3, 1, 1)

    scale = channels(CLIP_STD) / channels(std)
    shift = (channels(CLIP_MEAN) - channels(mean)) / channels(std)
    config = load_paths_config(ROOT / "configs/paths.json")
    args.output.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        if args.backbone == "clip":
            directions = []
            for modality in MODS:
                prototypes = []
                for prompts in (LIVE, SPOOF):
                    tokens = clip.tokenize([f"{NOUN[modality]} of {p}." for p in prompts]).cuda()
                    encoded = F.normalize(model.encode_text(tokens), dim=-1)
                    prototypes.append(F.normalize(encoded.mean(0), dim=0))
                directions.append(prototypes[0] - prototypes[1])
            np.save(args.output / "clip_directions.npy", torch.stack(directions).cpu().numpy())
        for split in ("train", "test"):
            for domain in "CPSW":
                path = args.output / f"{args.backbone}_{domain}_{split}.pt"
                if path.exists():
                    continue
                dataset = MultiModalFAS(domain, split, config, ROOT / "MMDG-Benchmark")
                loader = DataLoader(dataset, batch_size=64, num_workers=6, pin_memory=True)
                cached, labels = {}, []
                for index, (inputs, y, _) in enumerate(loader, 1):
                    labels.append(y)
                    batch = torch.cat([inputs[m] for m in MODS]).cuda(non_blocking=True)
                    for kind, depths in extract(model, batch * scale + shift).items():
                        for depth, features in depths.items():
                            grouped = torch.stack(features.chunk(3), dim=1).flatten(1)
                            cached.setdefault((kind, depth), []).append(grouped.half().cpu())
                    if index % 50 == 0:
                        print(f"{domain} {split}: {index}/{len(loader)} batches", flush=True)
                torch.save(({k: torch.cat(v) for k, v in cached.items()}, torch.cat(labels)), path.with_suffix(".tmp"))
                path.with_suffix(".tmp").replace(path)
                print(f"{path}: {len(dataset)} triplets", flush=True)


if __name__ == "__main__":
    main()
