"""MMDG benchmark data: C (CASIA-CeFA), P (PADISI-Face), S (CASIA-SURF), W (WMCA).

Protocol list format (official MMDG-Benchmark/*.txt):
    C/S/W:  <rgb_path> <depth_path> <ir_path> <label>      label 1 = real, 0 = spoof
    P    :  <file.npz>\t<label>

Local folder layouts rarely match the official relative paths, so every dataset is configured in a JSON file
(configs/paths.json) with a `root` and an optional list of regex `remap` rules applied to each relative path.

WMCA can be read straight from the official preprocessed HDF5 release (`"format": "wmca_hdf5"`): each list path
WMCA-Image/R_CDIT/<video>/<modality>/NNNN.jpg maps to frame NNNN of <video>.hdf5, colour taken from
preprocessed-face-station_RGB (3x128x128) and depth / infrared from channels 1 / 2 of preprocessed-face-station_CDIT
(4x128x128 = grey, depth, infrared, thermal).  Frames not stored in a video (only 2 short videos, flagged in the
official protocol README) are replaced by the nearest stored frame.

PADISI-Face (`"format": "padisi_npz"`) comes as padisi_USC_FACE_MULTI_SPECTRAL_preprocessed/ID_<subject>_<code>_<cond>.npz,
each holding key "data" of shape (1, 22, 320, 256), float32 in [0, 1].  The list name <code>.npz is the 8-character
code in the file name.  Channels (identified by eye): 0-2 colour in BGR order, 3 NIR (RealSense), 4 depth (near = dark,
low contrast), 5 thermal, 6-21 further NIR/SWIR bands.  `channels` in the config picks rgb/depth/ir (default
[2,1,0] / [4] / [3]); `depth_norm: "stretch"` optionally min-max stretches depth over valid pixels and inverts it so
that near = bright as in C/S/W (off by default: the benchmark authors' choice is not documented).
"""
import glob
import json
import os
import random
import re

import numpy as np
import torch
from PIL import Image
from torch.utils.data import ConcatDataset, Dataset
import torchvision.transforms as T
import torchvision.transforms.functional as TF

from .templates import MODALITIES

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
DATASET_NAMES = {"C": "CASIA-CeFA", "P": "PADISI-Face", "S": "CASIA-SURF", "W": "WMCA"}


def load_paths_config(path):
    with open(path) as f:
        return json.load(f)


def read_list(list_file):
    rows = []
    with open(list_file) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            rows.append((parts[:-1], int(parts[-1])))
    return rows


class MultiModalFAS(Dataset):
    """One source/target dataset.  Returns (dict modality->tensor, label, domain_idx)."""

    def __init__(self, name, split, cfg, bench_dir, domain_idx=0, train=False, img_size=224, aug="flip", ir_feat="gray",
                 resize="bilinear"):
        self.resize = resize  # bilinear | bicubic | lanczos | pad (no upscaling: centre on a CLIP-mean canvas)
        self.name, self.domain_idx, self.train, self.aug, self.img_size = name, domain_idx, train, aug, img_size
        self.ir_feat = ir_feat  # "gray": IR replicated to 3 channels; "hog_plgf": (IR, HOG, PLGF) as in MMDG code
        dcfg = cfg[name]
        self.root = dcfg["root"]
        self.remap = [(re.compile(p), r) for p, r in dcfg.get("remap", [])]
        self.npz_keys = dcfg.get("npz_keys", {"rgb": "color", "depth": "depth", "ir": "ir"})
        self.format = dcfg.get("format", "images")
        if self.format == "wmca_hdf5":
            index = lambda root: {os.path.basename(f)[:-5]: f for f in glob.glob(os.path.join(root, "*", "*.hdf5"))}
            self.h5_cdit, self.h5_rgb = index(dcfg["cdit_root"]), index(dcfg["rgb_root"])
        if self.format == "padisi_npz":
            self.channels = dcfg.get("channels", {"rgb": [2, 1, 0], "depth": [4], "ir": [3]})
            self.depth_norm = dcfg.get("depth_norm", "raw")
            self.npz_index = {}
            for f in glob.glob(os.path.join(self.root, "**", "*.npz"), recursive=True):
                m = re.match(r"ID_[0-9a-f]+_([0-9a-z]{8})_", os.path.basename(f))
                if m:
                    self.npz_index[m.group(1) + ".npz"] = f
        self.rows = read_list(os.path.join(bench_dir, f"{name}-{split}.txt"))
        if dcfg.get("skip_bad_files", False):  # drop rows with a missing or 0-byte file (deviates from the benchmark!)
            ok = lambda f: os.path.isfile(f) and os.path.getsize(f) > 0
            n = len(self.rows)
            self.rows = [r for r in self.rows if all(ok(self.resolve(p)) for p in r[0])]
            if len(self.rows) < n:
                print(f"[{name}-{split}] skipped {n - len(self.rows)}/{n} rows with missing/empty files")
        interp = {"bilinear": T.InterpolationMode.BILINEAR, "bicubic": T.InterpolationMode.BICUBIC,
                  "lanczos": T.InterpolationMode.LANCZOS, "pad": T.InterpolationMode.BILINEAR}[resize]
        sizer = self._pad if resize == "pad" else T.Resize((img_size, img_size), interpolation=interp)
        self.tf = T.Compose([sizer, T.ToTensor(), T.Normalize(CLIP_MEAN, CLIP_STD)])
        self.post = T.Compose([T.ToTensor(), T.Normalize(CLIP_MEAN, CLIP_STD)])
        self.jitter = {"rgb": T.ColorJitter(0.4, 0.4, 0.4, 0.05), "depth": T.ColorJitter(0.3, 0.3),
                       "ir": T.ColorJitter(0.3, 0.3)}

    def _pad(self, im):
        """Downscale (aspect kept) only if larger than img_size; never upscale.  Centre on a CLIP-mean canvas so the
        border is ~0 after normalisation (not black, which would look like a missing modality)."""
        s, (w, h) = self.img_size, im.size
        if max(w, h) > s:
            r = s / max(w, h)
            w, h = max(1, round(w * r)), max(1, round(h * r))
            im = im.resize((w, h), Image.BILINEAR)
        canvas = Image.new("RGB", (s, s), tuple(int(round(255 * c)) for c in CLIP_MEAN))
        canvas.paste(im, ((s - w) // 2, (s - h) // 2))
        return canvas

    def _strong(self, imgs):
        """Strong train augmentation.  Geometry (crop, flip, rotation) is shared by all modalities so patches stay
        aligned across modalities (needed by the union token mask); photometry is drawn per modality."""
        s = self.img_size
        i, j, h, w = T.RandomResizedCrop.get_params(imgs[0], scale=(0.6, 1.0), ratio=(0.8, 1.25))
        flip, angle = random.random() < 0.5, random.uniform(-10, 10)
        out = {}
        for m, im in zip(MODALITIES, imgs):
            if im.size != imgs[0].size:
                im = im.resize(imgs[0].size, Image.BILINEAR)
            im = TF.resized_crop(im, i, j, h, w, [s, s])
            if flip:
                im = TF.hflip(im)
            im = TF.rotate(im, angle, interpolation=T.InterpolationMode.BILINEAR)
            if random.random() < 0.8:
                im = self.jitter[m](im)
            if random.random() < 0.2:
                im = TF.gaussian_blur(im, 5, random.uniform(0.1, 1.5))
            out[m] = self.post(im)
        return out

    def resolve(self, rel):
        if self.format == "padisi_npz":
            return self.npz_index.get(rel, os.path.join(self.root, rel))
        for pat, rep in self.remap:
            rel = pat.sub(rep, rel)
        return os.path.join(self.root, rel)

    def __len__(self):
        return len(self.rows)

    def _load_wmca(self, path):
        import h5py
        parts = path.split("/")
        video, frame = parts[-3], int(os.path.splitext(parts[-1])[0])
        def read(path):
            with h5py.File(path, "r") as f:
                if f"Frame_{frame}" not in f:  # short videos: nearest stored frame (frame numbers can be sparse)
                    nums = [int(k.split("_")[1]) for k in f.keys() if k.startswith("Frame_")]
                    return f[f"Frame_{min(nums, key=lambda n: (abs(n - frame), -n))}/array"][()]
                return f[f"Frame_{frame}/array"][()]
        rgb = read(self.h5_rgb[video]).transpose(1, 2, 0)
        cdit = read(self.h5_cdit[video])
        return [Image.fromarray(rgb), Image.fromarray(cdit[1]).convert("RGB"), Image.fromarray(cdit[2]).convert("RGB")]

    def _load_padisi(self, rel):
        data = np.load(self.resolve(rel), allow_pickle=False)["data"][0]  # (22, H, W) in [0, 1]
        imgs = []
        for m in MODALITIES:
            arr = data[self.channels[m]].astype(np.float32)
            if m == "depth" and self.depth_norm == "stretch":
                valid = arr > 0
                if valid.any():
                    lo, hi = np.percentile(arr[valid], [2, 98])
                    arr = np.where(valid, 1 - np.clip((arr - lo) / (hi - lo + 1e-8), 0, 1), 0)
            arr = (np.clip(arr, 0, 1) * 255).round().astype(np.uint8).transpose(1, 2, 0)
            imgs.append(Image.fromarray(arr if arr.shape[-1] == 3 else arr[..., 0]).convert("RGB"))
        return imgs

    def _load_images(self, paths):
        if self.format == "wmca_hdf5":
            return self._load_wmca(paths[0])
        if self.format == "padisi_npz":
            return self._load_padisi(paths[0])
        if len(paths) == 3:
            return [Image.open(self.resolve(p)).convert("RGB") for p in paths]
        # PADISI: one npz holding all modalities.
        data = np.load(self.resolve(paths[0]))
        imgs = []
        for m in MODALITIES:
            arr = data[self.npz_keys[m]]
            if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
                arr = arr.transpose(1, 2, 0)
            if arr.dtype != np.uint8:
                arr = arr.astype(np.float32)
                arr = (255 * (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)).astype(np.uint8)
            imgs.append(Image.fromarray(arr.squeeze()).convert("RGB"))
        return imgs

    def __getitem__(self, i):
        paths, label = self.rows[i]
        imgs = self._load_images(paths)
        if self.ir_feat == "hog_plgf":
            from .irfeat import ir_hog_plgf
            ir = np.asarray(imgs[2].convert("L").resize((self.img_size, self.img_size), Image.BILINEAR),
                            dtype=np.float32) / 255.0
            imgs[2] = Image.fromarray(ir_hog_plgf(ir))
        if self.train and self.aug == "strong":
            return self._strong(imgs), label, self.domain_idx
        if self.resize == "pad":  # pixel-align modalities at the smallest one's size (only downscales, never upscales)
            ref = min((im.size for im in imgs), key=lambda wh: wh[0] * wh[1])
            imgs = [im if im.size == ref else im.resize(ref, Image.BILINEAR) for im in imgs]
        out = {m: self.tf(im) for m, im in zip(MODALITIES, imgs)}
        if self.train and random.random() < 0.5:  # identical horizontal flip for all modalities
            out = {m: x.flip(-1) for m, x in out.items()}
        return out, label, self.domain_idx


def build_sources(names, cfg, bench_dir, split="train", aug="flip", ir_feat="gray", img_size=224, resize="bilinear"):
    """Concatenate source datasets; dataset k gets domain index k (its spoof ADP class is 1 + k)."""
    return ConcatDataset([MultiModalFAS(n, split, cfg, bench_dir, domain_idx=k, train=(split == "train"), aug=aug,
                                        ir_feat=ir_feat, img_size=img_size, resize=resize)
                          for k, n in enumerate(names)])


def adp_labels(label, domain):
    """ADP class: 0 for real faces (shared compact prompt), 1 + domain for spoof faces."""
    return torch.where(label == 1, torch.zeros_like(domain), domain + 1)


def apply_missing(inputs, missing):
    """Missing modality = all pixel values set to zero (paper Sec. V-A).
    missing: tuple (whole batch) or dict modality -> [B] bool (per sample)."""
    if isinstance(missing, dict):
        return {m: (x * (~missing[m]).view(-1, 1, 1, 1).to(x.dtype) if m in missing else x)
                for m, x in inputs.items()}
    return {m: (torch.zeros_like(x) if m in missing else x) for m, x in inputs.items()}
