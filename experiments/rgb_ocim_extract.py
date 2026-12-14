"""Extract frozen CLIP RGB features for OCIM, with one deterministic frame per recording."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import os
import re
import threading
import time

import clip
from clip.clip import _transform
from clip.model import VisionTransformer
import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
WORKSPACE = Path(os.environ.get("OCIM_DATA_ROOT", HERE.parent / "data/ocim"))
OUT = HERE / "ocim_results"
DEPTHS = (3, 6, 9, 12)
VIDEO_EXTENSIONS = {".avi", ".mov", ".mp4"}
LIVE_CLIP = (
    "a real human face", "a live person in front of the camera", "a genuine face with natural skin",
    "a three-dimensional face of a living person", "a bare face without any covering",
)
SPOOF_CLIP = (
    "a face printed on paper", "a face shown on a screen", "a person wearing a mask",
    "a fake face made of plastic or silicone", "a flat picture of a face held in front of the camera",
)
LOCAL = threading.local()


@dataclass(frozen=True)
class Recording:
    domain: str
    split: str
    subject: str
    key: str
    label: int
    path: Path
    protocol1: bool = False


def casia():
    base = WORKSPACE / "CASIA-FASD/casia-fasd"
    for split, subjects in (("train", 20), ("test", 30)):
        by_video = defaultdict(list)
        for p in (base / split).glob("*/*.png"):
            m = re.fullmatch(r"s(\d+)v(HR_[1-4]|[1-8])f(\d+)", p.stem)
            if m:
                by_video[m[1], m[2]].append((int(m[3]), p))
        assert len(by_video) == subjects * 12
        for (subject, code), frames in sorted(by_video.items()):
            frames.sort()
            # The canonical capture code identifies high-resolution bona fide HR_1,
            # which the local export placed under spoof.
            yield Recording("C", split, subject, f"s{subject}v{code}",
                            int(code in ("1", "2", "HR_1")), frames[len(frames) // 2][1])


def replay():
    for split in ("train", "test"):
        root = WORKSPACE / "Idiap" / f"replayattack-{split}.tar.gz" / split
        for folder in ("real", "attack"):
            for path in sorted((root / folder).rglob("*.mov")):
                subject = re.search(r"client(\d+)", path.stem)[1]
                yield Recording("I", split, subject, str(path.relative_to(root).with_suffix("")), int(folder == "real"), path)


def msu():
    root = WORKSPACE / "MSU-MFSD/MSU-MFSD-Publish.zip"
    split_of = {int(i): split for split in ("train", "test")
                for i in (root / f"{split}_sub_list.txt").read_text().split()}
    for kind in ("real", "attack"):
        for path in sorted((root / "scene01" / kind).iterdir()):
            if path.suffix.lower() in VIDEO_EXTENSIONS:
                subject = re.search(r"client(\d+)", path.stem)[1]
                if int(subject) in split_of:
                    yield Recording("M", split_of[int(subject)], subject, path.stem, int(kind == "real"), path)


def oulu():
    root = WORKSPACE / "OULU-NPU"
    for split in ("train", "dev", "test"):
        part = f"{split.title()}_files"
        lines = (root / "Protocols/Protocols/Protocol_1" / f"{split.title()}.txt").read_text().splitlines()
        p1 = {key: int(label) == 1 for label, key in (line.strip().split(",") for line in lines if line.strip())}
        found = set()
        for path in sorted((root / part / part).glob("*.avi")):
            _, _, subject, attack = path.stem.split("_")
            label = int(attack == "1")
            if path.stem in p1:
                assert label == p1[path.stem]
                found.add(path.stem)
            if split != "dev" or path.stem in p1:
                yield Recording("O", split, subject, path.stem, label, path, path.stem in p1)
        assert found == set(p1)


def manifest():
    rows = [*casia(), *replay(), *msu(), *oulu()]
    assert len({(r.domain, r.split, r.key) for r in rows}) == len(rows)
    for d in "CIMO":
        train = {r.subject for r in rows if r.domain == d and r.split == "train"}
        test = {r.subject for r in rows if r.domain == d and r.split == "test"}
        # CASIA's raw subject numbers restart at 1 for the independent test group.
        assert train and test and (d == "C" or train.isdisjoint(test))
    return rows


def crop_face(frame):
    if not hasattr(LOCAL, "detector"):
        LOCAL.detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        assert not LOCAL.detector.empty()
    h, w = frame.shape[:2]
    scale = min(1.0, 360 / max(h, w))
    small = cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    gray = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
    boxes = LOCAL.detector.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=4, minSize=(24, 24))
    if len(boxes):
        x, y, fw, fh = max(boxes, key=lambda b: b[2] * b[3])
        side = min(round(max(fw, fh) * 1.25 / scale), h, w)
        cx, cy = (x + fw / 2) / scale, (y + fh / 2) / scale
    else:
        side = min(h, w)
        cx, cy = w / 2, h / 2
    left = min(max(round(cx - side / 2), 0), w - side)
    top = min(max(round(cy - side / 2), 0), h - side)
    return frame[top:top + side, left:left + side], bool(len(boxes))


def image(recording, preprocess):
    if recording.domain == "C":
        with Image.open(recording.path) as result:
            return preprocess(result.convert("RGB")), "released_crop"
    cap = cv2.VideoCapture(str(recording.path))
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        assert total > 0, recording.path
        cap.set(cv2.CAP_PROP_POS_FRAMES, total // 2)
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok:
        raise RuntimeError(f"Unable to decode midpoint frame of {recording.path}")
    frame, found = crop_face(frame)
    return preprocess(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))), "detected" if found else "center_fallback"


@torch.inference_mode()
def visual_features(v, x, direction):
    z = v.conv1(x).flatten(2).permute(0, 2, 1)
    z = v.ln_pre(torch.cat((v.class_embedding.expand(len(x), 1, -1), z), dim=1) + v.positional_embedding)
    z = z.permute(1, 0, 2)
    blocks = []
    for depth, block in enumerate(v.transformer.resblocks, 1):
        z = block(z)
        if depth in DEPTHS:
            blocks.append(z[1:].mean(dim=0))
    projected = v.ln_post(z[0]) @ v.proj
    score = F.normalize(projected, dim=1) @ direction
    return torch.stack(blocks, dim=1), projected, score


@torch.inference_mode()
def prepare_text():
    model, _ = clip.load("ViT-B/16", device="cpu", jit=False)
    tokens = clip.tokenize([f"a photo of {p}." for p in (*LIVE_CLIP, *SPOOF_CLIP)])
    concepts = F.normalize(model.encode_text(tokens), dim=-1)
    direction = concepts[:len(LIVE_CLIP)].mean(0) - concepts[len(LIVE_CLIP):].mean(0)
    OUT.mkdir(exist_ok=True)
    np.save(OUT / "text_direction.npy", direction.numpy())


def cache_visual():
    checkpoint = Path.home() / ".cache/clip/ViT-B-16.pt"
    archive = torch.jit.load(str(checkpoint), map_location="cpu")
    weights = {name[len("visual."):]: tensor for name, tensor in archive.state_dict().items()
               if name.startswith("visual.")}
    output = OUT / "visual_state.pt"
    tmp = output.with_suffix(".tmp")
    torch.save(weights, tmp)
    tmp.replace(output)


def load_visual(device):
    # Use the same original OpenAI state, with only the vision parameters
    # resident during inference.
    cached = OUT / "visual_state.pt"
    if cached.is_file():
        state = torch.load(cached, map_location="cpu", weights_only=True, mmap=True)
    else:
        checkpoint = Path.home() / ".cache/clip/ViT-B-16.pt"
        archive = torch.jit.load(str(checkpoint), map_location="cpu")
        state = {name[len("visual."):]: tensor for name, tensor in archive.state_dict().items()
                 if name.startswith("visual.")}
        del archive
    weights = {name: tensor.to(device=device, dtype=torch.float32) for name, tensor in state.items()}
    with torch.device("meta"):
        model = VisionTransformer(input_resolution=224, patch_size=16, width=768,
                                  layers=12, heads=12, output_dim=512)
    model.load_state_dict(weights, assign=True)
    return model.eval()


def extract(rows, args):
    output_dir = args.out
    direction = torch.from_numpy(np.load(OUT / "text_direction.npy")).to(args.device)
    visual = load_visual(args.device)
    preprocess = _transform(224)
    new_shards = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for d in args.domains:
            output = output_dir / f"features_{d}.npz"
            if output.exists():
                continue
            subset = [r for r in rows if r.domain == d]
            shard_paths = []
            started = time.monotonic()
            for start in range(0, len(subset), 96):
                shard_path = output_dir / f"shard_{d}_{start:04d}.npz"
                shard_paths.append(shard_path)
                if shard_path.exists():
                    continue
                if args.max_shards and new_shards >= args.max_shards:
                    return
                records = subset[start:start+96]
                data = defaultdict(list)
                crops = []
                for i in range(0, len(records), args.batch_size):
                    batch = records[i:i+args.batch_size]
                    decoded = list(pool.map(lambda row: image(row, preprocess), batch))
                    x = torch.stack([img for img, _ in decoded]).to(args.device)
                    crops.extend(method for _, method in decoded)
                    features = visual_features(visual, x, direction)
                    if i == 0 and start == 0:
                        with torch.inference_mode():
                            torch.testing.assert_close(features[1][:2], visual(x[:2]), rtol=1e-4, atol=1e-4)
                    for name, tensor in zip(("patch", "embedding", "text"), features):
                        data[name].append(tensor.cpu().numpy())
                tmp = shard_path.with_suffix(".tmp.npz")
                np.savez(tmp, **{name: np.concatenate(values) for name, values in data.items()},
                         **{name: np.array([getattr(r, name) for r in records])
                            for name in ("split", "subject", "key", "label", "protocol1")},
                         crop=np.array(crops))
                tmp.replace(shard_path)
                new_shards += 1
                print(d, min(start+96, len(subset)), "/", len(subset),
                      f"elapsed {time.monotonic()-started:.0f}s", flush=True)
            columns = defaultdict(list)
            for shard in shard_paths:
                with np.load(shard) as f:
                    for k in f.files:
                        columns[k].append(f[k])
            merged = {k: np.concatenate(v) for k, v in columns.items()}
            assert merged["key"].tolist() == [r.key for r in subset]
            tmp = output.with_suffix(".tmp.npz")
            np.savez(tmp, **merged)
            tmp.replace(output)
            for shard in shard_paths:
                shard.unlink()
            print(d, "saved", output, Counter(merged["crop"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domains", default="CIMO")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--manifest-only", action="store_true")
    parser.add_argument("--prepare-text", action="store_true")
    parser.add_argument("--prepare-visual", action="store_true")
    parser.add_argument("--max-shards", type=int, default=0)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(args.threads)
    if args.prepare_text:
        prepare_text()
        return
    if args.prepare_visual:
        cache_visual()
        return
    rows = manifest()
    print(Counter((r.domain, r.split) for r in rows), flush=True)
    if not args.manifest_only:
        args.out.mkdir(parents=True, exist_ok=True)
        extract(rows, args)


if __name__ == "__main__":
    main()
