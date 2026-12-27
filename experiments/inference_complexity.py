"""Measure per-triplet multiply-adds on the released inference graphs."""
import argparse
import json
import os
from pathlib import Path
import types
from unittest.mock import patch

import clip
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode
import torchvision

HERE = Path(__file__).resolve().parent
OFFICIAL = Path(os.environ.get("MMDG_MODELS_DIR", HERE.parent / "external/mmdg_plus_plus/models"))
DEPTHS = (3, 6, 9, 12)


class LaTRA(nn.Module):
    def __init__(self, visual):
        super().__init__()
        self.visual = visual.requires_grad_(False)
        self.heads = nn.ModuleList(nn.Linear(3 * 769, 1) for _ in DEPTHS)
        self.register_buffer("text_directions", F.normalize(torch.randn(3, 512), dim=-1))
        self.register_buffer("means", torch.zeros(4, 3 * 769))
        self.register_buffer("stds", torch.ones_like(self.means))

    def forward(self, images):
        # Same single-pass readout used in tools/complexity.py.
        v = self.visual
        features = {depth: [] for depth in DEPTHS}
        for index, image in enumerate(images):
            x = v.conv1(image).flatten(2).permute(0, 2, 1)
            x = v.ln_pre(torch.cat((v.class_embedding.expand(len(image), 1, -1), x), dim=1)
                         + v.positional_embedding)
            pooled = {}
            for depth, block in enumerate(v.transformer.resblocks, start=1):
                x = block(x.permute(1, 0, 2)).permute(1, 0, 2)
                if depth in DEPTHS:
                    pooled[depth] = x[:, 1:].mean(1)
            embedding = F.normalize(v.ln_post(x[:, 0]) @ v.proj, dim=-1)
            text = embedding @ self.text_directions[index, :, None]
            for depth in DEPTHS:
                features[depth].append(torch.cat((pooled[depth], text), dim=1))
        scores = [head((torch.cat(features[depth], dim=1) - mu) / sd)
                  for depth, head, mu, sd in zip(DEPTHS, self.heads, self.means, self.stds)]
        return torch.stack(scores, dim=0).mean(0)


class MonteCarloDropout(nn.Dropout):
    def forward(self, x):
        return F.dropout(x, self.p, training=True, inplace=self.inplace)


def official_classes(name):
    path = OFFICIAL / f"{name}.py"
    source = path.read_text()
    # Strip debug tracing, which only decorates MMDG++'s training forward.
    source = source.replace("import torchsnooper\n", "").replace("    @torchsnooper.snoop()\n", "")
    if name == "mmdg":
        source = source.replace("import timm\n", "")  # Imported but unused.
        source = source.replace("from baal.bayesian.dropout import Dropout as MCDropout\n", "")
        source = source.replace(".expand(B, 1, attn.shape[-1], attn.shape[-1]).cuda()",
                                ".expand(B, 1, attn.shape[-1], attn.shape[-1])")
    module = types.ModuleType(f"released_{name}")
    module.MCDropout = MonteCarloDropout
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


def clip_b16():
    # OpenAI CLIP ViT-B/16 shape. MACs depend on tensor dimensions, not learned values.
    return clip.model.CLIP(embed_dim=512, image_resolution=224, vision_layers=12,
                           vision_width=768, vision_patch_size=16, context_length=77,
                           vocab_size=49408, transformer_width=512, transformer_heads=8,
                           transformer_layers=12).float().eval()


def setup(name):
    if name == "vit":
        model = torchvision.models.vit_b_16(weights=None).eval()
        return model, lambda x: torch.stack([model(image) for image in x]), [model.conv_proj], None
    if name == "mmdg":
        cls = official_classes("mmdg").MMDG
        factory = torchvision.models.vit_b_16
        with patch.object(torchvision.models, "vit_b_16", side_effect=lambda **_: factory(weights=None)):
            model = cls().eval()
        return model, lambda x: model(*x)["out_all"], [model.conv_proj1, model.conv_proj2, model.conv_proj3], None
    if name == "mmdg_plus_plus":
        cls = official_classes(name).MMDG_PP
        with patch.object(clip, "load", side_effect=lambda *_, **__: (clip_b16(), None)):
            model = cls().eval()
        return model, lambda x: model.forward_test(*x)["out_all"], [model.model.visual.conv1], model.model.transformer
    clip_model = clip_b16()
    if name == "latra":
        model = LaTRA(clip_model.visual).eval()
        return model, model, [model.visual.conv1], None
    return clip_model, lambda x: torch.stack([clip_model.encode_image(image) for image in x]), [
        clip_model.visual.conv1
    ], clip_model.transformer


def measure(name):
    model, forward, stems, text = setup(name)
    hits = {"visual_stem": 0, "text_transformer": 0}

    def track(key):
        def increment(*_):
            hits[key] += 1
        return increment

    hooks = [stem.register_forward_hook(track("visual_stem")) for stem in stems]
    if text is not None:
        hooks.append(text.register_forward_hook(track("text_transformer")))
    x = torch.randn(3, 1, 3, 224, 224)
    # The math backend exposes the two attention matrix products to the counter.
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        with torch.no_grad(), sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as counter:
            result = forward(x)
    finally:
        for hook in hooks:
            hook.remove()
    assert hits == {"visual_stem": 3, "text_transformer": 0}, hits
    assert torch.isfinite(result).all()
    raw = counter.get_total_flops()
    assert raw > 100_000_000_000
    return {
        "model": name,
        "multiply_adds": raw // 2,
        "two_flop_count": raw,
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        **hits,
        "operator_two_flop_counts": {
            str(operator): count for operator, count in counter.get_flop_counts()["Global"].items()
        },
        "torch_version": str(torch.__version__),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("latra", "clip", "vit", "mmdg", "mmdg_plus_plus"))
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(args.threads)
    result = measure(args.model)
    out = HERE / "complexity_results"
    out.mkdir(exist_ok=True)
    path = out / f"{args.model}.json"
    with path.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
