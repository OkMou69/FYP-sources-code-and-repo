"""Swin-Tiny + YOLOv8m integration for Ultralytics 8.4.178.

Keep this module beside the notebook/checkpoints when loading custom models.
Ultralytics portions are used under their upstream AGPL-3.0 license.
"""
from copy import deepcopy
from pathlib import Path
import json
import math
import torch
from torch import nn
from torchvision.models import swin_t, Swin_T_Weights
import ultralytics
from ultralytics import YOLO
from ultralytics.nn import tasks
from ultralytics.nn.tasks import DetectionModel
from ultralytics.models.yolo.detect.train import DetectionTrainer


class SwinPyramid(nn.Module):
    """NHWC Swin stages 2/3/4 -> normalized NCHW -> channel projections.

    Constructors never download weights: checkpoint loading and trainer model
    reconstruction must not unexpectedly re-download/reinitialize parameters.
    """
    def __init__(self, out_channels):
        super().__init__()
        network = swin_t(weights=None)
        self.features = network.features
        self.norms = nn.ModuleList(nn.LayerNorm(c) for c in (192, 384, 768))
        self.adapters = nn.ModuleList(
            nn.Conv2d(src, dst, 1, bias=False)
            for src, dst in zip((192, 384, 768), out_channels)
        )
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = (x - self.mean) / self.std  # YOLO supplies RGB floats in [0, 1]
        outputs = []
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i in (3, 5, 7):
                j = len(outputs)
                feature = self.norms[j](x).permute(0, 3, 1, 2).contiguous()
                outputs.append(self.adapters[j](feature))
        return outputs

    def load_imagenet(self):
        source = swin_t(weights=Swin_T_Weights.IMAGENET1K_V1)
        target = self.features.state_dict()
        compatible = {k: v for k, v in source.features.state_dict().items() if k in target}
        self.features.load_state_dict(compatible, strict=True)
        # The final-stage classification norm is reusable; earlier stage norms
        # and projection layers are new trainable parameters.
        self.norms[-1].load_state_dict(source.norm.state_dict())


class ReducedSwinPyramid(SwinPyramid):
    """Stage depths [2,2,2,2]; preserve the first regular/shifted pair of stage 3."""
    def __init__(self, out_channels):
        super().__init__(out_channels)
        self.features[5] = nn.Sequential(*list(self.features[5].children())[:2])


def register_modules():
    # Unknown modules use explicit constructor arguments in parse_model.
    # The immediately following Index rows declare the real channel counts.
    tasks.SwinPyramid = SwinPyramid
    tasks.ReducedSwinPyramid = ReducedSwinPyramid


register_modules()


def write_model_yaml(destination, reduced=False):
    import yaml
    from ultralytics.utils import ROOT
    source = yaml.safe_load((ROOT / "cfg/models/v8/yolov8.yaml").read_text())
    assert source["scales"]["m"] == [.67, .75, 768], "Unexpected YOLOv8m scaling"
    depth, width, max_channels = source["scales"]["m"]
    channels = [int(math.ceil(min(c, max_channels) * width / 8) * 8)
                for c in (256, 512, 1024)]
    remap = {4: 1, 6: 2, 9: 3}
    def route(index):
        if index < 0:
            return index
        return index - 6 if index >= 10 else remap[index]
    head = deepcopy(source["head"])
    for row in head:
        row[0] = [route(i) for i in row[0]] if isinstance(row[0], list) else route(row[0])
    # A single scale avoids model-name scale inference choosing nano.
    result = {
        "nc": 1, "scales": {"m": [depth, width, max_channels]},
        "backbone": [
            [-1, 1, "ReducedSwinPyramid" if reduced else "SwinPyramid", [channels]],
            [0, 1, "Index", [channels[0], 0]],
            [0, 1, "Index", [channels[1], 1]],
            [0, 1, "Index", [channels[2], 2]],
        ], "head": head,
    }
    Path(destination).write_text(yaml.safe_dump(result, sort_keys=False))
    return channels


def build_detector(kind, yaml_path, pretrained=True, seed=42):
    # Keep shared random class-output initialization identical across models and
    # avoid architecture construction changing the trainer's global RNG stream.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return _build_detector(kind, yaml_path, pretrained, seed)


def _build_detector(kind, yaml_path, pretrained=True, seed=42):
    """Build nc=1 models; share the same YOLOv8m neck/head initialization.

    Practical transfer learning comparison: baseline backbone has COCO weights,
    Swin backbone has ImageNet weights. This is NOT a pretraining-controlled
    causal experiment. Use pretrained=False for both for a scratch comparison.
    """
    assert ultralytics.__version__ == "8.4.178", ultralytics.__version__
    from ultralytics.utils import ROOT
    if kind == "baseline":
        cfg = __import__("yaml").safe_load((ROOT / "cfg/models/v8/yolov8.yaml").read_text())
        cfg["scales"] = {"m": cfg["scales"]["m"]}
        cfg["nc"] = 1
        detector = DetectionModel(cfg, ch=3, nc=1, verbose=False)
        if pretrained:
            detector.load(YOLO("yolov8m.pt").model)
        return detector
    if kind not in ("swin", "reduced"):
        raise ValueError(kind)
    register_modules()
    detector = DetectionModel(str(yaml_path), ch=3, nc=1, verbose=False)
    # Construct the identical nc=1 baseline to match head branch widths and
    # transfer common neck/head parameters, including random nc=1 class outputs.
    reference = build_detector("baseline", yaml_path, pretrained=pretrained, seed=seed)
    transferred = 0
    for new_index in range(4, len(detector.model)):
        dst, src = detector.model[new_index], reference.model[new_index + 6]
        # DetectionModel.load may rebuild class branches to preserve COCO widths.
        # Copy the entire common head module to preserve exact architecture.
        replacement = deepcopy(src)
        replacement.i = dst.i
        replacement.f = dst.f
        detector.model[new_index] = replacement
        transferred += sum(p.numel() for p in replacement.parameters())
    if pretrained:
        detector.model[0].load_imagenet()
    detector.stride = detector.model[-1].stride
    detector.initialization_note = {
        "pretrained": pretrained,
        "swin_backbone": "ImageNet1K_V1" if pretrained else "random",
        "baseline_backbone": "COCO yolov8m.pt" if pretrained else "random",
        "common_neck_head_parameters": transferred,
        "new_parameters": "Swin stage norms (except final) and channel adapters",
    }
    return detector


class ComparisonTrainer(DetectionTrainer):
    # Single GPU only. Module-level configuration is explicit and recorded.
    kind = "baseline"
    model_yaml = None
    initialize_pretrained = True

    def get_model(self, cfg=None, weights=None, verbose=True):
        if self.data["nc"] != 1 or self.data.get("channels", 3) != 3:
            raise ValueError("This comparison requires a single person class and RGB images")
        if weights is not None:
            # Preserve a loaded checkpoint, including custom modules and trained
            # classifier widths. Do not reinitialize it with pretrained weights.
            return self.set_model_names_for_load(deepcopy(weights).float())
        model = build_detector(self.kind, self.model_yaml, self.initialize_pretrained, seed=self.args.seed)
        return self.set_model_names_for_load(model)


def configure_trainer(kind, model_yaml, pretrained=True):
    ComparisonTrainer.kind = kind
    ComparisonTrainer.model_yaml = str(model_yaml)
    ComparisonTrainer.initialize_pretrained = pretrained
    return ComparisonTrainer
