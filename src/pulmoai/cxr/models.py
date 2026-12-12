"""Local model construction and shared loss for future CXR experiments."""

from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory

from pulmoai.cxr.data import CLASSES
from pulmoai.cxr.images import PREPROCESS_VERSION, Preprocessing
from pulmoai.tracking import sha256_file
from pulmoai.utils.io import write_json


def build_model(architecture: str):
    """Construct the requested network without fetching any weights."""
    from torch import nn
    from torchvision import models

    if architecture in ("densenet121", "xrv_densenet121"):
        model = models.densenet121(weights=None, num_classes=len(CLASSES))
        if architecture == "xrv_densenet121":
            model.features.conv0 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        return model, "features.norm5"
    if architecture == "convnext_tiny":
        return models.convnext_tiny(weights=None, num_classes=len(CLASSES)), "features.7"
    if architecture == "efficientnet_b0":
        return models.efficientnet_b0(weights=None, num_classes=len(CLASSES)), "features.8"
    raise ValueError("Unknown CXR model architecture")


def load_checkpoint(architecture: str, path: str | Path, expected_sha256: str, device: str):
    import torch

    if sha256_file(path) != expected_sha256:
        raise ValueError("CXR checkpoint checksum mismatch")
    model, layer = build_model(architecture)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return model.to(device).eval(), layer


def masked_bce(logits, targets, mask, positive_weights=None):
    """Mean BCE over eligible labels; an all-masked batch returns differentiable zero."""
    import torch
    from torch.nn import functional as functional

    if logits.shape != targets.shape or logits.shape != mask.shape or mask.dtype != torch.bool:
        raise ValueError("Mask, targets and logits must have identical shapes and boolean mask")
    safe_logits = torch.where(mask, logits, 0)
    safe_targets = torch.where(mask, targets, 0).to(logits.dtype)
    losses = functional.binary_cross_entropy_with_logits(
        safe_logits,
        safe_targets,
        pos_weight=positive_weights,
        reduction="none",
    )
    return torch.where(mask, losses, 0).sum() / mask.sum().clamp_min(1)


def export_model(
    architecture: str,
    checkpoint: str,
    digest: str,
    path: str,
    spec: Preprocessing,
) -> None:
    import torch
    from torch import nn

    channels = 3 if spec.normalization == "imagenet" else 1
    expected = 1 if architecture == "xrv_densenet121" else 3
    if channels != expected:
        raise ValueError("Preprocessing channels do not match the native model")
    model, layer = load_checkpoint(architecture, checkpoint, digest, "cpu")
    head = model.classifier
    final = head if isinstance(head, nn.Linear) else head[-1]

    class Scorer(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model
            self.embedding = None

        def forward(self, image):
            logits = self.model(image)
            return logits, self.embedding

    scorer = Scorer().eval()

    def capture(module, inputs):
        scorer.embedding = inputs[0]

    hook = final.register_forward_pre_hook(capture)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with TemporaryDirectory(dir=destination.parent) as work:
            temporary = Path(work) / "model.onnx"
            torch.onnx.export(
                scorer,
                torch.zeros(1, channels, spec.size, spec.size),
                str(temporary),
                input_names=["image"],
                output_names=["logits", "embedding"],
                opset_version=17,
                dynamo=False,
            )
            os.replace(temporary, destination)
    finally:
        hook.remove()
    write_json(
        destination.with_suffix(".bundle.json"),
        {
            "schema_version": 1,
            "preprocessing_version": PREPROCESS_VERSION,
            "classes": list(CLASSES),
            "members": [
                {
                    "path": destination.name,
                    "sha256": sha256_file(destination),
                    "preprocessing": {"size": spec.size, "normalization": spec.normalization},
                    "native_checkpoint_sha256": digest,
                    "architecture": architecture,
                    "grad_cam_layer": layer,
                }
            ],
        },
    )
