"""Exploratory Grad-CAM with model randomization and occlusion controls."""

from __future__ import annotations

import copy

import numpy as np
from PIL import Image

from pulmoai.cxr.images import Preprocessing, model_input


def grad_cam(model, layer_name: str, image, class_index: int) -> tuple[np.ndarray, np.ndarray]:
    import torch
    from torch.nn import functional as functional

    if model.training:
        raise ValueError("Grad-CAM requires a model in evaluation mode")
    activation = []

    def capture(module, inputs, output):
        activation.append(output)

    hook = model.get_submodule(layer_name).register_forward_hook(capture)
    try:
        with torch.enable_grad():
            logits = model(image.detach().requires_grad_(True))
            if (
                len(activation) != 1
                or activation[0].ndim != 4
                or logits.ndim != 2
                or logits.shape[0] != 1
                or not 0 <= class_index < logits.shape[1]
            ):
                raise ValueError("Choose one spatial layer and a valid class for one image")
            features = activation[0]
            gradients = torch.autograd.grad(logits[0, class_index], features)[0]
            heatmap = (gradients.mean(dim=(2, 3), keepdim=True) * features).sum(1, keepdim=True)
            heatmap = functional.interpolate(
                heatmap.relu(),
                size=image.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )[0, 0]
            heatmap = heatmap / heatmap.amax().clamp_min(torch.finfo(heatmap.dtype).eps)
            if not torch.isfinite(heatmap).all() or not torch.isfinite(logits).all():
                raise ValueError("Nonfinite prediction or attribution")
            return heatmap.detach().cpu().numpy(), logits.detach().cpu().numpy()
    finally:
        hook.remove()


def explain(
    model,
    layer: str,
    pixels: np.ndarray,
    spec: Preprocessing,
    class_index: int,
    device: str,
    seed: int,
    boxes: list | None = None,
) -> tuple:
    import torch

    prepared, (left, top, right, bottom) = model_input(pixels, spec)
    image = torch.from_numpy(prepared[None]).to(device)
    with torch.no_grad():
        baseline = model(image).cpu().numpy()
    heatmap, logits = grad_cam(model, layer, image, class_index)
    if not np.allclose(logits, baseline, rtol=1e-5, atol=1e-6):
        raise ValueError("Explanation changed the model prediction")
    randomized = copy.deepcopy(model).cpu()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        for module in randomized.modules():
            reset = getattr(module, "reset_parameters", None)
            if reset is not None:
                reset()
    control, _ = grad_cam(randomized.to(device).eval(), layer, image, class_index)
    cropped = heatmap[top:bottom, left:right]
    restored = np.asarray(
        Image.fromarray(cropped).resize(
            (pixels.shape[1], pixels.shape[0]), Image.Resampling.BILINEAR
        )
    )
    width = max(1, (right - left) // 8)
    height = max(1, (bottom - top) // 8)
    occlusions = []
    for position in ("salient", "low_attribution"):
        flat_index = cropped.argmax() if position == "salient" else cropped.argmin()
        y, x = np.unravel_index(flat_index, cropped.shape)
        x = int(np.clip(left + x - width // 2, left, right - width))
        y = int(np.clip(top + y - height // 2, top, bottom - height))
        occluded = image.clone()
        patch = occluded[:, :, y : y + height, x : x + width]
        patch[:] = image[:, :, top:bottom, left:right].mean(dim=(2, 3), keepdim=True)
        with torch.no_grad():
            delta = baseline[0, class_index] - model(occluded)[0, class_index].item()
        occlusions.append({"region": position, "logit_drop": float(delta)})
    a, b = cropped.ravel(), control[top:bottom, left:right].ravel()
    correlation = float(np.corrcoef(a, b)[0, 1]) if a.std() and b.std() else None
    report = {
        "layer": layer,
        "class_index": class_index,
        "raw_logit": float(baseline[0, class_index]),
        "randomized_weight_correlation": correlation,
        "randomization_seed": seed,
        "occlusion": occlusions,
        "flat_attribution": bool(np.ptp(restored) == 0),
        "localization": None,
    }
    if boxes:
        regions = np.zeros(pixels.shape, dtype=bool)
        for x1, y1, x2, y2 in boxes:
            if not (0 <= x1 < x2 <= pixels.shape[1] and 0 <= y1 < y2 <= pixels.shape[0]):
                raise ValueError("Reference boxes must lie inside the oriented input image")
            regions[y1:y2, x1:x2] = True
        peak = np.unravel_index(restored.argmax(), restored.shape)
        report["localization"] = {
            "peak_inside_box": bool(regions[peak]) if not report["flat_attribution"] else None,
            "attribution_fraction_inside": (
                float(restored[regions].sum() / restored.sum()) if restored.sum() else None
            ),
        }
    return restored, report
