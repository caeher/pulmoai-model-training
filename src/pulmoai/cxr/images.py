"""Validated image loading and reproducible model input preparation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

PREPROCESS_VERSION = 1


@dataclass(frozen=True)
class Preprocessing:
    size: int = 224
    normalization: str = "imagenet"

    def __post_init__(self):
        if type(self.size) is not int or self.size not in (224, 384, 512):
            raise ValueError("Image size must be 224, 384 or 512")
        if self.normalization not in ("imagenet", "xrv", "unit"):
            raise ValueError("Unknown image normalization")


def load_image(path: str | Path, view: str) -> np.ndarray:
    if view not in ("AP", "PA"):
        raise ValueError("An explicit AP or PA view is required")
    path = Path(path)
    if path.suffix.lower() in (".dcm", ".dicom"):
        from pydicom import dcmread
        from pydicom.pixels import apply_modality_lut, apply_voi_lut

        data = dcmread(path)
        photometric = data.get("PhotometricInterpretation")
        if (
            data.get("Modality") not in ("CR", "DX")
            or int(data.get("NumberOfFrames", 1)) != 1
            or photometric not in ("MONOCHROME1", "MONOCHROME2")
            or data.get("PresentationLUTSequence")
            or data.get("PresentationLUTShape", "IDENTITY") not in ("IDENTITY", "INVERSE")
        ):
            raise ValueError("Unsupported radiograph DICOM presentation")
        if data.get("ViewPosition", view) != view:
            raise ValueError("DICOM view contradicts the study manifest")
        raw = data.pixel_array
        valid = np.ones(raw.shape, dtype=bool)
        if "PixelPaddingValue" in data:
            start = data.PixelPaddingValue
            end = data.get("PixelPaddingRangeLimit", start)
            valid = (raw < min(start, end)) | (raw > max(start, end))
        values = apply_voi_lut(apply_modality_lut(raw, data), data).astype(np.float32)
        if values.ndim != 2 or not np.any(valid) or not np.all(np.isfinite(values[valid])):
            raise ValueError("DICOM requires one finite monochrome frame with valid pixels")
        low, high = values[valid].min(), values[valid].max()
        if high <= low:
            raise ValueError("Radiograph has no usable intensity range")
        values = (values - low) / (high - low)
        default_presentation = "INVERSE" if photometric == "MONOCHROME1" else "IDENTITY"
        if data.get("PresentationLUTShape", default_presentation) == "INVERSE":
            values = 1.0 - values
        return np.where(valid, values, 0).astype(np.float32)
    with Image.open(path) as image:
        if image.format not in ("JPEG", "PNG") or getattr(image, "n_frames", 1) != 1:
            raise ValueError("Expected a single JPEG, PNG or supported DICOM radiograph")
        image = ImageOps.exif_transpose(image)
        if image.mode in ("I", "I;16", "I;16B", "I;16L"):
            pixels = np.asarray(image, dtype=np.float32)
            scale = 65535
        else:
            pixels = np.asarray(image.convert("L"), dtype=np.float32)
            scale = 255
        if pixels.min() < 0 or pixels.max() > scale or pixels.min() == pixels.max():
            raise ValueError("Invalid or constant radiograph pixels")
        return pixels / scale


def resize(pixels: np.ndarray, size: int) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    height, width = pixels.shape
    scale = size / max(height, width)
    new_width, new_height = max(1, round(width * scale)), max(1, round(height * scale))
    left, top = (size - new_width) // 2, (size - new_height) // 2
    box = left, top, left + new_width, top + new_height
    fitted = Image.fromarray(pixels).resize((new_width, new_height), Image.Resampling.BILINEAR)
    canvas = np.zeros((size, size), dtype=np.float32)
    canvas[top : box[3], left : box[2]] = np.asarray(fitted)
    return canvas, box


def model_input(
    pixels: np.ndarray, spec: Preprocessing, *, train_rng: np.random.Generator | None = None
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    canvas, box = resize(pixels, spec.size)
    if train_rng is not None:
        left, top, right, bottom = box
        roi = canvas[top:bottom, left:right]
        roi[:] = np.clip(roi * train_rng.uniform(0.95, 1.05) + train_rng.uniform(-0.02, 0.02), 0, 1)
    if spec.normalization == "imagenet":
        means = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
        stds = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
        return (canvas[None] - means) / stds, box
    if spec.normalization == "xrv":
        canvas = canvas * 2048 - 1024
    return canvas[None], box
