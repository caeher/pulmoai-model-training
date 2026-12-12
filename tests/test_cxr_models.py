from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("PIL")

from pulmoai.cxr.explain import explain  # noqa: E402
from pulmoai.cxr.images import Preprocessing  # noqa: E402
from pulmoai.cxr.models import build_model, masked_bce  # noqa: E402


def test_masked_bce_and_gradcam_controls():
    nn = torch.nn
    logits = torch.tensor([[2.0, -1.0, float("nan")]], requires_grad=True)
    target = torch.tensor([[1, 0, -1]])
    mask = torch.tensor([[True, True, False]])
    loss = masked_bce(logits, target, mask)
    assert loss.item() == pytest.approx(0.22009485)
    loss.backward()
    assert logits.grad[0, 2].item() == 0
    assert masked_bce(logits, target, torch.zeros_like(mask)).item() == 0
    model = nn.Sequential(
        nn.Conv2d(1, 2, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(2, 2),
    ).eval()
    pixels = np.random.default_rng(123).random((15, 37), dtype=np.float32)
    heatmap, report = explain(
        model, "1", pixels, Preprocessing(224, "unit"), 0, "cpu", 123, boxes=[[1, 2, 12, 13]]
    )
    assert heatmap.shape == pixels.shape
    assert len(report["occlusion"]) == 2
    assert report["localization"]
    assert not model[1]._forward_hooks


@pytest.mark.parametrize(
    "architecture,channels",
    [
        ("densenet121", 3),
        ("xrv_densenet121", 1),
        ("efficientnet_b0", 3),
        ("convnext_tiny", 3),
    ],
)
def test_architecture_forward_without_weights(architecture, channels):
    pytest.importorskip("torchvision")
    torch.set_num_threads(1)
    model, layer = build_model(architecture)
    assert model.get_submodule(layer) is not None
    with torch.inference_mode():
        result = model.eval()(torch.zeros(1, channels, 224, 224))
    assert result.shape == (1, 9)


def test_export_native_state_dict_for_cpu(tmp_path):
    pytest.importorskip("torchvision")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from PIL import Image

    from pulmoai.cxr.inference import Predictor
    from pulmoai.cxr.models import export_model
    from pulmoai.tracking import sha256_file

    torch.set_num_threads(1)
    model, _ = build_model("efficientnet_b0")
    checkpoint = tmp_path / "model.pt"
    torch.save(model.state_dict(), checkpoint)
    destination = tmp_path / "model.onnx"
    export_model(
        "efficientnet_b0",
        str(checkpoint),
        sha256_file(checkpoint),
        str(destination),
        Preprocessing(),
    )
    image = tmp_path / "cxr.png"
    Image.fromarray(np.arange(256, dtype=np.uint8).reshape(16, 16)).save(image)
    score = Predictor(destination.with_suffix(".bundle.json")).score(image, "AP")
    assert len(score["member_logits"][0]) == 9
    assert len(score["embedding"]) == 1280
