from __future__ import annotations

import csv
import hashlib
import io
from pathlib import Path

import numpy as np
import pytest

from pulmoai.cli import main
from pulmoai.tracking import sha256_file
from pulmoai.utils.io import read_json, write_json

pytest.importorskip("PIL")

from PIL import Image  # noqa: E402

from pulmoai.cxr import acquisition, data, metrics  # noqa: E402
from pulmoai.cxr.images import Preprocessing, load_image, model_input  # noqa: E402


@pytest.fixture
def cohort(tmp_path):
    labels = ["Nodule", "Mass", "Pneumonia", "No Finding"]
    write_json(
        tmp_path / "source.json",
        {
            "source": "fixture",
            "release": "synthetic-v1",
            "license": "generated",
            "citation": "synthetic fixtures",
            "access_date": "2026-12-12",
            "source_url": "https://example.org/synthetic",
            "access_basis": "generated for tests",
            "mapping_version": "1",
            "mapping": {
                "Nodule_Mass": labels[:2],
                "Pneumonia": labels[2:3],
                "No_Finding": labels[3:],
            },
        },
    )
    rng = np.random.default_rng(17)
    with (tmp_path / "index.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                *data.IDENTITY_FIELDS,
                "split",
                "sex",
                *labels,
            ],
        )
        writer.writeheader()
        for index, split in enumerate(np.repeat(data.SPLITS, 4)):
            filename = f"{index}.png"
            Image.fromarray(rng.integers(0, 256, (24, 32), dtype=np.uint8)).save(
                tmp_path / filename
            )
            writer.writerow(
                dict(
                    zip(
                        labels,
                        [
                            int(index % 4 == 0),
                            0,
                            index % 2,
                            int(index % 4 == 2),
                        ],
                        strict=True,
                    ),
                    image_id=index,
                    patient_id=index,
                    study_id=index,
                    image=filename,
                    view="PA",
                    age=30 + index,
                    split=split,
                    sex="F" if index % 3 else "",
                )
            )
    manifest = tmp_path / "manifest.json"
    assert (
        main(
            [
                "cxr",
                "prepare",
                "--index",
                str(tmp_path / "index.csv"),
                "--source",
                str(tmp_path / "source.json"),
                "--images",
                str(tmp_path),
                "--output",
                str(manifest),
            ]
        )
        == 0
    )
    return tmp_path, manifest


def test_harmonization_and_cache(cohort):
    root, path = cohort
    manifest = data.read_manifest(path)
    assert all(
        entry == {"images": 4, "patients": 4} for entry in manifest["audit"]["splits"].values()
    )
    assert data.nodule_or_mass(None, 1) == 1
    assert data.nodule_or_mass(None, 0) is None
    assert data.nodule_or_mass(None, -1) is None
    assert data.nodule_or_mass(0, -1) == -1
    with pytest.raises(ValueError, match="contradicts"):
        data.harmonize({"p": "1", "nf": "1"}, {"Pneumonia": ["p"], "No_Finding": ["nf"]})
    for policy, expected in (
        ("ignore", [1, 0, 0, 0]),
        ("ones", [1, 0, 1, 0]),
        ("zeros", [1, 0, 0, 0]),
    ):
        values, mask = data.targets([1, 0, -1, None], policy)
        assert values.tolist() == expected
        assert mask.tolist() == [True, True, policy != "ignore", False]
    spec = Preprocessing()
    result = data.build_cache(manifest, root, root / "cache", spec)
    item = manifest["rows"][0]
    with np.load(root / "cache" / result[item["id"]]["file"]) as saved:
        pixels = load_image(root / item["image"], "PA")
        unaugmented, box = model_input(pixels, spec)
        augmented, _ = model_input(pixels, spec, train_rng=np.random.default_rng(1))
        assert saved["tensor"].shape == (3, 224, 224)
        assert saved["box"].tolist() == list(box) == [0, 28, 224, 196]
        np.testing.assert_array_equal(saved["tensor"], unaugmented)
        assert not np.array_equal(augmented, unaugmented)
    assert data.preprocessing_cache_key(item, spec) != data.preprocessing_cache_key(
        item,
        Preprocessing(384),
    )
    np.testing.assert_array_equal(data.load_cached(item, root / "cache", spec)[0], unaugmented)
    rows = manifest["rows"]
    with pytest.raises(ValueError, match="patient overlaps"):
        data.audit_rows([rows[0], dict(rows[-1], patient=rows[0]["patient"])])
    with pytest.raises(ValueError, match="decoded image overlaps"):
        data.audit_rows([rows[0], dict(rows[-1], pixel_sha256=rows[0]["pixel_sha256"])])
    assert (
        data.audit_rows([rows[0], dict(rows[-1], dhash=rows[0]["dhash"])])[
            "near_duplicate_candidate_matches"
        ]
        == 1
    )


def test_dicom_monochrome_and_metadata(tmp_path):
    pydicom = pytest.importorskip("pydicom")
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid

    path = tmp_path / "image.dcm"
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=bytes(128))
    ds.Modality = "DX"
    ds.ViewPosition = "PA"
    ds.Rows = ds.Columns = 2
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME1"
    ds.BitsAllocated = ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.PixelPaddingValue = 0
    ds.PixelData = np.array([0, 100, 150, 200], dtype="<u2").tobytes()
    pydicom.dcmwrite(path, ds, enforce_file_format=True)
    np.testing.assert_array_equal(load_image(path, "PA"), [[0, 1], [0.5, 0]])
    with pytest.raises(ValueError, match="view contradicts"):
        load_image(path, "AP")


def test_acquisition_dry_run_and_resume(tmp_path, monkeypatch):
    asset = b"abcd"
    settings = tmp_path / "plan.json"
    root = tmp_path / "files"
    root.mkdir()
    (root / "sample.bin.part").write_bytes(asset[:2])
    write_json(
        settings,
        {
            "dataset": "fixture",
            "release": "v1",
            "terms_url": "https://example.org/terms",
            "access_basis": "test",
            "review_date": "2026-12-12",
            "authorized": True,
            "files": {
                "sample": {
                    "url": "https://example.org/sample",
                    "path": "sample.bin",
                    "size": len(asset),
                    "sha256": hashlib.sha256(asset).hexdigest(),
                }
            },
        },
    )
    result = acquisition.acquire(str(settings), str(root), ["sample"])
    assert result["remaining_bytes"] == 2
    monkeypatch.setenv("PULMOAI_ALLOW_NETWORK", "1")
    monkeypatch.setenv("CI", "true")
    with pytest.raises(RuntimeError, match="disabled in CI"):
        acquisition.acquire(str(settings), str(root), ["sample"], download=True)

    class FakeOpener:
        def open(self, request, **kwargs):
            assert request.get_header("Range") == "bytes=2-"
            response = io.BytesIO(asset[2:])
            response.headers = {"Content-Range": "bytes 2-3/4"}
            response.status = 206
            return response

    monkeypatch.delenv("CI")
    monkeypatch.setattr(acquisition, "build_opener", lambda handler: FakeOpener())
    assert (
        acquisition.acquire(str(settings), str(root), ["sample"], download=True)["remaining_bytes"]
        == 0
    )
    assert (root / "sample.bin").read_bytes() == asset


def test_masked_metrics_and_specificity():
    y = np.array([0, 1, 0, 1, np.nan, -1])
    p = np.array([0.1, 0.9, 0.2, 0.8, 0.99, 0.99])
    stats = metrics.class_metrics(y, p, 0.5)
    assert stats["known"] == 4
    assert stats["auroc"] == stats["average_precision"] == 1
    constant = metrics.class_metrics(y, np.full(6, 0.5))
    assert constant["auroc"] == constant["average_precision"] == 0.5
    assert metrics.class_metrics(np.ones(6), p)["ranking_reason"] == "one_class"
    assert metrics.class_metrics(np.full(6, -1), p)["ranking_reason"] == "no_known_labels"
    y = np.r_[np.zeros(10), 1]
    p = np.r_[np.linspace(0, 1, 10), 1]
    cutoff = metrics.select_threshold(y, p, 0.9)
    assert metrics.class_metrics(y, p, cutoff)["specificity"] == 0.9


def _onnx_bundle(root: Path) -> Path:
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    members = []
    for index in range(2):
        weights = helper.make_tensor(
            "weight", TensorProto.FLOAT, [1, 9], [0.02 * (index * 2 + i - 4) for i in range(9)]
        )
        bias = helper.make_tensor("bias", TensorProto.FLOAT, [1, 9], [0.1 * i for i in range(9)])
        graph = helper.make_graph(
            [
                helper.make_node("ReduceMean", ["image"], ["embedding"], axes=[2, 3], keepdims=0),
                helper.make_node("MatMul", ["embedding", "weight"], ["scores"]),
                helper.make_node("Add", ["scores", "bias"], ["logits"]),
            ],
            "fixture",
            [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 1, 224, 224])],
            [
                helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 9]),
                helper.make_tensor_value_info("embedding", TensorProto.FLOAT, [1, 1]),
            ],
            [weights, bias],
        )
        model = helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 13)])
        path = root / f"fixture-{index}.onnx"
        onnx.save(model, path)
        members.append(
            {
                "path": path.name,
                "sha256": sha256_file(path),
                "preprocessing": {"size": 224, "normalization": "unit"},
            }
        )
    bundle = root / "bundle.json"
    write_json(
        bundle,
        {
            "schema_version": 1,
            "preprocessing_version": 1,
            "classes": list(data.CLASSES),
            "members": members,
        },
    )
    return bundle


def test_cpu_score_calibrate_evaluate_and_infer(cohort):
    pytest.importorskip("onnxruntime")
    from pulmoai.cxr.protocol import calibrate

    root, manifest = cohort
    bundle = _onnx_bundle(root)

    def run(action, **kwargs):
        flags = [
            part
            for key, value in kwargs.items()
            for part in (f"--{key.replace('_', '-')}", str(value))
        ]
        assert main(["cxr", action, *flags]) == 0

    for split in ("train", "calibration", "test"):
        run(
            "score",
            bundle=bundle,
            manifest=manifest,
            images=root,
            split=split,
            output=root / f"{split}.json",
        )
    train, calibration, test = (
        root / f"{phase}.json" for phase in ("train", "calibration", "test")
    )
    benchmark = root / "benchmark.json"
    write_json(
        benchmark,
        {
            "calibration_predictions_sha256": sha256_file(calibration),
            "definition": "synthetic OOD control",
            "out_of_distribution": {
                item["id"]: index > 1 for index, item in enumerate(read_json(calibration)["items"])
            },
        },
    )
    disagreement = calibrate(
        str(manifest), str(calibration), 0.9, "disagreement", benchmark=str(benchmark)
    )
    assert disagreement["ood"]["ood_rejection_rate"] in (0, 0.5, 1)
    policy = root / "policy.json"
    run(
        "calibrate",
        manifest=manifest,
        scores=calibration,
        output=policy,
        ood="embedding",
        ood_benchmark=benchmark,
        train_scores=train,
    )
    with pytest.raises(ValueError, match="incompatible"):
        calibrate(str(manifest), str(test), 0.9, "none")
    report = root / "report.json"
    plot = root / "reliability.png"
    run(
        "evaluate",
        manifest=manifest,
        scores=test,
        policy=policy,
        output=report,
        reliability_plot=plot,
        bootstrap=12,
        min_subgroup_patients=2,
    )
    result = read_json(report)
    assert result["images"] == 4 and result["classes"]["Pneumonia"]["known"] == 4
    assert result["risk_coverage"][-1]["coverage"] == 1
    assert plot.is_file()
    prediction = root / "result.json"
    run("infer", bundle=bundle, policy=policy, image=root / "12.png", view="PA", output=prediction)
    values = read_json(prediction)
    assert values["provider"] == "CPUExecutionProvider"
    assert set(values["findings"]) == set(data.CLASSES)
    if values["status"] == "abstained":
        assert all(item["above_research_threshold"] is None for item in values["findings"].values())
    (root / "fixture-0.onnx").write_bytes(b"changed")
    with pytest.raises(SystemExit):
        run(
            "infer",
            bundle=bundle,
            policy=policy,
            image=root / "12.png",
            view="PA",
            output=prediction,
        )


def test_demo_uses_same_predictor_and_removes_upload(cohort, monkeypatch):
    import asyncio

    pytest.importorskip("onnxruntime")
    gradio = pytest.importorskip("gradio")
    from pulmoai.cxr.inference import Predictor, build_demo

    # Windows asyncio creates a loopback socketpair when creating an event loop.
    monkeypatch.setattr(gradio.queueing, "safe_get_lock", asyncio.Lock)
    monkeypatch.setattr(gradio.utils, "safe_get_lock", asyncio.Lock)
    monkeypatch.setattr(gradio.utils, "safe_get_stop_event", asyncio.Event)
    root, _ = cohort
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(root / "demo"))
    bundle = _onnx_bundle(root)
    predictor = Predictor(bundle)
    source = root / "12.png"
    policy = {
        "schema_version": 1,
        "classes": list(data.CLASSES),
        "temperature": 1,
        "thresholds": [0.5] * len(data.CLASSES),
        "ood": {"method": "none"},
        "bundle_sha256": predictor.bundle_hash,
        "member_sha256": predictor.member_hashes,
    }
    expected = predictor.predict(source, "PA", policy)
    demo = build_demo(str(bundle), policy, "cpu")
    callback = next(iter(demo.fns.values()))
    directory = Path(callback.inputs[0].GRADIO_CACHE)
    directory.mkdir(parents=True, exist_ok=True)
    uploaded = directory / "upload.png"
    uploaded.write_bytes(source.read_bytes())
    result = callback.fn(str(uploaded), "PA")
    assert result["findings"] == expected["findings"]
    assert result["status"] == expected["status"]
    assert not uploaded.exists()
    assert source.exists()
