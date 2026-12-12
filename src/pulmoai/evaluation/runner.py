from __future__ import annotations

import csv
from pathlib import Path

import torch

from pulmoai.datasets.manifest import load_manifest
from pulmoai.evaluation.metrics import bootstrap_cpm, detection_metrics
from pulmoai.inference.detector import Detector, candidates, predict_heatmap
from pulmoai.preprocessing.volume import Geometry, read_volume
from pulmoai.tracking import environment_info, sha256_file
from pulmoai.utils.io import read_json, write_json


def audit_external(
    development_path: str | Path,
    manifest_path: Path,
    manifest: dict,
    audit_path: str | Path,
    training_hash: str,
    model_hash: str,
) -> None:
    evidence = read_json(audit_path)
    if (
        sha256_file(development_path) != training_hash
        or evidence["development_manifest_sha256"] != training_hash
        or evidence["external_manifest_sha256"] != sha256_file(manifest_path)
        or evidence["model_sha256"] != model_hash
    ):
        raise ValueError("External CT audit is not bound to the training manifest and model")
    for field in (
        "access_reference",
        "reference_standard",
        "identity_review",
        "pretraining_review",
    ):
        if not isinstance(evidence.get(field), str) or not evidence[field].strip():
            raise ValueError(f"Missing external CT audit field {field}")
    if evidence["independent"] is not True:
        raise ValueError("External CT requires reviewed dataset independence")
    development = load_manifest(development_path)
    if manifest["dataset"] == development["dataset"]:
        raise ValueError("Choose an independent CT source")
    development_scans, external_scans = development["scans"], manifest["scans"]
    for key in ("seriesuid", "voxel_sha256"):
        if {scan[key] for scan in development_scans} & {scan[key] for scan in external_scans}:
            raise ValueError("CT series or decoded volume overlaps across cohorts")
    parties = []
    for field, scans in (
        ("development_patients", development_scans),
        ("external_patients", external_scans),
    ):
        identities = evidence[field]
        if any(not identities.get(scan["patient_id"]) for scan in scans):
            raise ValueError("Canonical patient mapping must cover every CT scan")
        parties.append({identities[scan["patient_id"]] for scan in scans})
    if parties[0] & parties[1]:
        raise ValueError("CT patient overlaps across cohorts")


def evaluate(
    checkpoint: str | Path,
    manifest_path: str | Path,
    output: str | Path,
    split: str = "test",
    device: str = "auto",
    *,
    development_manifest: str | Path | None = None,
    external_audit: str | Path | None = None,
) -> dict:
    if split not in {"validation", "test"}:
        raise ValueError("Evaluation accepts only validation or independent test scans")
    detector = Detector.from_checkpoint(checkpoint, device)
    manifest_path, output = Path(manifest_path), Path(output)
    external = bool(development_manifest or external_audit)
    if external and (not development_manifest or not external_audit or split != "test"):
        raise ValueError("External CT evaluation requires both audit inputs and the test split")
    manifest = load_manifest(manifest_path, detector.config, external=external)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if external:
        audit_external(
            development_manifest,
            manifest_path,
            manifest,
            external_audit,
            state["manifest_sha256"],
            detector.model_hash,
        )
    elif state["manifest_sha256"] != sha256_file(manifest_path):
        raise ValueError("Use the frozen training manifest for this internal holdout evaluation")
    scans = [s for s in manifest["scans"] if s["split"] == split]
    predictions = {}
    for scan in scans:
        volume = read_volume(manifest_path.parent / scan["volume"])
        heatmap = predict_heatmap(detector.model, volume, detector.config, detector.device)
        predictions[scan["seriesuid"]] = candidates(
            heatmap, volume.geometry, Geometry.from_dict(scan["original_geometry"]), detector.config
        )
    e = detector.config.evaluation
    metrics = detection_metrics(scans, predictions, e.fp_rates, e.operating_threshold)
    metrics["cpm_bootstrap"] = bootstrap_cpm(
        scans, predictions, e.fp_rates, e.bootstrap_samples, detector.config.seeds.global_seed
    )
    metrics.update(
        {
            "split": split,
            "synthetic": manifest["synthetic"],
            "dataset": manifest["dataset"],
            "dataset_version": manifest["dataset_version"],
            "manifest_sha256": sha256_file(manifest_path),
            "model_sha256": detector.model_hash,
            "config_fingerprint": detector.config.fingerprint(),
            "candidate_policy": {
                "score_threshold": e.score_threshold,
                "nms_distance_mm": e.nms_distance_mm,
                "max_candidates": e.max_candidates,
            },
            "excluded_annotations_supplied": manifest["excluded_annotations_supplied"],
            "environment": environment_info(),
            "research_only": True,
        }
    )
    if external:
        metrics["cohort_scope"] = "independent_external"
        metrics["external_audit_sha256"] = sha256_file(external_audit)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "metrics.json", metrics)
    # Per-scan results are private local outputs, not aggregate tracker artifacts.
    write_json(output / "predictions.json", {"schema_version": 1, "predictions": predictions})
    with open(output / "predictions.csv", "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["seriesuid", "coordX", "coordY", "coordZ", "probability"])
        for uid, found in predictions.items():
            for candidate in found:
                writer.writerow([uid, *candidate["center_xyz_mm"], candidate["score"]])
    return metrics
