"""Frozen calibration/abstention protocol and split-bound evaluation."""

from __future__ import annotations

import re

import numpy as np

from pulmoai.cxr.data import CLASSES, read_manifest
from pulmoai.cxr.inference import disagreement
from pulmoai.cxr.metrics import (
    class_metrics,
    fit_temperature,
    probability,
    report,
    risk_coverage,
    select_threshold,
)
from pulmoai.tracking import sha256_file
from pulmoai.utils.io import read_json


def _is_digest(value: str) -> bool:
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def load_scores(manifest_path: str, scores_path: str, split: str | None = None) -> tuple:
    manifest, scores = read_manifest(manifest_path), read_json(scores_path)
    if (
        scores["schema_version"] != 1
        or tuple(scores["classes"]) != CLASSES
        or scores["manifest_sha256"] != sha256_file(manifest_path)
        or (split is not None and scores["split"] != split)
        or not _is_digest(scores["bundle_sha256"])
        or not scores["member_sha256"]
        or not all(_is_digest(value) for value in scores["member_sha256"])
        or len(set(scores["member_sha256"])) != len(scores["member_sha256"])
    ):
        raise ValueError("Predictions have an incompatible manifest, split or model contract")
    rows = [row for row in manifest["rows"] if row["split"] == scores["split"]]
    by_id = {item["id"]: item for item in scores["items"]}
    if not rows or len(by_id) != len(scores["items"]) or set(by_id) != {row["id"] for row in rows}:
        raise ValueError("Predictions must contain exactly one record for every image in the split")
    items = [by_id[row["id"]] for row in rows]
    _member_logits(items, len(scores["member_sha256"]))
    return rows, scores, items


def _member_logits(items: list[dict], member_count: int) -> np.ndarray:
    logits = np.array([item["member_logits"] for item in items], dtype=np.float64)
    if logits.shape != (len(items), member_count, len(CLASSES)) or not np.all(np.isfinite(logits)):
        raise ValueError("Member logits must be finite and match the ordered model and class list")
    return logits


def _embedding_matrix(items: list[dict]) -> np.ndarray:
    values = np.array([item["embedding"] for item in items], dtype=float)
    if values.ndim != 2 or not values.shape[1] or not np.all(np.isfinite(values)):
        raise ValueError("A finite, consistently sized embedding per image is required")
    return values


def _ood_score(items: list[dict], logits: np.ndarray, rule: dict) -> np.ndarray | None:
    if rule["method"] == "disagreement":
        if logits.shape[1] < 2:
            raise ValueError("Disagreement requires at least two members")
        return disagreement(logits)
    if rule["method"] == "embedding":
        embeddings = _embedding_matrix(items)
        if embeddings.shape[1] != len(rule["center"]):
            raise ValueError("Embeddings do not match the training reference")
        distances = (embeddings - rule["center"]) / rule["scale"]
        score = np.sqrt(np.mean(distances**2, axis=1))
        if not np.all(np.isfinite(score)):
            raise ValueError("Nonfinite embedding distances")
        return score
    if rule["method"] != "none":
        raise ValueError("Unknown OOD method")
    return None


def verify_policy(policy: dict, bundle_hash: str, member_hashes: list[str]) -> None:
    if (
        policy["schema_version"] != 1
        or tuple(policy["classes"]) != CLASSES
        or policy["bundle_sha256"] != bundle_hash
        or policy["member_sha256"] != member_hashes
        or len(policy["thresholds"]) != len(CLASSES)
        or not all(t is None or 0 <= t <= np.nextafter(1.0, np.inf) for t in policy["thresholds"])
    ):
        raise ValueError("Frozen policy does not match the model bundle or class order")
    if policy["ood"]["method"] != "none" and not np.isfinite(policy["ood"]["cutoff"]):
        raise ValueError("Invalid OOD cutoff")
    if policy["ood"]["method"] == "embedding":
        center = np.asarray(policy["ood"]["center"])
        scale = np.asarray(policy["ood"]["scale"])
        if (
            center.ndim != 1
            or center.shape != scale.shape
            or not np.all(np.isfinite(center))
            or not np.all(np.isfinite(scale) & (scale > 0))
        ):
            raise ValueError("Invalid embedding reference")


def apply_policy(items: list[dict], policy: dict) -> tuple:
    logits = _member_logits(items, len(policy["member_sha256"]))
    p = probability(logits.mean(axis=1), policy["temperature"])
    score = _ood_score(items, logits, policy["ood"])
    accepted = (
        np.ones(len(items), dtype=bool) if score is None else score <= policy["ood"]["cutoff"]
    )
    return p, score, accepted


def calibrate(
    manifest: str,
    predictions: str,
    specificity: float,
    method: str,
    *,
    train_scores: str | None = None,
    benchmark: str | None = None,
    coverage: float = 0.95,
) -> dict:
    rows, scores, items = load_scores(manifest, predictions, "calibration")
    logits = _member_logits(items, len(scores["member_sha256"]))
    means = logits.mean(axis=1)
    labels = np.array([row["labels"] for row in rows], dtype=float)
    temperature = fit_temperature(labels, means)
    p = probability(means, temperature)
    thresholds = [select_threshold(labels[:, i], p[:, i], specificity) for i in range(len(CLASSES))]
    rule = {"method": method}
    if method != "none":
        if not benchmark or not 0 < coverage <= 1:
            raise ValueError(
                "OOD calibration requires a development benchmark and coverage in (0,1]"
            )
        reference = read_json(benchmark)
        if reference["calibration_predictions_sha256"] != sha256_file(predictions):
            raise ValueError("OOD reference does not match the calibration predictions")
        if not isinstance(reference["definition"], str) or not reference["definition"].strip():
            raise ValueError("Define the OOD reference standard")
        flags = reference["out_of_distribution"]
        if set(flags) != {item["id"] for item in items} or any(
            type(v) is not bool for v in flags.values()
        ):
            raise ValueError(
                "OOD benchmark requires a boolean reference for each calibration image"
            )
        ood = np.array([flags[item["id"]] for item in items], dtype=bool)
        if not ood.any() or ood.all():
            raise ValueError("OOD benchmark needs in-distribution and out-of-distribution examples")
        if method == "embedding":
            if not train_scores:
                raise ValueError("Embedding distance requires predictions on the training split")
            _, training, training_items = load_scores(manifest, train_scores, "train")
            if training["bundle_sha256"] != scores["bundle_sha256"] or (
                training["member_sha256"] != scores["member_sha256"]
            ):
                raise ValueError("Training embeddings must use the same ordered model bundle")
            embeddings = _embedding_matrix(training_items)
            scale = embeddings.std(axis=0)
            rule.update(
                center=embeddings.mean(axis=0).tolist(),
                scale=np.where(scale > 1e-6, scale, 1.0).tolist(),
                training_predictions_sha256=sha256_file(train_scores),
            )
        values = _ood_score(items, logits, rule)
        cutoff = float(np.sort(values[~ood])[int(np.ceil(coverage * (~ood).sum())) - 1])
        rule.update(
            cutoff=cutoff,
            benchmark_sha256=sha256_file(benchmark),
            target_id_coverage=coverage,
            attained_id_coverage=float((values[~ood] <= cutoff).mean()),
            ood_rejection_rate=float((values[ood] > cutoff).mean()),
        )
    return {
        "schema_version": 1,
        "classes": list(CLASSES),
        "bundle_sha256": scores["bundle_sha256"],
        "member_sha256": scores["member_sha256"],
        "calibration_manifest_sha256": scores["manifest_sha256"],
        "calibration_predictions_sha256": sha256_file(predictions),
        "temperature": temperature,
        "specificity_goal": specificity,
        "thresholds": thresholds,
        "ood": rule,
        "calibration_metrics": {
            finding: class_metrics(labels[:, i], p[:, i], thresholds[i])
            for i, finding in enumerate(CLASSES)
        },
    }


def evaluate(
    manifest: str,
    predictions: str,
    policy_path: str,
    *,
    replicates: int = 200,
    seed: int = 123,
    subgroup_min: int = 10,
    development: str | None = None,
    external_evidence: str | None = None,
    split: str = "test",
) -> dict:
    if split not in ("validation", "test") or (
        split != "test" and (development or external_evidence)
    ):
        raise ValueError("External evidence applies only to a locked test evaluation")
    rows, scores, items = load_scores(manifest, predictions, split)
    policy = read_json(policy_path)
    verify_policy(policy, scores["bundle_sha256"], scores["member_sha256"])
    protocol = {"protocol": "internal_holdout" if split == "test" else "development_validation"}
    if development or external_evidence:
        from pulmoai.cxr.cohorts import external_audit

        if not development or not external_evidence:
            raise ValueError(
                "External evaluation requires the development manifest and audit evidence"
            )
        if sha256_file(development) != policy["calibration_manifest_sha256"]:
            raise ValueError("Development manifest must match the frozen calibration policy")
        protocol = external_audit(development, manifest, external_evidence, scores["member_sha256"])
    elif scores["manifest_sha256"] != policy["calibration_manifest_sha256"]:
        raise ValueError("A different cohort requires external validation evidence")
    p, score, accepted = apply_policy(items, policy)
    result = report(
        rows,
        p,
        policy["thresholds"],
        accepted,
        replicates=replicates,
        seed=seed,
        subgroup_min_patients=subgroup_min,
    )
    if score is not None:
        result["risk_coverage"] = risk_coverage(
            np.array([row["labels"] for row in rows], dtype=float),
            p,
            policy["thresholds"],
            score,
        )
    return {
        **protocol,
        "schema_version": 1,
        "manifest_sha256": scores["manifest_sha256"],
        "policy_sha256": sha256_file(policy_path),
        "predictions_sha256": sha256_file(predictions),
        "bundle_sha256": scores["bundle_sha256"],
        "member_sha256": scores["member_sha256"],
        "split": split,
        "source": read_manifest(manifest)["source"]["source"],
        "patient_bootstrap": {"replicates": replicates, "seed": seed},
        "subgroup_min_patients": subgroup_min,
        **result,
    }
