"""Provenance and separation evidence for locked external evaluations."""

from __future__ import annotations

from pulmoai.cxr.data import audit_rows
from pulmoai.tracking import sha256_file
from pulmoai.utils.io import read_json


def external_audit(
    development_path: str,
    evaluation_path: str,
    evidence_path: str,
    member_hashes: list[str],
) -> dict:
    development, evaluation, evidence = map(
        read_json, (development_path, evaluation_path, evidence_path)
    )
    if evidence["kind"] not in ("independent_external", "rsna_same_source"):
        raise ValueError("Choose independent_external or rsna_same_source")
    for key, value in (
        ("development_sha256", sha256_file(development_path)),
        ("evaluation_sha256", sha256_file(evaluation_path)),
        ("member_sha256", member_hashes),
    ):
        if evidence[key] != value:
            raise ValueError(f"External audit evidence does not match {key}")
    for key in (
        "label_compatibility_reference",
        "patient_mapping_reference",
        "pretraining_reference",
    ):
        if not isinstance(evidence.get(key), str) or not evidence[key].strip():
            raise ValueError(f"Missing cohort evidence {key}")
    if not evidence["authorized"] or evidence["pretraining_overlap"] != "none_found":
        raise ValueError("External cohorts require access and reviewed pretraining separation")
    if not evidence["near_duplicates_reviewed"]:
        raise ValueError("Review cross-cohort near-duplicate candidates before locked evaluation")
    if evidence["kind"] == "rsna_same_source" and not evidence.get("nih_rsna_mapping_reference"):
        raise ValueError("The RSNA benchmark requires the NIH/RSNA linkage reference")
    if evaluation["source"]["source"] == development["source"]["source"] and (
        evidence["kind"] == "independent_external"
    ):
        raise ValueError("An independent external evaluation requires a different source")
    mapping = evidence["canonical_patients"]
    rows = []
    for cohort, manifest in (("development", development), ("evaluation", evaluation)):
        for row in manifest["rows"]:
            patient = mapping.get(row["patient"])
            if not isinstance(patient, str) or not patient:
                raise ValueError("The canonical patient audit must cover both full inventories")
            rows.append(dict(row, patient=patient, split=cohort))
    result = audit_rows(rows)
    return {
        "protocol": evidence["kind"],
        "external_evidence_sha256": sha256_file(evidence_path),
        "near_duplicate_candidate_matches": result["near_duplicate_candidate_matches"],
        "development_manifest_sha256": evidence["development_sha256"],
    }
