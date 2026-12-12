"""Versioned label mapping, patient splits and local radiograph inventories."""

from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image

from pulmoai.cxr.images import PREPROCESS_VERSION, Preprocessing, load_image, model_input
from pulmoai.tracking import sha256_file
from pulmoai.utils.io import read_json, write_json

CLASSES = (
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Effusion",
    "Pneumonia",
    "Pneumothorax",
    "Nodule_Mass",
    "No_Finding",
)
SPLITS = ("train", "validation", "calibration", "test")
STATES = {"0": 0, "1": 1, "-1": -1, "": None}
TAXONOMY_VERSION = 1
IDENTITY_FIELDS = ("image_id", "patient_id", "study_id", "image", "view", "age")


def safe_path(root: Path, relative: str) -> Path:
    path = Path(relative)
    if not relative or path.is_absolute() or path.drive or ".." in path.parts or ":" in relative:
        raise ValueError("File paths must be relative to the declared local root")
    result = (root / path).resolve()
    if not result.is_relative_to(root.resolve()):
        raise ValueError("File escapes the declared local root")
    return result


def nodule_or_mass(left: int | None, right: int | None) -> int | None:
    if 1 in (left, right):
        return 1
    if None in (left, right):
        return None
    return -1 if -1 in (left, right) else 0


def harmonize(row: dict, mapping: dict) -> tuple[dict, list]:
    native = {
        name: STATES[row[name].strip()]
        for name in {field for fields in mapping.values() for field in fields}
    }
    labels = []
    for finding in CLASSES:
        columns = mapping.get(finding, [])
        if finding == "Nodule_Mass" and len(columns) == 2:
            labels.append(nodule_or_mass(*(native[name] for name in columns)))
        else:
            labels.append(native[columns[0]] if columns else None)
    if labels[-1] == 1 and 1 in labels[:-1]:
        raise ValueError("No Finding contradicts a positive finding")
    return native, labels


def targets(labels: list, policy: str = "ignore") -> tuple[np.ndarray, np.ndarray]:
    if policy not in ("ignore", "ones", "zeros"):
        raise ValueError("Unknown uncertain-label policy")
    result = np.array([value == 1 or (value == -1 and policy == "ones") for value in labels])
    mask = np.array([value in (0, 1) or (value == -1 and policy != "ignore") for value in labels])
    return result.astype(np.float32), mask


def _assign_splits(rows: list[dict], seed: int) -> None:
    patients = sorted({row["patient"] for row in rows})
    if len(patients) < len(SPLITS):
        raise ValueError("At least four eligible patients are required for generated splits")
    fractions = (0.7, 0.1, 0.1, 0.1)
    counts = [1] * len(SPLITS)
    for _ in range(len(patients) - len(SPLITS)):
        index = max(range(len(SPLITS)), key=lambda i: len(patients) * fractions[i] - counts[i])
        counts[index] += 1
    random.Random(seed).shuffle(patients)
    assignment = dict(
        zip(
            patients,
            (split for split, count in zip(SPLITS, counts, strict=True) for _ in range(count)),
            strict=True,
        )
    )
    for row in rows:
        row["split"] = assignment[row["patient"]]


def _dhash(pixels: np.ndarray) -> int:
    view = np.asarray(Image.fromarray(pixels).resize((9, 8), Image.Resampling.BILINEAR))
    comparisons = np.packbits(view[:, 1:] > view[:, :-1])
    return int.from_bytes(comparisons.tobytes(), "big")


def audit_rows(rows: list[dict], max_distance: int = 3) -> dict:
    if not 0 <= max_distance <= 3:
        raise ValueError("Near-duplicate distance must be between zero and three")
    owners = {}
    study_patients = {}
    candidates = defaultdict(set)
    hash_counts = Counter()
    counts = Counter()
    near_pairs = 0
    for row in rows:
        split = row["split"]
        if study_patients.setdefault(row["study"], row["patient"]) != row["patient"]:
            raise ValueError("A study maps to more than one patient")
        for category, value in (
            ("patient", row["patient"]),
            ("study", row["study"]),
            ("decoded image", row["pixel_sha256"]),
            ("image", row["id"]),
        ):
            key = category, value
            if key in owners and (category == "image" or owners[key] != split):
                raise ValueError(f"Duplicate image ID or {category} overlaps across splits")
            owners[key] = split
        counts[split] += 1
        value = int(row["dhash"], 16)
        keys = [(band, (value >> (16 * band)) & 65535) for band in range(4)]
        matches = set()
        for key in keys:
            matches.update(candidates[key])
        near_pairs += sum(
            hash_counts[other, previous_split]
            for other, previous_split in matches
            if previous_split != split and (value ^ other).bit_count() <= max_distance
        )
        for key in keys:
            candidates[key].add((value, split))
        hash_counts[value, split] += 1
    by_split = {
        split: {
            "images": count,
            "patients": len({row["patient"] for row in rows if row["split"] == split}),
        }
        for split, count in sorted(counts.items())
    }
    return {
        "splits": by_split,
        "near_duplicate_candidate_matches": near_pairs,
        "near_duplicate_distance": max_distance,
    }


def prepare(
    index: str | Path,
    source_file: str | Path,
    image_root: str | Path,
    output: str | Path,
    *,
    seed: int = 123,
) -> dict:
    source = read_json(source_file)
    for key in (
        "source",
        "release",
        "license",
        "citation",
        "access_date",
        "source_url",
        "access_basis",
        "mapping_version",
    ):
        if not isinstance(source.get(key), str) or not source[key].strip():
            raise ValueError(f"Missing source provenance field {key}")
    if ":" in source["source"]:
        raise ValueError("Source namespace cannot contain a colon")
    mapping = source["mapping"]
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("At least one source label mapping is required")
    for name, columns in mapping.items():
        limit = 2 if name == "Nodule_Mass" else 1
        if name not in CLASSES or not isinstance(columns, list) or not 1 <= len(columns) <= limit:
            raise ValueError(f"Invalid mapping for {name}")
        if any(not isinstance(column, str) or not column for column in columns):
            raise ValueError(f"Invalid source column for {name}")
        if name == "Nodule_Mass" and (
            len(set(columns)) != len(columns)
            or any(column.casefold().replace("_", " ") == "lung lesion" for column in columns)
        ):
            raise ValueError("Nodule/Mass requires distinct, compatible source labels")
    rows = []
    filtered = Counter()
    root = Path(image_root)
    with Path(index).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = set(IDENTITY_FIELDS) | {
            column for fields in mapping.values() for column in fields
        }
        if not required.issubset(reader.fieldnames or ()) or len(reader.fieldnames) != len(
            set(reader.fieldnames)
        ):
            raise ValueError("Index is missing identity or source label columns")
        for row in reader:
            if any(value is None for value in row.values()) or None in row:
                raise ValueError(f"Malformed CSV row {reader.line_num}")
            view = row["view"].strip().upper()
            if view not in ("AP", "PA"):
                filtered["non_frontal_or_unknown_view"] += 1
                continue
            age = float(row["age"]) if row["age"].strip() else None
            if age is None or not np.isfinite(age) or not 18 <= age <= 120:
                filtered["non_adult_or_unknown_age"] += 1
                continue
            if any(not row[key].strip() for key in ("image_id", "patient_id", "study_id")):
                raise ValueError(f"Missing identifier on CSV row {reader.line_num}")
            native, labels = harmonize(row, mapping)
            path = safe_path(root, row["image"])
            pixels = load_image(path, view)
            digest = hashlib.sha256(np.asarray(pixels.shape, dtype="<i8").tobytes())
            digest.update(pixels.astype("<f4", copy=False).tobytes())
            namespace = source["source"]
            rows.append(
                {
                    "id": f"{namespace}:{row['image_id'].strip()}",
                    "patient": f"{namespace}:{row['patient_id'].strip()}",
                    "study": f"{namespace}:{row['study_id'].strip()}",
                    "image": row["image"],
                    "view": view,
                    "age": age,
                    "sex": row.get("sex", "").strip() or None,
                    "split": row.get("split", "").strip(),
                    "labels": labels,
                    "native_labels": native,
                    "sha256": sha256_file(path),
                    "pixel_sha256": digest.hexdigest(),
                    "dhash": f"{_dhash(pixels):016x}",
                    "shape": list(pixels.shape),
                }
            )
    if not rows:
        raise ValueError("No eligible frontal adult images")
    if all(not row["split"] for row in rows):
        _assign_splits(rows, seed)
    elif any(row["split"] not in SPLITS for row in rows):
        raise ValueError("Use recognized official splits for every eligible row or leave all blank")
    audit = audit_rows(rows)
    manifest = {
        "schema_version": TAXONOMY_VERSION,
        "classes": list(CLASSES),
        "source": source,
        "index_sha256": sha256_file(index),
        "filtered": dict(filtered),
        "split_seed": seed,
        "audit": audit,
        "rows": rows,
    }
    write_json(output, manifest)
    return manifest


def read_manifest(path: str | Path) -> dict:
    manifest = read_json(path)
    if manifest["schema_version"] != TAXONOMY_VERSION or tuple(manifest["classes"]) != CLASSES:
        raise ValueError("Incompatible CXR manifest or class order")
    if not manifest["rows"]:
        raise ValueError("Empty CXR manifest")
    for row in manifest["rows"]:
        if row["split"] not in SPLITS or len(row["labels"]) != len(CLASSES):
            raise ValueError("Incompatible CXR split or label vector")
        if any(
            value is not None and (type(value) is not int or value not in (-1, 0, 1))
            for value in row["labels"]
        ):
            raise ValueError("Unknown CXR label state")
    audit_rows(manifest["rows"])
    return manifest


def preprocessing_cache_key(row: dict, spec: Preprocessing) -> str:
    contract = json.dumps(
        {
            "version": PREPROCESS_VERSION,
            "view": row["view"],
            "profile": asdict(spec),
            "source_sha256": row["sha256"],
        },
        sort_keys=True,
    )
    return hashlib.sha256(contract.encode()).hexdigest()


def build_cache(
    manifest: dict,
    image_root: str | Path,
    output: str | Path,
    spec: Preprocessing,
) -> dict:
    root, output = Path(image_root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    files = {}
    for row in manifest["rows"]:
        source = safe_path(root, row["image"])
        if sha256_file(source) != row["sha256"]:
            raise ValueError("Image content changed after inventory")
        destination = output / (preprocessing_cache_key(row, spec) + ".npz")
        pixels = load_image(source, row["view"])
        tensor, box = model_input(pixels, spec)
        with NamedTemporaryFile(dir=output, delete=False) as temporary:
            temporary_path = Path(temporary.name)
        try:
            with temporary_path.open("wb") as handle:
                np.savez_compressed(handle, tensor=tensor, box=box)
            temporary_path.replace(destination)
        finally:
            temporary_path.unlink(missing_ok=True)
        files[row["id"]] = {"file": destination.name, "sha256": sha256_file(destination)}
    write_json(output / "index.json", files)
    return files


def load_cached(
    row: dict,
    cache_root: str | Path,
    spec: Preprocessing,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    root = Path(cache_root)
    entry = read_json(root / "index.json")[row["id"]]
    expected = preprocessing_cache_key(row, spec) + ".npz"
    if entry["file"] != expected:
        raise ValueError("Cached radiograph uses a different preprocessing profile")
    path = root / expected
    if sha256_file(path) != entry["sha256"]:
        raise ValueError("Cached radiograph checksum mismatch")
    with np.load(path, allow_pickle=False) as contents:
        tensor = contents["tensor"]
        box = tuple(int(value) for value in contents["box"])
    channels = 3 if spec.normalization == "imagenet" else 1
    if tensor.shape != (channels, spec.size, spec.size) or not np.all(np.isfinite(tensor)):
        raise ValueError("Invalid cached radiograph tensor")
    if len(box) != 4 or not (
        0 <= box[0] < box[2] <= spec.size and 0 <= box[1] < box[3] <= spec.size
    ):
        raise ValueError("Invalid cached radiograph content box")
    return tensor, box
