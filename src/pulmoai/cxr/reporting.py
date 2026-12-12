"""Local profiling, reliability plots and evidence-linked documentation."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean, stdev

from pulmoai.cxr.data import read_manifest, safe_path
from pulmoai.cxr.images import Preprocessing, load_image, model_input
from pulmoai.tracking import environment_info, sha256_file
from pulmoai.utils.io import read_json


def summarize_seeds(runs_file: str) -> dict:
    runs = read_json(runs_file)
    if not isinstance(runs, list) or len(runs) < 2:
        raise ValueError("Provide at least two evaluation runs from distinct training seeds")
    seeds = set()
    reports = []
    cohort = None
    for run in runs:
        seed = run["training_seed"]
        if type(seed) is not int or seed in seeds:
            raise ValueError("Training seed identifiers must be distinct integers")
        path = safe_path(Path(runs_file).parent, run["report"])
        result = read_json(path)
        identity = (result["manifest_sha256"], result["split"])
        if cohort is not None and cohort != identity:
            raise ValueError("All training seeds must use the same cohort and split")
        cohort = identity
        seeds.add(seed)
        reports.append(result)
    if len({report["bundle_sha256"] for report in reports}) != len(reports):
        raise ValueError("Each seed must have a distinct evaluated model bundle")
    statistics = {}
    keys = ("auroc", "average_precision", "sensitivity", "specificity", "brier", "ece", "fnr")
    for finding in reports[0]["classes"]:
        metrics = {}
        for key in keys:
            values = [
                value
                for report in reports
                if (value := report["classes"][finding].get(key)) is not None
            ]
            metrics[key] = {
                "mean": mean(values) if values else None,
                "sample_sd": stdev(values) if len(values) > 1 else None,
                "valid_runs": len(values),
            }
        statistics[finding] = metrics
    return {
        "manifest_sha256": cohort[0],
        "split": cohort[1],
        "training_seeds": sorted(seeds),
        "classes": statistics,
    }


def profile(manifest: dict, root: str, normalization: str, limit: int, workers: list[int]) -> dict:
    if limit < 1 or any(value < 1 for value in workers):
        raise ValueError("Profile requires positive image count and worker counts")
    rows = manifest["rows"][:limit]
    paths = [safe_path(Path(root), row["image"]) for row in rows]
    bytes_read = sum(path.stat().st_size for path in paths)
    metrics = []
    for size in (224, 384, 512):
        spec = Preprocessing(size, normalization)

        def process(item, spec=spec):
            path, row = item
            if sha256_file(path) != row["sha256"]:
                raise ValueError("Image content changed after inventory")
            pixels = load_image(path, row["view"])
            tensor, _ = model_input(pixels, spec)
            return pixels.nbytes, tensor.nbytes

        for workers_count in workers:
            start = time.perf_counter()
            with ThreadPoolExecutor(max_workers=workers_count) as executor:
                results = list(executor.map(process, zip(paths, rows, strict=True)))
            elapsed = time.perf_counter() - start
            metrics.append(
                {
                    "size": size,
                    "workers": workers_count,
                    "images": len(rows),
                    "file_bytes": bytes_read,
                    "max_decoded_image_bytes": max(item[0] for item in results),
                    "tensor_bytes_per_image": results[0][1],
                    "seconds": elapsed,
                    "images_per_second": len(rows) / elapsed,
                }
            )
    return {"environment": environment_info(), "normalization": normalization, "results": metrics}


def reliability_plot(report: dict, output: str) -> None:
    from PIL import Image, ImageDraw

    canvas = Image.new("RGB", (900, 780), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (24, 12), "Reliability: mean score (x), observed positive fraction (y)", fill="#141b25"
    )
    for index, (finding, metrics) in enumerate(report["classes"].items()):
        left = 38 + 300 * (index % 3)
        top = 60 + 244 * (index // 3)
        size = 176
        draw.text((left, top - 18), f"{finding}  (n={metrics['known']})", fill="#141b25")
        draw.rectangle((left, top, left + size, top + size), outline="#7c8795")
        draw.line((left, top + size, left + size, top), fill="#adb6c0", width=1)
        for item in metrics["reliability"]:
            x = left + size * item["mean_score"]
            y = top + size * (1 - item["positive_fraction"])
            radius = 3 + min(7, item["count"] ** 0.5)
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill="#2464a0")
        for value, dx in (("0", 0), ("1", size)):
            draw.text((left + dx, top + size + 5), value, fill="#141b25")
        draw.text((left - 13, top), "1", fill="#141b25")
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, format="PNG")


def research_record(metadata: str, manifest: str | None, policy: str | None, reports: list) -> dict:
    record = read_json(metadata)
    for key in ("intended_use", "population", "exclusions", "limitations", "responsible_team"):
        if not record.get(key):
            raise ValueError(f"Missing research documentation field {key}")
    result = {
        "schema_version": 1,
        "research_only": True,
        "intended_use": record["intended_use"],
        "population": record["population"],
        "exclusions": record["exclusions"],
        "limitations": record["limitations"],
        "responsible_team": record["responsible_team"],
        "training_provenance": None,
        "data_sheet": None,
        "model_policy": None,
        "evaluation_evidence": [],
        "reporting_matrix": record.get("reporting_matrix", {}),
    }
    if manifest:
        inventory = read_manifest(manifest)
        data_provenance = {
            key: inventory["source"][key]
            for key in (
                "source",
                "release",
                "license",
                "citation",
                "access_date",
                "source_url",
                "mapping_version",
            )
        }
        result["data_sheet"] = {
            "manifest_sha256": sha256_file(manifest),
            "provenance": data_provenance,
            "audit": inventory["audit"],
            "filtered": inventory["filtered"],
            "classes": inventory["classes"],
        }
    if policy:
        frozen = read_json(policy)
        result["model_policy"] = {
            "sha256": sha256_file(policy),
            "bundle_sha256": frozen["bundle_sha256"],
            "member_sha256": frozen["member_sha256"],
            "thresholds": frozen["thresholds"],
            "temperature": frozen["temperature"],
            "ood_method": frozen["ood"]["method"],
        }
        if record.get("training_provenance"):
            training = record["training_provenance"]
            if training["member_sha256"] != frozen["member_sha256"]:
                raise ValueError("Training provenance does not match the frozen model members")
            result["training_provenance"] = training
    for path in reports:
        evidence = read_json(path)
        if (
            not result["model_policy"]
            or evidence["policy_sha256"] != result["model_policy"]["sha256"]
        ):
            raise ValueError("Evaluation evidence must match the supplied frozen policy")
        result["evaluation_evidence"].append(
            {
                "sha256": sha256_file(path),
                "protocol": evidence["protocol"],
                "manifest_sha256": evidence["manifest_sha256"],
                "images": evidence["images"],
                "patients": evidence["patients"],
                "coverage": evidence["coverage"],
            }
        )
    return result
