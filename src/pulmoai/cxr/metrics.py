"""Masked multilabel metrics, calibration, and patient-cluster uncertainty."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from pulmoai.cxr.data import CLASSES


def probability(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be finite and positive")
    return np.exp(-np.logaddexp(0, -np.asarray(logits, dtype=float) / temperature))


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def class_metrics(y: np.ndarray, p: np.ndarray, threshold: float | None = None) -> dict:
    known = (y == 0) | (y == 1)
    y, p = y[known], p[known]
    positive = int(y.sum())
    negative = len(y) - positive
    result = {
        "known": len(y),
        "positive": positive,
        "negative": negative,
        "prevalence": _ratio(positive, len(y)),
        "auroc": None,
        "average_precision": None,
        "ranking_reason": None,
        "brier": None,
        "ece": None,
        "reliability": [],
    }
    if positive and negative:
        order = np.argsort(-p, kind="stable")
        ends = np.r_[np.flatnonzero(np.diff(p[order])), len(y) - 1]
        tp = np.cumsum(y[order])[ends]
        fp = ends + 1 - tp
        recall = np.r_[0, tp / positive]
        fpr = np.r_[0, fp / negative]
        result["auroc"] = float(np.sum(np.diff(fpr) * (recall[1:] + recall[:-1]) / 2))
        result["average_precision"] = float(np.sum(np.diff(recall) * tp / (ends + 1)))
    else:
        result["ranking_reason"] = "one_class" if len(y) else "no_known_labels"
    if len(y):
        result["brier"] = float(np.mean((p - y) ** 2))
        bins = np.minimum((p * 10).astype(int), 9)
        for index in np.unique(bins):
            selected = bins == index
            result["reliability"].append(
                {
                    "lower": int(index) / 10,
                    "upper": (int(index) + 1) / 10,
                    "count": int(selected.sum()),
                    "mean_score": float(p[selected].mean()),
                    "positive_fraction": float(y[selected].mean()),
                }
            )
        result["ece"] = sum(
            row["count"] / len(y) * abs(row["mean_score"] - row["positive_fraction"])
            for row in result["reliability"]
        )
    if threshold is not None:
        predicted = p >= threshold
        tp = int(np.sum(predicted & (y == 1)))
        fp = int(np.sum(predicted & (y == 0)))
        result.update(
            threshold=threshold,
            tp=tp,
            fp=fp,
            tn=negative - fp,
            fn=positive - tp,
            sensitivity=_ratio(tp, positive),
            specificity=_ratio(negative - fp, negative),
            ppv=_ratio(tp, tp + fp),
            npv=_ratio(negative - fp, len(y) - tp - fp),
            fnr=_ratio(positive - tp, positive),
        )
    return result


def fit_temperature(labels: np.ndarray, logits: np.ndarray) -> float:
    known = (labels == 0) | (labels == 1)
    y, x = labels[known], logits[known]
    if len(np.unique(y)) != 2:
        raise ValueError("Calibrating temperature requires known positive and negative labels")
    # BCE is convex in the inverse temperature; bracket the derivative on [0.05, 20].
    low, high = 0.05, 20.0
    for _ in range(64):
        mid = (low + high) / 2
        if np.mean(x * (probability(x * mid) - y)) < 0:
            low = mid
        else:
            high = mid
    candidate = 2 / (low + high)

    def loss(t):
        scaled = x / t
        return np.mean(np.logaddexp(0, np.where(y == 1, -scaled, scaled)))

    return candidate if loss(candidate) < loss(1) else 1.0


def select_threshold(y: np.ndarray, p: np.ndarray, specificity: float) -> float | None:
    if not 0 < specificity <= 1:
        raise ValueError("Specificity goal must be in (0, 1]")
    negative = np.sort(p[y == 0])[::-1]
    if not len(negative) or not np.any(y == 1):
        return None
    permitted = len(negative) - int(np.ceil(specificity * len(negative)))
    return float(np.nextafter(negative[permitted], np.inf))


def bootstrap(
    y: np.ndarray,
    p: np.ndarray,
    patient: np.ndarray,
    threshold: float | None,
    replicates: int,
    seed: int,
) -> dict:
    if not replicates:
        return {}
    patients = defaultdict(list)
    for index, identity in enumerate(patient):
        patients[identity].append(index)
    clusters = [np.array(patients[identity]) for identity in sorted(patients)]
    if len(clusters) < 2:
        return {}
    rng = np.random.default_rng(seed)
    samples = defaultdict(list)
    metrics = ("auroc", "average_precision", "sensitivity", "specificity", "fnr", "brier", "ece")
    for _ in range(replicates):
        picked = rng.integers(0, len(clusters), size=len(clusters))
        indices = np.concatenate([clusters[index] for index in picked])
        stats = class_metrics(y[indices], p[indices], threshold)
        for metric in metrics:
            if stats.get(metric) is not None:
                samples[metric].append(stats[metric])
    return {
        metric: {
            "ci95": np.quantile(values, [0.025, 0.975]).tolist() if len(values) >= 2 else None,
            "valid_replicates": len(values),
            "requested_replicates": replicates,
        }
        for metric, values in samples.items()
    }


def report(
    rows: list[dict],
    p: np.ndarray,
    thresholds: list,
    accepted: np.ndarray,
    *,
    replicates: int = 0,
    seed: int = 123,
    subgroup_min_patients: int = 10,
) -> dict:
    if replicates < 0 or subgroup_min_patients < 2:
        raise ValueError("Use nonnegative bootstrap count and subgroup support of at least two")
    labels = np.array([row["labels"] for row in rows], dtype=float)
    patients = np.array([row["patient"] for row in rows])
    if not len(rows) or p.shape != labels.shape or p.shape[1] != len(CLASSES):
        raise ValueError("Scores must cover all rows and ordered classes")
    if not np.all(np.isfinite(p) & (p >= 0) & (p <= 1)):
        raise ValueError("Invalid probability")
    if len(thresholds) != len(CLASSES) or accepted.shape != (len(rows),):
        raise ValueError("Invalid threshold or abstention shape")

    def describe(indices: np.ndarray, *, intervals: bool = True) -> dict:
        outcome = {
            "images": len(indices),
            "patients": len(set(patients[indices])),
            "accepted": int(accepted[indices].sum()),
            "coverage": float(accepted[indices].mean()) if len(indices) else None,
        }
        output = {}
        for i, finding in enumerate(CLASSES):
            y, score = labels[indices, i], p[indices, i]
            keep = accepted[indices]
            threshold = thresholds[i]
            stats = class_metrics(y, score, threshold)
            stats["confidence_intervals"] = bootstrap(
                y, score, patients[indices], threshold, replicates if intervals else 0, seed
            )
            stats["accepted_only"] = class_metrics(y[keep], score[keep], threshold)
            stats["rejected_only"] = class_metrics(y[~keep], score[~keep], threshold)
            stats["accepted_true_positives_over_all_positives"] = (
                _ratio(stats["accepted_only"]["tp"], stats["positive"])
                if threshold is not None
                else None
            )
            output[finding] = stats
        outcome["classes"] = output
        return outcome

    index = np.arange(len(rows))
    result = describe(index)
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        age = row.get("age")
        age_group = (
            "missing" if age is None else "18–39" if age < 40 else "40–64" if age < 65 else "65+"
        )
        for attribute, value in (
            ("age", age_group),
            ("sex", row.get("sex") or "missing"),
            ("view", row.get("view") or "missing"),
        ):
            groups[(attribute, value)].append(i)
    result["subgroups"] = {}
    for (attribute, value), group in sorted(groups.items()):
        indices = np.asarray(group)
        support = len(set(patients[indices]))
        item = {
            "images": len(group),
            "patients": support,
            "coverage": float(accepted[indices].mean()),
        }
        if value == "missing" or support < subgroup_min_patients:
            item["reason"] = "missing_metadata" if value == "missing" else "insufficient_patients"
        else:
            item = describe(indices)
        result["subgroups"].setdefault(attribute, {})[value] = item
    return result


def risk_coverage(labels: np.ndarray, p: np.ndarray, thresholds: list, ood: np.ndarray) -> list:
    available = np.array([threshold is not None for threshold in thresholds])
    if not np.any(available):
        return []
    y = labels[:, available]
    known = (y == 0) | (y == 1)
    cutoff = np.array([threshold for threshold in thresholds if threshold is not None])
    error = ((p[:, available] >= cutoff) != y) & known
    order = np.argsort(ood, kind="stable")
    cutoffs = np.unique(ood[order][np.linspace(0, len(order) - 1, min(21, len(order)), dtype=int)])
    return [
        {
            "ood_cutoff": float(cutoff),
            "coverage": float((ood <= cutoff).mean()),
            "known_predictions": int(known[ood <= cutoff].sum()),
            "label_error_rate": _ratio(
                int(error[ood <= cutoff].sum()), int(known[ood <= cutoff].sum())
            ),
        }
        for cutoff in cutoffs
    ]
