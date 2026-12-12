"""Command-line entry points for CXR development and frozen evaluation."""

from __future__ import annotations

import argparse
import json

from pulmoai.utils.io import read_json, write_json


def add_commands(parser: argparse.ArgumentParser) -> None:
    commands = parser.add_subparsers(dest="cxr_command", required=True)
    arguments = {
        "acquire": ("plan", "output"),
        "prepare": ("index", "source", "images", "output"),
        "cache": ("manifest", "images", "output"),
        "profile": ("manifest", "images", "output"),
        "score": ("manifest", "images", "bundle", "split", "output"),
        "calibrate": ("manifest", "scores", "output"),
        "evaluate": ("manifest", "scores", "policy", "output"),
        "infer": ("bundle", "policy", "image", "view", "output"),
        "demo": ("bundle", "policy"),
        "export": ("architecture", "weights", "sha256", "output"),
        "explain": ("architecture", "weights", "sha256", "image", "view", "finding", "output"),
        "record": ("metadata", "output"),
        "seed-summary": ("runs", "output"),
    }
    for name, required in arguments.items():
        entry = commands.add_parser(name)
        for field in required:
            options = {
                "view": ("AP", "PA"),
                "split": ("train", "validation", "calibration", "test"),
            }
            entry.add_argument(f"--{field}", choices=options.get(field), required=True)
        if name == "acquire":
            entry.add_argument("--select", action="append", required=True)
            entry.add_argument("--download", action="store_true")
        if name in ("cache", "profile", "explain", "export"):
            if name != "profile":
                entry.add_argument("--size", type=int, choices=(224, 384, 512), default=224)
            entry.add_argument(
                "--normalization", choices=("imagenet", "xrv", "unit"), default="imagenet"
            )
        if name == "profile":
            entry.add_argument("--limit", type=int, default=16)
            entry.add_argument("--workers", type=int, nargs="+", default=[1, 2])
        if name in ("prepare", "evaluate", "explain"):
            entry.add_argument("--seed", type=int, default=123)
        if name in ("score", "infer", "demo", "explain"):
            entry.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
        if name == "calibrate":
            entry.add_argument("--specificity", type=float, default=0.90)
            entry.add_argument(
                "--ood", choices=("none", "disagreement", "embedding"), default="none"
            )
            entry.add_argument("--ood-benchmark")
            entry.add_argument("--train-scores")
            entry.add_argument("--coverage", type=float, default=0.95)
        if name == "evaluate":
            entry.add_argument("--split", choices=("validation", "test"), default="test")
            entry.add_argument("--bootstrap", type=int, default=200)
            entry.add_argument("--min-subgroup-patients", type=int, default=10)
            entry.add_argument("--development")
            entry.add_argument("--external-evidence")
            entry.add_argument("--reliability-plot")
        if name == "explain":
            entry.add_argument("--boxes", help="Optional JSON list of compatible XYXY boxes")
            entry.add_argument("--heatmap", required=True)
        if name == "record":
            entry.add_argument("--manifest")
            entry.add_argument("--policy")
            entry.add_argument("--evaluation", action="append", default=[])


def run(args: argparse.Namespace) -> None:
    command = args.cxr_command
    if command == "acquire":
        from pulmoai.cxr.acquisition import acquire

        print(
            json.dumps(
                acquire(args.plan, args.output, args.select, download=args.download), indent=2
            )
        )
        return
    if command == "prepare":
        from pulmoai.cxr.data import prepare

        result = prepare(args.index, args.source, args.images, args.output, seed=args.seed)
        print(json.dumps(result["audit"]))
        return
    if command in ("cache", "profile"):
        from pulmoai.cxr.data import build_cache, read_manifest
        from pulmoai.cxr.images import Preprocessing

        manifest = read_manifest(args.manifest)
        if command == "cache":
            build_cache(
                manifest,
                args.images,
                args.output,
                Preprocessing(
                    args.size,
                    args.normalization,
                ),
            )
        else:
            from pulmoai.cxr.reporting import profile

            write_json(
                args.output,
                profile(manifest, args.images, args.normalization, args.limit, args.workers),
            )
        return
    if command == "export":
        from pulmoai.cxr.images import Preprocessing
        from pulmoai.cxr.models import export_model

        export_model(
            args.architecture,
            args.weights,
            args.sha256,
            args.output,
            Preprocessing(args.size, args.normalization),
        )
        return
    if command in ("score", "infer", "demo"):
        from pulmoai.cxr.data import read_manifest
        from pulmoai.cxr.inference import Predictor, launch_demo

        if command == "demo":
            launch_demo(args.bundle, read_json(args.policy), args.device)
            return
        predictor = Predictor(args.bundle, args.device)
        if command == "score":
            result = predictor.score_manifest(
                args.manifest,
                read_manifest(args.manifest),
                args.images,
                args.split,
            )
        else:
            result = predictor.predict(args.image, args.view, read_json(args.policy))
    elif command == "calibrate":
        from pulmoai.cxr.protocol import calibrate

        result = calibrate(
            args.manifest,
            args.scores,
            args.specificity,
            args.ood,
            train_scores=args.train_scores,
            benchmark=args.ood_benchmark,
            coverage=args.coverage,
        )
    elif command == "evaluate":
        from pulmoai.cxr.protocol import evaluate

        result = evaluate(
            args.manifest,
            args.scores,
            args.policy,
            replicates=args.bootstrap,
            seed=args.seed,
            subgroup_min=args.min_subgroup_patients,
            development=args.development,
            external_evidence=args.external_evidence,
            split=args.split,
        )
        if args.reliability_plot:
            from pulmoai.cxr.reporting import reliability_plot

            reliability_plot(result, args.reliability_plot)
    elif command == "explain":
        from pathlib import Path

        import torch
        from PIL import Image

        from pulmoai.cxr.data import CLASSES
        from pulmoai.cxr.explain import explain
        from pulmoai.cxr.images import Preprocessing, load_image
        from pulmoai.cxr.models import load_checkpoint

        device = args.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("PyTorch CUDA is unavailable")
        model, layer = load_checkpoint(args.architecture, args.weights, args.sha256, device)
        pixels = load_image(args.image, args.view)
        heatmap, result = explain(
            model,
            layer,
            pixels,
            Preprocessing(args.size, args.normalization),
            CLASSES.index(args.finding),
            device,
            args.seed,
            read_json(args.boxes) if args.boxes else None,
        )
        destination = Path(args.heatmap)
        destination.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray((heatmap * 255).round().astype("uint8")).save(destination)
        result.update(research_only=True, finding=args.finding, weights_sha256=args.sha256)
    elif command == "record":
        from pulmoai.cxr.reporting import research_record

        result = research_record(args.metadata, args.manifest, args.policy, args.evaluation)
    elif command == "seed-summary":
        from pulmoai.cxr.reporting import summarize_seeds

        result = summarize_seeds(args.runs)
    else:
        raise ValueError("Unknown CXR command")
    write_json(args.output, result)
