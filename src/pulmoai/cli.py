"""Explicit offline commands; heavy dependencies load only for the selected task."""

from __future__ import annotations

import argparse
import json

from pulmoai.config import load_config


def main(argv: list[str] | None = None) -> int:
    from pulmoai.cxr.cli import add_commands

    parser = argparse.ArgumentParser(description="PulmoAI CT and CXR research pipelines")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("validate-config", "prepare", "synthetic", "train"):
        command = commands.add_parser(name)
        command.add_argument("--config-dir", default="configs")
        command.add_argument("--config", default="experiment")
        if name != "validate-config":
            command.add_argument("--output", required=True)
        if name == "prepare":
            command.add_argument("--scans", required=True)
            command.add_argument("--annotations", required=True)
            command.add_argument("--patients", required=True)
            command.add_argument("--excluded")
            command.add_argument("--external-dataset")
            command.add_argument("--external-release")
        if name == "train":
            command.add_argument("--manifest", required=True)
            command.add_argument("--resume")
    validate = commands.add_parser("validate-data")
    validate.add_argument("--manifest", required=True)
    validate.add_argument("--external", action="store_true")
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--checkpoint", required=True)
    evaluate.add_argument("--manifest", required=True)
    evaluate.add_argument("--split", choices=("validation", "test"), default="test")
    evaluate.add_argument("--output", required=True)
    evaluate.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    evaluate.add_argument("--development-manifest")
    evaluate.add_argument("--external-audit")
    infer = commands.add_parser("infer")
    infer.add_argument("--checkpoint", required=True)
    infer.add_argument("--image", required=True)
    infer.add_argument("--output", required=True)
    infer.add_argument("--preview", help="Optional local PNG slice contact sheet")
    infer.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    export = commands.add_parser("export")
    export.add_argument("--checkpoint", required=True)
    export.add_argument("--output", required=True)
    add_commands(commands.add_parser("cxr", help="Chest radiograph research workflow"))
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config_dir, args.config) if hasattr(args, "config") else None
        if args.command == "validate-config":
            print(json.dumps(config.to_dict(), indent=2))
        elif args.command == "prepare":
            from pulmoai.datasets.manifest import prepare_luna

            print(
                prepare_luna(
                    args.scans,
                    args.annotations,
                    args.patients,
                    args.output,
                    config,
                    args.excluded,
                    external_dataset=args.external_dataset,
                    external_release=args.external_release,
                )
            )
        elif args.command == "validate-data":
            from pulmoai.datasets.manifest import load_manifest

            manifest = load_manifest(args.manifest, external=args.external)
            print(f"Validated {len(manifest['scans'])} scans with patient-disjoint splits")
        elif args.command == "synthetic":
            from pulmoai.datasets.synthetic import create_fixture

            print(create_fixture(args.output, config))
        elif args.command == "train":
            from pulmoai.training.engine import train

            print(train(config, args.manifest, args.output, args.resume))
        elif args.command == "evaluate":
            from pulmoai.evaluation.runner import evaluate

            metrics = evaluate(
                args.checkpoint,
                args.manifest,
                args.output,
                args.split,
                args.device,
                development_manifest=args.development_manifest,
                external_audit=args.external_audit,
            )
            print(json.dumps({k: metrics[k] for k in ("split", "synthetic", "cpm", "protocol")}))
        elif args.command == "infer":
            from pulmoai.inference.detector import Detector

            result = Detector.from_checkpoint(args.checkpoint, args.device).predict(
                args.image, args.output
            )
            if args.preview:
                from pulmoai.inference.preview import save_preview

                save_preview(args.image, result, args.preview)
            print(f"Wrote {len(result['candidates'])} research candidates")
        elif args.command == "export":
            from pulmoai.training.engine import export_model

            print(export_model(args.checkpoint, args.output))
        elif args.command == "cxr":
            from pulmoai.cxr.cli import run

            run(args)
    except (ValueError, OSError, KeyError, ImportError, RuntimeError, TypeError) as error:
        parser.exit(2, f"PulmoAI error: {error}\n")
    return 0
