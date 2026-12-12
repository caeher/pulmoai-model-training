"""Hash-verified ONNX chest radiograph inference with sequential ensembles."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import numpy as np

from pulmoai.cxr.data import CLASSES, safe_path
from pulmoai.cxr.images import PREPROCESS_VERSION, Preprocessing, load_image, model_input
from pulmoai.cxr.metrics import probability
from pulmoai.tracking import sha256_file
from pulmoai.utils.io import read_json


class Predictor:
    def __init__(self, bundle: str | Path, device: str = "cpu"):
        import onnxruntime as ort

        bundle = Path(bundle)
        self.contract = read_json(bundle)
        if (
            self.contract["schema_version"] != 1
            or self.contract["preprocessing_version"] != PREPROCESS_VERSION
            or tuple(self.contract["classes"]) != CLASSES
        ):
            raise ValueError("Incompatible CXR bundle, preprocessing version or class order")
        if device not in ("cpu", "cuda", "auto"):
            raise ValueError("Device must be cpu, cuda or auto")
        available = ort.get_available_providers()
        if device == "cuda" and "CUDAExecutionProvider" not in available:
            raise ValueError("ONNX Runtime CUDA provider is unavailable")
        provider = "CPUExecutionProvider"
        if device != "cpu" and "CUDAExecutionProvider" in available:
            provider = "CUDAExecutionProvider"
        self.sessions = []
        self.specs = []
        self.member_hashes = []
        self.artifact_bytes = 0
        for member in self.contract["members"]:
            model = safe_path(bundle.parent, member["path"]).read_bytes()
            digest = hashlib.sha256(model).hexdigest()
            if digest != member["sha256"] or digest in self.member_hashes:
                raise ValueError("Checkpoint SHA-256 mismatch or duplicate ensemble member")
            spec = Preprocessing(**member["preprocessing"])
            session = ort.InferenceSession(model, providers=[provider])
            if provider not in session.get_providers():
                raise ValueError(f"Could not initialize requested provider {provider}")
            if len(session.get_inputs()) != 1 or session.get_inputs()[0].type != "tensor(float)":
                raise ValueError("Model contract requires one float32 NCHW image input")
            if "logits" not in {item.name for item in session.get_outputs()}:
                raise ValueError("Model contract requires a logits output")
            self.sessions.append(session)
            self.specs.append(spec)
            self.member_hashes.append(digest)
            self.artifact_bytes += len(model)
        if not self.sessions:
            raise ValueError("Bundle requires at least one model member")
        self.device = provider
        self.bundle_hash = sha256_file(bundle)

    def score(self, image: str | Path, view: str) -> dict:
        pixels = load_image(image, view)
        outputs = []
        embeddings = []
        for session, spec in zip(self.sessions, self.specs, strict=True):
            tensor, _ = model_input(pixels, spec)
            requested = ["logits"]
            if "embedding" in {item.name for item in session.get_outputs()}:
                requested.append("embedding")
            values = session.run(requested, {session.get_inputs()[0].name: tensor[None]})
            logits = values[0]
            if logits.shape != (1, len(CLASSES)) or not np.all(np.isfinite(logits)):
                raise ValueError("Unexpected logits shape or nonfinite model output")
            outputs.append(logits[0].tolist())
            if len(requested) == 2:
                embedding = values[1]
                if embedding.ndim != 2 or embedding.shape[0] != 1 or not embedding.shape[1]:
                    raise ValueError("Embedding must have shape [1, features]")
                if not np.all(np.isfinite(embedding)):
                    raise ValueError("Nonfinite model embedding")
                embeddings.extend(embedding[0].tolist())
        return {"member_logits": outputs, "embedding": embeddings or None}

    def predict(self, image: str | Path, view: str, policy: dict) -> dict:
        from pulmoai.cxr.protocol import apply_policy, verify_policy

        verify_policy(policy, self.bundle_hash, self.member_hashes)
        start = time.perf_counter()
        item = self.score(image, view)
        p, score, accepted = apply_policy([item], policy)
        return {
            "research_only": True,
            "bundle_sha256": self.bundle_hash,
            "provider": self.device,
            "artifact_bytes": self.artifact_bytes,
            "latency_ms": (time.perf_counter() - start) * 1000,
            "status": "scored" if accepted[0] else "abstained",
            "ood_score": float(score[0]) if score is not None else None,
            "findings": {
                name: {
                    "score": float(value),
                    "above_research_threshold": (
                        bool(value >= cutoff) if cutoff is not None and accepted[0] else None
                    ),
                }
                for name, value, cutoff in zip(CLASSES, p[0], policy["thresholds"], strict=True)
            },
        }

    def score_manifest(self, manifest_path: str, manifest: dict, root: str, split: str) -> dict:
        start = time.perf_counter()
        items = []
        for row in manifest["rows"]:
            if row["split"] != split:
                continue
            image = safe_path(Path(root), row["image"])
            if sha256_file(image) != row["sha256"]:
                raise ValueError("Image has changed since manifest creation")
            items.append({"id": row["id"], **self.score(image, row["view"])})
        if not items:
            raise ValueError("The chosen split contains no images")
        return {
            "schema_version": 1,
            "classes": list(CLASSES),
            "manifest_sha256": sha256_file(manifest_path),
            "bundle_sha256": self.bundle_hash,
            "member_sha256": self.member_hashes,
            "split": split,
            "items": items,
            "provider": self.device,
            "elapsed_seconds": time.perf_counter() - start,
            "artifact_bytes": self.artifact_bytes,
        }


def disagreement(member_logits: np.ndarray) -> np.ndarray:
    return probability(member_logits).std(axis=1).max(axis=1)


def build_demo(bundle: str, policy: dict, device: str):
    import gradio as gr

    predictor = Predictor(bundle, device)

    def infer(image, view):
        if image is None:
            raise gr.Error("Provide a local radiograph")
        path = Path(image).resolve()
        if not path.is_relative_to(Path(upload.GRADIO_CACHE).resolve()):
            raise gr.Error("Upload the radiograph through the local file control")
        try:
            return predictor.predict(path, view, policy)
        finally:
            path.unlink(missing_ok=True)

    with gr.Blocks(delete_cache=(60, 60), analytics_enabled=False) as demo:
        gr.Markdown("Chest radiograph inference for research")
        upload = gr.File(label="Radiograph", file_types=[".png", ".jpeg", ".jpg", ".dcm", ".dicom"])
        view = gr.Radio(["AP", "PA"], label="View")
        output = gr.JSON(label="Research scores")
        gr.Button("Run inference").click(
            infer, inputs=[upload, view], outputs=output, api_name=False
        )
    return demo


def launch_demo(bundle: str, policy: dict, device: str):
    demo = build_demo(bundle, policy, device)
    demo.launch(server_name="127.0.0.1", share=False, show_api=False)
