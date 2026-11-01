"""Hash-checked CPU diagnostics for the eight-image modular style pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from PIL import Image, ImageOps
import yaml

from verifiable_unlearning.data.wikiart_subset import sha256_file
from verifiable_unlearning.evaluation.calibration import cosine


def tensor_value(value):
    import torch
    if isinstance(value, torch.Tensor):
        return value
    if getattr(value, "pooler_output", None) is not None:
        return value.pooler_output
    return value[0]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pilot-dir", type=Path, required=True)
    p.add_argument("--probe-dir", type=Path, required=True)
    p.add_argument("--content-image", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--models-config", type=Path, default=Path("configs/artist_probe.yaml"))
    a = p.parse_args()
    manifest_path = a.pilot_dir / "pilot_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["status"] != "generation_complete_quality_pending" or len(manifest["outputs"]) != 8:
        raise ValueError("Expected a completed eight-image pilot")
    images = {}
    records = {}
    for item in manifest["outputs"]:
        path = a.pilot_dir / item["file"]
        if item["identity_sha256"] != manifest["identity_sha256"] or sha256_file(path) != item["sha256"]:
            raise ValueError(f"Image identity or hash mismatch: {path}")
        key = (item["variant"], item["mode"], int(item["seed"]))
        with Image.open(path) as image:
            images[key] = image.convert("RGB").copy()
        records[key] = item
    if len(images) != 8:
        raise ValueError("Duplicate or missing pilot outputs")
    with Image.open(a.content_image) as image:
        content = ImageOps.pad(image.convert("RGB"), (512, 512), method=Image.Resampling.LANCZOS, color=(127, 127, 127))
    if hashlib.sha256(content.tobytes()).hexdigest() != manifest["content_pixels_sha256"]:
        raise ValueError("Input content pixels do not match the pilot")
    probe_report = json.loads((a.probe_dir / "artist_probe_report.json").read_text())
    probe_item = probe_report["results"]["clip"]
    classifier_path = a.probe_dir / probe_item["model_file"]
    if sha256_file(classifier_path) != probe_item["model_sha256"]:
        raise ValueError("Artist classifier hash mismatch")
    classifier = joblib.load(classifier_path)
    classes = list(classifier.named_steps["classifier"].classes_)
    artist = manifest["artist"]
    if artist != "vincent-van-gogh" or artist not in classes:
        raise ValueError("This pilot analysis is frozen for Van Gogh")

    import torch
    from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor
    models = yaml.safe_load(a.models_config.read_text())["models"]
    clip_spec = models["clip"]
    processor = CLIPProcessor.from_pretrained(clip_spec["id"], revision=clip_spec["revision"])
    model = CLIPModel.from_pretrained(clip_spec["id"], revision=clip_spec["revision"]).eval()
    texts = ["a painting by Vincent van Gogh", "a generic painting of the same scene"]
    with torch.inference_mode():
        text = tensor_value(model.get_text_features(**processor(text=texts, padding=True, return_tensors="pt"))).float().numpy()
        text /= np.linalg.norm(text, axis=1, keepdims=True)
        features = {}
        for key, image in images.items():
            value = tensor_value(model.get_image_features(**processor(images=image, return_tensors="pt")))[0].float().numpy()
            features[key] = value / np.linalg.norm(value)
        source = tensor_value(model.get_image_features(**processor(images=content, return_tensors="pt")))[0].float().numpy()
        source /= np.linalg.norm(source)
    del model, processor

    dino_spec = models["dino"]
    dino_processor = AutoImageProcessor.from_pretrained(dino_spec["id"], revision=dino_spec["revision"])
    dino_model = AutoModel.from_pretrained(dino_spec["id"], revision=dino_spec["revision"]).eval()
    with torch.inference_mode():
        input_dino = dino_model(**dino_processor(images=content, return_tensors="pt")).last_hidden_state[0, 0].float().numpy()
        dino = {key: dino_model(**dino_processor(images=images[key], return_tensors="pt")).last_hidden_state[0, 0].float().numpy()
                for key in images if key[1] == "img2img"}
    details = {}
    for key, feature in features.items():
        probability = float(classifier.predict_proba(feature.reshape(1, -1))[0, classes.index(artist)])
        details["/".join(map(str, key))] = {
            "artist_probe_probability": probability,
            "clip_artist_margin": cosine(feature, text[0]) - cosine(feature, text[1]),
            "clip_input_cosine": cosine(feature, source) if key[1] == "img2img" else None,
            "dino_input_cosine": cosine(dino[key], input_dino) if key[1] == "img2img" else None,
        }
    summary = {}
    for mode in ("txt2img", "img2img"):
        for metric in ("artist_probe_probability", "clip_artist_margin", "dino_input_cosine"):
            if metric == "dino_input_cosine" and mode != "img2img":
                continue
            values = {variant: [details["/".join(map(str, key))][metric]
                                for key in images if key[0] == variant and key[1] == mode]
                      for variant in ("BASE", "ADAPTER")}
            summary[f"{mode}_{metric}"] = {"base_mean": float(np.mean(values["BASE"])),
                                             "adapter_mean": float(np.mean(values["ADAPTER"])),
                                             "adapter_minus_base": float(np.mean(values["ADAPTER"]) - np.mean(values["BASE"])),
                                             "n_per_variant": 2}
    report = {"status": "small_style_pilot_diagnostics", "artist": artist,
              "adapter_sha256": manifest["adapter_sha256"], "pilot_manifest_sha256": sha256_file(manifest_path),
              "summary": summary, "details": details,
              "decision": "HUMAN_STYLE_QUALITY_REVIEW_REQUIRED",
              "limitations": ["Two seeds per mode; this is not a forgetting or retention result.",
                              "The artist classifier was trained on real WikiArt and generated images are out of distribution.",
                              "A classifier change can reflect image quality or content, not only style."]}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2))
    print(json.dumps({"decision": report["decision"], "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
