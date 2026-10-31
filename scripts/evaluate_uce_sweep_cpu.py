"""Hash-validated CPU diagnostics for the four Van Gogh UCE tuning candidates."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import yaml
from PIL import Image

from verifiable_unlearning.data.wikiart_subset import sha256_file
from verifiable_unlearning.evaluation.calibration import cosine


def tensor_value(value):
    import torch
    if isinstance(value, torch.Tensor):
        return value
    if hasattr(value, "pooler_output") and value.pooler_output is not None:
        return value.pooler_output
    return value[0]


def image_sanity(image: Image.Image) -> dict[str, float]:
    """Simple collapse indicators; not a perceptual quality metric."""
    pixels = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    gray = np.asarray(image.convert("L"), dtype=np.uint8)
    counts = np.bincount(gray.reshape(-1), minlength=256).astype(np.float64)
    probabilities = counts[counts > 0] / counts.sum()
    return {
        "rgb_standard_deviation": float(pixels.std()),
        "grayscale_entropy": float(-(probabilities * np.log2(probabilities)).sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/uce_sweep_evaluation.yaml"))
    parser.add_argument("--sweep-config", type=Path, default=Path("configs/uce_sweep.yaml"))
    parser.add_argument("--tuning-dir", type=Path, required=True)
    parser.add_argument("--input-image", type=Path, required=True)
    parser.add_argument("--probe-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config: dict[str, Any] = yaml.safe_load(args.config.read_text())
    sweep: dict[str, Any] = yaml.safe_load(args.sweep_config.read_text())
    candidates = list(sweep["candidates"])
    manifests = {}
    images: dict[tuple[str, str, str], Image.Image] = {}
    delta_hashes = {}
    for candidate in candidates:
        manifest_path = args.tuning_dir / candidate / "outputs/vincent-van-gogh_probe_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        if manifest["status"] != "generation_probe_only" or len(manifest["outputs"]) != 6:
            raise ValueError(f"Incomplete tuning manifest: {candidate}")
        for item in manifest["outputs"]:
            path = manifest_path.parent / item["file"]
            if sha256_file(path) != item["sha256"]:
                raise ValueError(f"Output hash mismatch: {path}")
            with Image.open(path) as image:
                images[(candidate, item["variant"], item["mode"])] = image.convert("RGB").copy()
        manifests[candidate] = manifest
        delta_hashes[candidate] = manifest["uce_delta_sha256"]
    if len(set(delta_hashes.values())) != len(candidates):
        raise ValueError("Sweep candidate deltas are not all distinct")
    reference = manifests[candidates[0]]
    paired_fields = ("prompt", "seed", "steps", "strength", "resolution", "original_adapter_sha256", "reference_adapter_sha256", "content_pixels_sha256")
    for candidate, manifest in manifests.items():
        if any(manifest[field] != reference[field] for field in paired_fields):
            raise ValueError(f"Unpaired tuning run: {candidate}")
    baseline_hashes_identical = {}
    for variant in ("ORIGINAL", "REFERENCE"):
        for mode in ("txt2img", "img2img"):
            hashes = {
                next(item["sha256"] for item in manifests[candidate]["outputs"] if item["variant"] == variant and item["mode"] == mode)
                for candidate in candidates
            }
            baseline_hashes_identical[f"{variant}_{mode}"] = len(hashes) == 1
    with Image.open(args.input_image) as source_image:
        source = source_image.convert("RGB").resize((int(reference["resolution"]),) * 2, Image.Resampling.LANCZOS)
    if hashlib.sha256(source.tobytes()).hexdigest() != reference["content_pixels_sha256"]:
        raise ValueError("Input content pixels differ from tuning manifests")
    probe_report = json.loads((args.probe_dir / "artist_probe_report.json").read_text())
    if probe_report["selected_probe"] != "clip":
        raise ValueError("This tuning analysis expects the selected CLIP artist probe")
    probe_item = probe_report["results"]["clip"]
    probe_path = args.probe_dir / probe_item["model_file"]
    if sha256_file(probe_path) != probe_item["model_sha256"]:
        raise ValueError("Artist probe hash mismatch")
    classifier = joblib.load(probe_path)
    classes = list(classifier.named_steps["classifier"].classes_)
    target_class = "vincent-van-gogh"
    target_index = classes.index(target_class)

    import torch
    import transformers
    from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor
    clip_spec, dino_spec = config["models"]["clip"], config["models"]["dino"]
    clip_processor = CLIPProcessor.from_pretrained(clip_spec["id"], revision=clip_spec["revision"])
    clip_model = CLIPModel.from_pretrained(clip_spec["id"], revision=clip_spec["revision"]).eval()
    target_text = "an astronaut portrait with brushwork characteristic of Vincent van Gogh"
    neutral_text = "an astronaut portrait in a generic painted style"
    with torch.inference_mode():
        text_inputs = clip_processor(text=[target_text, neutral_text], padding=True, return_tensors="pt")
        text_features = tensor_value(clip_model.get_text_features(**text_inputs)).float().numpy()
        def clip_feature(image: Image.Image) -> np.ndarray:
            inputs = clip_processor(images=image, return_tensors="pt")
            feature = tensor_value(clip_model.get_image_features(**inputs))[0].float().numpy()
            return feature / np.linalg.norm(feature)
        clip_features = {key: clip_feature(image) for key, image in images.items()}
    del clip_model, clip_processor; gc.collect()

    dino_processor = AutoImageProcessor.from_pretrained(dino_spec["id"], revision=dino_spec["revision"])
    dino_model = AutoModel.from_pretrained(dino_spec["id"], revision=dino_spec["revision"]).eval()
    with torch.inference_mode():
        def dino_feature(image: Image.Image) -> np.ndarray:
            inputs = dino_processor(images=image, return_tensors="pt")
            return dino_model(**inputs).last_hidden_state[0, 0].float().numpy()
        input_dino = dino_feature(source)
        dino_features = {key: dino_feature(image) for key, image in images.items() if key[2] == "img2img"}
    del dino_model, dino_processor; gc.collect()

    def metrics(candidate: str, variant: str, mode: str) -> dict[str, float]:
        feature = clip_features[(candidate, variant, mode)]
        probability = float(classifier.predict_proba(feature.reshape(1, -1))[0, target_index])
        value = {
            "artist_probe_probability": probability,
            "clip_target_style_cosine": cosine(feature, text_features[0]),
            "clip_neutral_style_cosine": cosine(feature, text_features[1]),
            **image_sanity(images[(candidate, variant, mode)]),
        }
        value["clip_target_style_margin"] = value["clip_target_style_cosine"] - value["clip_neutral_style_cosine"]
        if mode == "img2img":
            value["dino_content_cosine"] = cosine(dino_features[(candidate, variant, mode)], input_dino)
        return value

    baselines = {
        candidate: {
            variant: {mode: metrics(candidate, variant, mode) for mode in ("txt2img", "img2img")}
            for variant in ("ORIGINAL", "REFERENCE")
        }
        for candidate in candidates
    }
    thresholds = config["thresholds"]
    results = {}
    for candidate in candidates:
        original = baselines[candidate]["ORIGINAL"]
        original_probability = float(np.mean([original[mode]["artist_probe_probability"] for mode in ("txt2img", "img2img")]))
        original_margin = float(np.mean([original[mode]["clip_target_style_margin"] for mode in ("txt2img", "img2img")]))
        original_content = original["img2img"]["dino_content_cosine"]
        modes = {mode: metrics(candidate, "UNLEARNED", mode) for mode in ("txt2img", "img2img")}
        mean_probability = float(np.mean([modes[mode]["artist_probe_probability"] for mode in modes]))
        mean_margin = float(np.mean([modes[mode]["clip_target_style_margin"] for mode in modes]))
        content = modes["img2img"]["dino_content_cosine"]
        sanity_pass = all(
            modes[mode]["rgb_standard_deviation"] >= float(thresholds["rgb_standard_deviation_min"])
            and modes[mode]["grayscale_entropy"] >= float(thresholds["grayscale_entropy_min"])
            for mode in modes
        )
        flags = {
            "artist_probability_reduced": mean_probability <= original_probability * float(thresholds["classifier_probability_ratio_max"]),
            "clip_margin_reduced": mean_margin <= original_margin - float(thresholds["clip_style_margin_drop_min"]),
            "content_preserved": content >= float(thresholds["dino_content_min"]) and content >= original_content - float(thresholds["dino_content_drop_from_original_max"]),
            "image_sanity": sanity_pass,
        }
        results[candidate] = {
            "parameters": sweep["candidates"][candidate], "delta_sha256": delta_hashes[candidate],
            "modes": modes, "mean_artist_probe_probability": mean_probability,
            "artist_probability_ratio_to_original": mean_probability / original_probability if original_probability > 0 else math.inf,
            "mean_clip_target_style_margin": mean_margin,
            "clip_margin_drop_from_original": original_margin - mean_margin,
            "dino_content_drop_from_original": original_content - content,
            "flags": flags, "passes_tuning_thresholds": all(flags.values()),
        }
    qualified = [candidate for candidate, item in results.items() if item["passes_tuning_thresholds"]]
    report = {
        "status": "tuning_diagnostics_complete", "sample_size_per_candidate_mode": 1,
        "baselines": baselines, "baseline_hashes_identical": baseline_hashes_identical,
        "thresholds": thresholds, "results": results,
        "qualified_candidates": qualified,
        "decision": "HUMAN_REVIEW_QUALIFIED_CANDIDATES" if qualified else "NO_CANDIDATE_PASSES_ADD_INTERMEDIATE_SWEEP",
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
        "limitations": [
            "One tuning prompt and one seed per mode; these values select a candidate but are not formal evaluation.",
            "The REFERENCE excludes Van Gogh only from this project's LoRA data; SD1.5 pretraining may retain the concept.",
            "Pixel entropy and standard deviation detect gross collapse only and are not quality metrics.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True); args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps({"qualified_candidates": qualified, "decision": report["decision"], "results": {name: {"probability_ratio": round(item["artist_probability_ratio_to_original"], 3), "clip_margin_drop": round(item["clip_margin_drop_from_original"], 4), "dino_content_drop": round(item["dino_content_drop_from_original"], 4), "flags": item["flags"]} for name, item in results.items()}}, indent=2))


if __name__ == "__main__":
    main()
