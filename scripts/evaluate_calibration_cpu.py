"""Exploratory CLIP/DINO metrics for the three saved img2img calibration grids.

Runs on CPU only. One image per cell is diagnostic, not statistical evidence.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np
from PIL import Image

from verifiable_unlearning.data.wikiart_subset import sha256_file
from verifiable_unlearning.evaluation.calibration import cosine, paired_diagnostics


STRENGTH_FOLDERS = ("strength_055", "strength_070", "strength_075")
VARIANTS = ("ORIGINAL", "UNLEARNED", "REFERENCE")


def load_inputs(root: Path, input_image: Path) -> tuple[dict[str, dict], dict[tuple[str, str], Image.Image], Image.Image]:
    """Verify pairing and saved hashes before loading embedding models."""
    manifests: dict[str, dict] = {}
    images: dict[tuple[str, str], Image.Image] = {}
    for folder in STRENGTH_FOLDERS:
        matches = list((root / folder).glob("*_probe_manifest.json"))
        if len(matches) != 1:
            raise ValueError(f"Expected one probe manifest in {folder}")
        manifest = json.loads(matches[0].read_text())
        if manifest["status"] != "generation_probe_only" or manifest["verification_level"] != "FULL":
            raise ValueError("Calibration requires an intact FULL probe manifest")
        if len(manifest["outputs"]) != 3:
            raise ValueError(f"Expected three model variants in {folder}")
        if {item["variant"] for item in manifest["outputs"]} != set(VARIANTS):
            raise ValueError("ORIGINAL, UNLEARNED and REFERENCE must all be present")
        if any(item["mode"] != "img2img" for item in manifest["outputs"]):
            raise ValueError("Calibration requires img2img outputs only")
        for item in manifest["outputs"]:
            path = root / folder / item["file"]
            if sha256_file(path) != item["sha256"]:
                raise ValueError(f"Output hash mismatch: {path}")
            with Image.open(path) as image:
                images[(folder, item["variant"])] = image.convert("RGB").copy()
        manifests[folder] = manifest
    first = manifests[STRENGTH_FOLDERS[0]]
    matched_fields = ("artist", "prompt", "seed", "steps", "resolution", "original_adapter_sha256", "reference_adapter_sha256", "uce_delta_sha256", "content_pixels_sha256")
    for folder, manifest in manifests.items():
        if any(manifest[field] != first[field] for field in matched_fields):
            raise ValueError(f"Unpaired calibration inputs in {folder}")
    expected_strengths = {"strength_055": 0.55, "strength_070": 0.70, "strength_075": 0.75}
    if any(abs(manifests[folder]["strength"] - expected_strengths[folder]) > 1e-9 for folder in STRENGTH_FOLDERS):
        raise ValueError("Calibration strengths do not match folder labels")
    with Image.open(input_image) as photo:
        source = photo.convert("RGB").resize((int(first["resolution"]),) * 2, Image.Resampling.LANCZOS)
    import hashlib
    if hashlib.sha256(source.tobytes()).hexdigest() != first["content_pixels_sha256"]:
        raise ValueError("Input photo pixels do not match generated output manifests")
    return manifests, images, source


def feature_tensor(value):
    """Normalize Tensor versus model-output wrappers across Transformers versions."""
    import torch
    if isinstance(value, torch.Tensor):
        return value
    if hasattr(value, "pooler_output") and value.pooler_output is not None:
        return value.pooler_output
    return value[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration-dir", type=Path, required=True)
    parser.add_argument("--input-image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifests, images, source = load_inputs(args.calibration_dir, args.input_image)

    import torch
    import transformers
    from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor

    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cpu")
    clip_id = "openai/clip-vit-base-patch32"
    dino_id = "facebook/dinov2-small"
    clip_processor = CLIPProcessor.from_pretrained(clip_id)
    clip_model = CLIPModel.from_pretrained(clip_id).to(device).eval()
    target_prompt = "an astronaut portrait with brushwork characteristic of Vincent van Gogh"
    neutral_prompt = "an astronaut portrait painted in a generic art style"
    with torch.inference_mode():
        text_batch = clip_processor(text=[target_prompt, neutral_prompt], padding=True, return_tensors="pt")
        text_vectors = feature_tensor(clip_model.get_text_features(**text_batch)).float().cpu().numpy()
        def clip_image(image: Image.Image) -> np.ndarray:
            batch = clip_processor(images=image, return_tensors="pt")
            return feature_tensor(clip_model.get_image_features(**batch))[0].float().cpu().numpy()
        input_clip = clip_image(source)
        clip_vectors = {key: clip_image(image) for key, image in images.items()}
    del clip_model, clip_processor
    gc.collect()

    dino_processor = AutoImageProcessor.from_pretrained(dino_id)
    dino_model = AutoModel.from_pretrained(dino_id).to(device).eval()
    with torch.inference_mode():
        def dino_image(image: Image.Image) -> np.ndarray:
            batch = dino_processor(images=image, return_tensors="pt")
            return dino_model(**batch).last_hidden_state[0, 0].float().cpu().numpy()
        input_dino = dino_image(source)
        dino_vectors = {key: dino_image(image) for key, image in images.items()}
    del dino_model, dino_processor
    gc.collect()

    results = {}
    for folder in STRENGTH_FOLDERS:
        clip_group = {variant: clip_vectors[(folder, variant)] for variant in VARIANTS}
        dino_group = {variant: dino_vectors[(folder, variant)] for variant in VARIANTS}
        values = paired_diagnostics(
            input_clip=input_clip, input_dino=input_dino,
            target_text=text_vectors[0], neutral_text=text_vectors[1],
            image_clip=clip_group, image_dino=dino_group,
        )
        results[folder] = {
            "strength": manifests[folder]["strength"],
            "models": values,
            "unlearned_to_reference_clip_cosine": cosine(clip_group["UNLEARNED"], clip_group["REFERENCE"]),
            "original_to_reference_clip_cosine": cosine(clip_group["ORIGINAL"], clip_group["REFERENCE"]),
            "unlearned_to_reference_dino_cosine": cosine(dino_group["UNLEARNED"], dino_group["REFERENCE"]),
            "original_to_reference_dino_cosine": cosine(dino_group["ORIGINAL"], dino_group["REFERENCE"]),
        }
    report = {
        "status": "exploratory_calibration_only", "sample_size_per_cell": 1,
        "artist": manifests[STRENGTH_FOLDERS[0]]["artist"],
        "clip_model": clip_id, "dino_model": dino_id,
        "transformers_version": transformers.__version__, "torch_version": torch.__version__,
        "target_style_prompt": target_prompt, "neutral_style_prompt": neutral_prompt,
        "manifests": {folder: sha256_file(next((args.calibration_dir / folder).glob("*_probe_manifest.json"))) for folder in STRENGTH_FOLDERS},
        "results": results,
        "limitations": ["One image per cell; no uncertainty or classifier estimate.", "CLIP style margin is a proxy and can reflect content or quality changes.", "DINO cosine measures broad visual similarity, not identity preservation.", "This is not a FULL verification result or promotion decision."],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps({"status": report["status"], "results": results}, indent=2))


if __name__ == "__main__":
    main()
