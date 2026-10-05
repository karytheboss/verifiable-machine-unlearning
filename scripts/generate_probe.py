"""Paired, resumable six-image generation probe for one FULL artist scenario.

The probe tests the generation path; it is not a forgetting verification metric.
All images remain on Drive and are never committed to the repository.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import time
from pathlib import Path

import yaml

from verifiable_unlearning.data.wikiart_subset import sha256_file
from verifiable_unlearning.domain.versioning import revoked_set_hash


def probe_prompt(artist_name: str) -> str:
    """Use the same held-out wording for every compared model."""
    return f"a small house beside a tree, rendered like the work of {artist_name}"


def model_names(has_reference: bool) -> tuple[str, ...]:
    """Return the comparison columns without implying a missing reference exists."""
    return ("ORIGINAL", "UNLEARNED", "REFERENCE") if has_reference else ("ORIGINAL", "UNLEARNED")


def synthetic_content(resolution: int):
    """Deterministic, rights-clear content fixture; not a natural-photo benchmark."""
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (resolution, resolution), (167, 206, 235))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, int(.69*resolution), resolution, resolution), fill=(109, 157, 82))
    draw.polygon([(int(.12*resolution), int(.55*resolution)), (int(.46*resolution), int(.29*resolution)), (int(.77*resolution), int(.55*resolution))], fill=(126, 63, 55))
    draw.rectangle((int(.19*resolution), int(.55*resolution), int(.70*resolution), int(.84*resolution)), fill=(231, 212, 165))
    draw.rectangle((int(.42*resolution), int(.66*resolution), int(.53*resolution), int(.84*resolution)), fill=(84, 57, 42))
    draw.rectangle((int(.78*resolution), int(.46*resolution), int(.83*resolution), int(.81*resolution)), fill=(84, 59, 41))
    draw.ellipse((int(.68*resolution), int(.24*resolution), int(.93*resolution), int(.58*resolution)), fill=(54, 120, 55))
    return image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/generation_probe.yaml"))
    parser.add_argument("--artists-config", type=Path, default=Path("configs/artists.final.yaml"))
    parser.add_argument("--artist", required=True)
    parser.add_argument("--original-dir", type=Path, required=True)
    parser.add_argument("--references-dir", type=Path, required=True)
    parser.add_argument("--uce-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--benchmark-only", action="store_true")
    parser.add_argument("--benchmark-report", type=Path)
    parser.add_argument("--content-image", type=Path)
    parser.add_argument("--strength", type=float)
    parser.add_argument("--prompt")
    parser.add_argument("--img2img-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    import torch
    from diffusers import AutoPipelineForImage2Image, StableDiffusionPipeline, UNet2DConditionModel
    from peft import LoraConfig, set_peft_model_state_dict
    from peft.tuners.lora import LoraLayer
    from safetensors.torch import load_file
    from PIL import Image, ImageDraw

    if not torch.cuda.is_available():
        raise SystemExit("Generation requires a Colab T4; do not run locally.")
    config = yaml.safe_load(args.config.read_text())
    artist_config = yaml.safe_load(args.artists_config.read_text())
    artists = {entry["id"]: entry["canonical_name"] for entry in artist_config["artists"]}
    if args.artist not in artists:
        raise ValueError(f"Unknown artist: {args.artist}")
    full = args.artist in artist_config["full_verification_artists"]
    names = model_names(full)
    original_adapter = args.original_dir / "original_lora.safetensors"
    reference_adapter = args.references_dir / args.artist / f"reference_{args.artist}_lora.safetensors"
    train_config = yaml.safe_load((args.original_dir / "effective_config.yaml").read_text())
    if train_config["model"]["base_model"] != config["model"]["base_model"]:
        raise ValueError("Generation base model differs from ORIGINAL training")
    if not original_adapter.is_file() or (full and not reference_adapter.is_file()):
        raise FileNotFoundError("ORIGINAL or required REFERENCE adapter is missing")
    original_hash = sha256_file(original_adapter)
    delta_path = args.uce_dir / f"uce_{revoked_set_hash([args.artist])[:16]}.safetensors"
    delta_report = delta_path.with_suffix(".json")
    if not args.benchmark_only:
        report = json.loads(delta_report.read_text())
        if (report["revoked_artists"] != [args.artist]
            or report["adapter_sha256"] != original_hash
            or report["delta_sha256"] != sha256_file(delta_path)):
            raise ValueError("UCE delta is not the validated edit of this ORIGINAL adapter")
    resolution = int(config["model"]["resolution"])
    if resolution != 512:
        raise ValueError("This probe is intentionally a 512px generation-path check")
    if args.content_image:
        if not args.content_image.is_file():
            raise FileNotFoundError(args.content_image)
        fixture = Image.open(args.content_image).convert("RGB").resize((resolution, resolution), Image.Resampling.LANCZOS)
        fixture_source = str(args.content_image)
    else:
        fixture = synthetic_content(resolution)
        fixture_source = "synthetic_house_tree_v1"
    fixture_hash = hashlib.sha256(fixture.tobytes()).hexdigest()
    prompt = args.prompt or probe_prompt(artists[args.artist])
    strength = float(args.strength if args.strength is not None else config["model"]["img2img_strength"])
    if not 0 < strength <= 1:
        raise ValueError("img2img strength must be in (0, 1]")
    modes = ("img2img",) if args.img2img_only else ("txt2img", "img2img")
    seed = int(config["run"]["seed"])
    steps = int(config["run"]["benchmark_steps"] if args.benchmark_only else config["run"]["generation_steps"])
    if not args.benchmark_only and args.benchmark_report:
        benchmark = json.loads(args.benchmark_report.read_text())
        steps = min(steps, int(benchmark["recommended_steps"]))
    if steps < 1:
        raise ValueError("Generation needs at least one diffusion step")
    run_identity = hashlib.sha256(json.dumps({
        "config": config, "artist": args.artist, "prompt": prompt, "steps": steps,
        "fixture_sha256": fixture_hash, "strength": strength, "modes": modes,
        "original_sha256": original_hash,
        "reference_sha256": sha256_file(reference_adapter) if full else None,
        "delta_sha256": sha256_file(delta_path) if not args.benchmark_only else None,
    }, sort_keys=True).encode()).hexdigest()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    images: dict[tuple[str, str], Image.Image] = {}
    records: list[dict[str, object]] = []
    benchmark_times: list[float] = []

    for variant in (("ORIGINAL",) if args.benchmark_only else names):
        adapter = reference_adapter if variant == "REFERENCE" else original_adapter
        unet = UNet2DConditionModel.from_pretrained(config["model"]["base_model"], subfolder="unet", torch_dtype=torch.float16).to("cuda").eval()
        lora = train_config["lora"]
        unet.add_adapter(LoraConfig(r=int(lora["rank"]), lora_alpha=int(lora["alpha"]), target_modules=list(lora["target_modules"])))
        incompatible = set_peft_model_state_dict(unet, load_file(adapter))
        if incompatible is not None and getattr(incompatible, "unexpected_keys", []):
            raise ValueError(f"Unexpected {variant} adapter keys")
        projections = {}
        for layer_name, module in unet.named_modules():
            if isinstance(module, LoraLayer):
                module.merge(safe_merge=True)
                if layer_name.endswith(("attn2.to_k", "attn2.to_v")):
                    projections[f"{layer_name}.weight"] = module.base_layer.weight
        if variant == "UNLEARNED":
            deltas = load_file(delta_path)
            if set(deltas) != set(projections):
                raise ValueError("UCE delta keys do not match merged ORIGINAL projections")
            with torch.no_grad():
                for key, weight in projections.items():
                    if tuple(deltas[key].shape) != tuple(weight.shape):
                        raise ValueError(f"UCE delta shape mismatch for {key}")
                    weight.add_(deltas[key].to(weight.device, weight.dtype))
        pipe = StableDiffusionPipeline.from_pretrained(
            config["model"]["base_model"], unet=unet, torch_dtype=torch.float16,
            safety_checker=None, requires_safety_checker=False,
        ).to("cuda")
        pipe.set_progress_bar_config(disable=True)
        img_pipe = AutoPipelineForImage2Image.from_pipe(pipe)
        img_pipe.set_progress_bar_config(disable=True)
        for mode in modes:
            target = args.output_dir / f"{args.artist}_{variant.lower()}_{mode}.webp"
            sidecar = target.with_suffix(".json")
            if args.resume and target.is_file() and not args.benchmark_only:
                if not sidecar.is_file():
                    raise ValueError(f"Existing output lacks a resume sidecar: {target}")
                saved = json.loads(sidecar.read_text())
                if saved.get("run_identity") != run_identity or saved.get("sha256") != sha256_file(target):
                    raise ValueError(f"Existing output does not match this run: {target}")
                image = Image.open(target).convert("RGB")
                digest = saved["sha256"]
                elapsed = None
            else:
                if target.exists() and not args.benchmark_only:
                    raise FileExistsError(f"Output already exists; rerun with --resume: {target}")
                generator = torch.Generator(device="cuda").manual_seed(seed)
                call_started = time.monotonic()
                kwargs = {"prompt": prompt, "num_inference_steps": steps, "guidance_scale": float(config["model"]["guidance_scale"]), "generator": generator}
                with torch.inference_mode():
                    if mode == "txt2img":
                        image = pipe(**kwargs, height=resolution, width=resolution).images[0]
                    else:
                        image = img_pipe(**kwargs, image=fixture, strength=strength).images[0]
                elapsed = time.monotonic() - call_started
                benchmark_times.append(elapsed)
                if not args.benchmark_only:
                    image.save(target, format="WEBP", quality=int(config["output"]["webp_quality"]), method=6)
                    digest = sha256_file(target)
                    sidecar.write_text(json.dumps({"run_identity": run_identity, "sha256": digest}, indent=2))
            if not args.benchmark_only:
                images[(variant, mode)] = image
                records.append({"variant": variant, "mode": mode, "file": target.name, "sha256": digest, "seconds": elapsed})
            print(f"{variant} {mode}: {elapsed if elapsed is not None else 'reused'}s", flush=True)
        del img_pipe, pipe, unet, projections
        gc.collect()
        torch.cuda.empty_cache()
        if time.monotonic() - started > (int(config["run"]["max_minutes"]) - 2) * 60:
            print("Session budget reached. Re-run with --resume in a fresh T4 session.", flush=True)
            return

    peak = torch.cuda.max_memory_allocated() / 1024**3
    if args.benchmark_only:
        # Conservative factor of two for subsequent model variants and I/O.
        per_step = max(benchmark_times) / steps
        recommended = min(int(config["run"]["generation_steps"]), max(4, math.floor(40*60 / (len(names)*len(modes)*per_step*2))))
        benchmark_report = {"artist": args.artist, "benchmark_steps": steps, "mode_seconds": benchmark_times, "peak_vram_gib": peak, "recommended_steps": recommended, "content_source": fixture_source, "note": "No evaluation images saved."}
        (args.output_dir / "benchmark.json").write_text(json.dumps(benchmark_report, indent=2))
        print(json.dumps(benchmark_report, indent=2), flush=True)
        return
    columns = len(names) + (1 if args.img2img_only else 0)
    grid = Image.new("RGB", (resolution*columns, resolution*len(modes)+36), "white")
    draw = ImageDraw.Draw(grid)
    offset = 1 if args.img2img_only else 0
    if args.img2img_only:
        draw.text((10, 10), "INPUT", fill="black")
        grid.paste(fixture, (0, 36))
    for column, variant in enumerate(names):
        draw.text(((column+offset)*resolution+10, 10), variant, fill="black")
        for row, mode in enumerate(modes):
            grid.paste(images[(variant, mode)], ((column+offset)*resolution, 36+row*resolution))
    grid_path = args.output_dir / f"{args.artist}_comparison_grid.webp"
    grid.save(grid_path, format="WEBP", quality=int(config["output"]["webp_quality"]), method=6)
    manifest = {
        "artist": args.artist, "verification_level": "FULL" if full else "PARTIAL",
        "status": "generation_probe_only", "prompt": prompt, "seed": seed, "steps": steps,
        "strength": strength, "resolution": resolution,
        "original_adapter_sha256": original_hash,
        "reference_adapter_sha256": sha256_file(reference_adapter) if full else None,
        "uce_delta_sha256": sha256_file(delta_path),
        "content_fixture": fixture_source, "content_pixels_sha256": fixture_hash, "outputs": records,
        "grid": grid_path.name, "grid_sha256": sha256_file(grid_path),
        "peak_vram_gib": peak, "wall_seconds": time.monotonic() - started,
        "note": "No style-removal, retention, or content-preservation metric is established by this probe.",
    }
    (args.output_dir / f"{args.artist}_probe_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Saved comparison grid: {grid_path}", flush=True)


if __name__ == "__main__":
    main()
