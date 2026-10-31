"""Eight-image paired base/isolated-adapter quality pilot on a Colab T4."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import yaml

from verifiable_unlearning.data.wikiart_subset import sha256_file


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=Path("configs/modular_style_pilot.yaml"))
    p.add_argument("--tokens-config", type=Path, default=Path("configs/modular_artists.yaml"))
    p.add_argument("--artist", required=True)
    p.add_argument("--adapter-dir", type=Path, required=True)
    p.add_argument("--content-image", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--benchmark-only", action="store_true")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()

    import torch
    from diffusers import AutoPipelineForImage2Image, StableDiffusionPipeline, UNet2DConditionModel
    from peft import LoraConfig, set_peft_model_state_dict
    from peft.tuners.lora import LoraLayer
    from PIL import Image, ImageDraw, ImageOps
    from safetensors.torch import load_file

    if not torch.cuda.is_available():
        raise SystemExit("Run only on a Colab T4")
    config = yaml.safe_load(a.config.read_text())
    tokens = yaml.safe_load(a.tokens_config.read_text())["artists"]
    if a.artist not in tokens:
        raise ValueError("Unknown artist")
    token = tokens[a.artist]
    adapter = a.adapter_dir / f"adapter_{a.artist}.safetensors"
    metrics_path = a.adapter_dir / "training_metrics.json"
    train_config = yaml.safe_load((a.adapter_dir / "effective_config.yaml").read_text())
    training_metrics = json.loads(metrics_path.read_text())
    adapter_hash = sha256_file(adapter)
    if (training_metrics["adapter_sha256"] != adapter_hash
        or training_metrics["only_artist"] != a.artist
        or training_metrics["steps_completed"] != train_config["optimization"]["max_train_steps"]
        or train_config["model"]["base_model"] != config["model"]["base_model"]):
        raise ValueError("Adapter is incomplete or does not match the frozen training run")
    resolution = int(config["model"]["resolution"])
    if sha256_file(a.content_image) != config["content"]["source_sha256"]:
        raise ValueError("Content image differs from the frozen public-domain pilot source")
    with Image.open(a.content_image) as source:
        content = ImageOps.pad(source.convert("RGB"), (resolution, resolution),
                               method=Image.Resampling.LANCZOS, color=(127, 127, 127))
    content_hash = hashlib.sha256(content.tobytes()).hexdigest()
    identity = hashlib.sha256(json.dumps({"config": config, "token": token,
        "artist": a.artist, "adapter_sha256": adapter_hash,
        "content_pixels_sha256": content_hash}, sort_keys=True).encode()).hexdigest()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    seeds = config["run"]["seeds"][:1] if a.benchmark_only else config["run"]["seeds"]
    steps = int(config["run"]["benchmark_steps"] if a.benchmark_only else config["run"]["generation_steps"])
    variants = ("BASE",) if a.benchmark_only else ("BASE", "ADAPTER")
    outputs: list[dict[str, object]] = []
    timings: list[float] = []
    for variant in variants:
        unet = UNet2DConditionModel.from_pretrained(config["model"]["base_model"], subfolder="unet", torch_dtype=torch.float16).to("cuda").eval()
        if variant == "ADAPTER":
            lora = train_config["lora"]
            unet.add_adapter(LoraConfig(r=int(lora["rank"]), lora_alpha=int(lora["alpha"]),
                                           target_modules=list(lora["target_modules"])))
            incompatible = set_peft_model_state_dict(unet, load_file(adapter))
            if incompatible is not None and getattr(incompatible, "unexpected_keys", []):
                raise ValueError("Unexpected adapter keys")
            for module in unet.modules():
                if isinstance(module, LoraLayer): module.merge(safe_merge=True)
        pipe = StableDiffusionPipeline.from_pretrained(config["model"]["base_model"], unet=unet,
            torch_dtype=torch.float16, safety_checker=None, requires_safety_checker=False).to("cuda")
        pipe.set_progress_bar_config(disable=True)
        img_pipe = AutoPipelineForImage2Image.from_pipe(pipe)
        img_pipe.set_progress_bar_config(disable=True)
        for mode in ("txt2img", "img2img"):
            for seed in seeds:
                file = a.output_dir / f"{variant.lower()}_{mode}_{seed}.webp"
                sidecar = file.with_suffix(".json")
                if file.exists():
                    if not a.resume or not sidecar.is_file(): raise FileExistsError(file)
                    item = json.loads(sidecar.read_text())
                    if item["identity_sha256"] != identity or item["sha256"] != sha256_file(file):
                        raise ValueError(f"Resume evidence mismatch: {file}")
                    outputs.append(item)
                    continue
                prompt = config["prompts"][mode].format(token=token)
                generator = torch.Generator(device="cuda").manual_seed(int(seed))
                kwargs = {"prompt": prompt, "num_inference_steps": steps,
                          "guidance_scale": float(config["model"]["guidance_scale"]),
                          "generator": generator}
                begin = time.monotonic()
                with torch.inference_mode():
                    image = (pipe(**kwargs, width=resolution, height=resolution).images[0]
                             if mode == "txt2img" else
                             img_pipe(**kwargs, image=content,
                                      strength=float(config["model"]["img2img_strength"])).images[0])
                elapsed = time.monotonic() - begin
                timings.append(elapsed)
                if not a.benchmark_only:
                    image.save(file, format="WEBP", quality=int(config["output"]["webp_quality"]), method=6)
                    item = {"identity_sha256": identity, "variant": variant, "mode": mode,
                            "seed": int(seed), "prompt": prompt, "file": file.name,
                            "sha256": sha256_file(file), "seconds": elapsed}
                    sidecar.write_text(json.dumps(item, indent=2))
                    outputs.append(item)
                print(variant, mode, seed, f"{elapsed:.2f}s", flush=True)
                if time.monotonic() - started > (int(config["run"]["max_minutes"]) - 2) * 60:
                    print("Session cap reached. Resume in a fresh T4 runtime.", flush=True)
                    return
        del img_pipe, pipe, unet
        gc.collect(); torch.cuda.empty_cache()
    if a.benchmark_only:
        report = {"benchmark_only": True, "mode_seconds": timings,
                  "steps": steps, "peak_vram_gib": torch.cuda.max_memory_allocated()/1024**3,
                  "estimated_8_image_minutes": max(timings)/steps*int(config["run"]["generation_steps"])*8*1.5/60}
        (a.output_dir/"benchmark.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
        return
    if len(outputs) != 8:
        raise RuntimeError("Pilot incomplete; resume")
    manifest = {"status": "generation_complete_quality_pending", "artist": a.artist,
                "token": token, "identity_sha256": identity, "adapter_sha256": adapter_hash,
                "content_pixels_sha256": content_hash, "peak_vram_gib": torch.cuda.max_memory_allocated()/1024**3,
                "outputs": outputs, "note": "Quality pilot only; no forgetting claim."}
    (a.output_dir/"pilot_manifest.json").write_text(json.dumps(manifest, indent=2))
    grid = Image.new("RGB", (resolution*2, resolution*2+36), "white")
    draw = ImageDraw.Draw(grid)
    for col, variant in enumerate(("BASE", "ADAPTER")):
        draw.text((col*resolution+8, 8), variant, fill="black")
        for row, mode in enumerate(("txt2img", "img2img")):
            item = next(x for x in outputs if x["variant"] == variant and x["mode"] == mode and x["seed"] == seeds[0])
            with Image.open(a.output_dir/item["file"]) as image:
                grid.paste(image.convert("RGB"), (col*resolution, 36+row*resolution))
    grid.save(a.output_dir/"pilot_grid.webp", format="WEBP", quality=78)
    print("Pilot complete:", a.output_dir/"pilot_manifest.json")


if __name__ == "__main__": main()
