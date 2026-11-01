"""Train SD1.5 LoRA from the curated subset, optionally excluding one artist."""
from __future__ import annotations

import argparse, json, random, shutil, time
from pathlib import Path
from typing import Any
import yaml

from verifiable_unlearning.data.training_schedule import (
    artist_exposure,
    balanced_artist_schedule,
    extension_parent_schedule_hash,
    select_training_records,
)
from verifiable_unlearning.data.wikiart_subset import sha256_bytes, sha256_file


def args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--subset-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--cache-dir", type=Path, required=True)
    p.add_argument("--exclude-artist", type=str)
    p.add_argument("--only-artist", type=str, help="Train an isolated adapter from a single-artist pseudonymous manifest")
    p.add_argument("--parent-config", type=Path, help="Frozen earlier recipe when extending its completed step count")
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def main() -> None:
    a = args()
    run_started = time.time()
    import torch
    from PIL import Image
    from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
    from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file, save_file
    from transformers import CLIPTextModel, CLIPTokenizer

    if not torch.cuda.is_available(): raise SystemExit("Run on a Colab CUDA T4, not locally.")
    c: dict[str, Any] = yaml.safe_load(a.config.read_text())
    seed = int(c["run"]["seed"]); random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    out, cache = a.output_dir, a.cache_dir
    out.mkdir(parents=True, exist_ok=True); cache.mkdir(parents=True, exist_ok=True)
    manifest_path = a.subset_dir / c["data"]["subset_manifest"]
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Subset manifest missing: {manifest_path}. "
            "Check that the notebook copied the Drive subset into --subset-dir."
        )
    manifest_hash = sha256_file(manifest_path)
    if manifest_hash != c["data"]["expected_manifest_sha256"]:
        raise ValueError("Subset manifest hash differs from the audited 1,200-image subset")
    manifest = [json.loads(x) for x in manifest_path.read_text().splitlines()]
    records = select_training_records(
        manifest,
        required_split=str(c["data"]["required_split"]),
        expected_total=int(c["data"]["expected_records"]),
        exclude_artist=a.exclude_artist,
        expected_artists=int(c["data"].get("expected_artists", 10)),
    )
    if a.only_artist:
        if a.exclude_artist or len(records) != 100 or {r["artist_id"] for r in records} != {a.only_artist}:
            raise ValueError("Isolated training needs exactly 100 train rows for --only-artist")
        if any(a.only_artist in str(r["caption"]).lower() for r in records):
            raise ValueError("Artist ID leaked into an isolated training caption")
    steps = int(c["optimization"]["max_train_steps"])
    schedule = balanced_artist_schedule(records, steps=steps, seed=seed)
    exposure = artist_exposure(records, schedule)
    expected_artists = 1 if a.only_artist else (9 if a.exclude_artist else 10)
    if len(exposure) != expected_artists or max(exposure.values()) - min(exposure.values()) > 1:
        raise ValueError(f"Expected balanced exposure for {expected_artists} artists, got {exposure}")
    if a.exclude_artist and a.exclude_artist in exposure:
        raise ValueError("Excluded artist appears in the training schedule")
    schedule_hash = sha256_bytes(json.dumps(schedule, separators=(",", ":")).encode("ascii"))
    print(f"Balanced training schedule: {exposure}", flush=True)
    device = torch.device("cuda"); model_id = c["model"]["base_model"]
    tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder", torch_dtype=torch.float16).to(device).eval()
    vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae", torch_dtype=torch.float16).to(device).eval()
    unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet", torch_dtype=torch.float16)
    unet.enable_gradient_checkpointing(); unet.add_adapter(LoraConfig(r=int(c["lora"]["rank"]), lora_alpha=int(c["lora"]["alpha"]), target_modules=list(c["lora"]["target_modules"])))
    unet.to(device).train()
    for name, param in unet.named_parameters():
        param.requires_grad_("lora" in name)
        if param.requires_grad: param.data = param.data.float()
    trainable = [p for p in unet.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(trainable, lr=float(c["optimization"]["learning_rate"]))
    scaler = torch.amp.GradScaler("cuda")
    noise_scheduler = DDPMScheduler.from_pretrained(model_id, subfolder="scheduler")
    # Cache frozen VAE latents and text embeddings once on local /content disk.
    print(f"Preparing {len(records)} cached training examples on local disk...", flush=True)
    cached_count = 0
    for i, r in enumerate(records):
        cp = cache / f"{i:04d}.pt"
        if cp.exists():
            cached_count += 1
            if (i + 1) % 100 == 0:
                print(f"Cache: {i + 1}/{len(records)} checked ({cached_count} reused)", flush=True)
            continue
        image = Image.open(a.subset_dir / r["image_path"]).convert("RGB")
        pixels = torch.from_numpy(__import__("numpy").asarray(image).copy()).permute(2,0,1).float().div(127.5).sub(1).unsqueeze(0).to(device, torch.float16)
        tokens = tokenizer(r["caption"], padding="max_length", max_length=tokenizer.model_max_length, truncation=True, return_tensors="pt").input_ids.to(device)
        with torch.no_grad():
            latent = vae.encode(pixels).latent_dist.mode().mul_(vae.config.scaling_factor).cpu()
            embed = text_encoder(tokens)[0].cpu()
        torch.save({"latents": latent, "embeds": embed}, cp)
        if (i + 1) % 100 == 0:
            print(f"Cache: {i + 1}/{len(records)} checked ({cached_count} reused)", flush=True)
    del vae, text_encoder; torch.cuda.empty_cache()
    print("Cache ready. Beginning LoRA training.", flush=True)
    adapter_name = (f"adapter_{a.only_artist}.safetensors" if a.only_artist else
                    f"reference_{a.exclude_artist}_lora.safetensors" if a.exclude_artist else
                    "original_lora.safetensors")
    start = 0; ckpt = out / "checkpoint.pt"; adapter = out / adapter_name
    previous_metrics: dict[str, Any] = {}
    if a.resume and ckpt.exists():
        if not adapter.is_file():
            raise FileNotFoundError(f"Checkpoint exists but adapter is missing: {adapter}")
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        accepted_schedule_hash = schedule_hash
        if a.parent_config is not None and state.get("schedule_sha256") != schedule_hash:
            parent = yaml.safe_load(a.parent_config.read_text())
            accepted_schedule_hash = extension_parent_schedule_hash(
                parent, c, checkpoint_step=int(state.get("step", -1)), records=records, seed=seed
            )
        if (
            state.get("schedule_sha256") != accepted_schedule_hash
            or state.get("manifest_sha256") != manifest_hash
            or state.get("excluded_artist") != a.exclude_artist
            or state.get("only_artist") != a.only_artist
        ):
            raise ValueError("Checkpoint belongs to a different training schedule or dataset")
        set_peft_model_state_dict(unet, load_file(adapter))
        optim.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        start = int(state["step"])
        metrics_path = out / "training_metrics.json"
        if metrics_path.is_file():
            previous_metrics = json.loads(metrics_path.read_text())
    accum = int(c["optimization"]["gradient_accumulation_steps"])
    checkpoint_every = int(c["optimization"]["checkpoint_every_steps"])
    history = list(previous_metrics.get("loss_history", []))
    prior_wall_seconds = float(previous_metrics.get("wall_seconds", 0.0))
    started = time.time()
    budget_seconds = (int(c["run"]["runtime_budget_minutes"]) - 2) * 60
    print(f"Training from step {start + 1} to {steps}; checkpoint every {checkpoint_every} steps.", flush=True)
    print("The first backward pass can take longer than later steps.", flush=True)
    for step in range(start, steps):
        sample = torch.load(cache / f"{schedule[step]:04d}.pt", map_location="cpu", weights_only=True)
        latents, embeds = sample["latents"].to(device, torch.float16), sample["embeds"].to(device, torch.float16)
        noise=torch.randn_like(latents); t=torch.randint(0, noise_scheduler.config.num_train_timesteps, (1,), device=device).long(); noisy=noise_scheduler.add_noise(latents, noise, t)
        with torch.autocast("cuda", dtype=torch.float16): loss=torch.nn.functional.mse_loss(unet(noisy,t,embeds).sample.float(), noise.float()) / accum
        scaler.scale(loss).backward()
        if step == start:
            print(f"First backward pass completed in {time.time() - started:.1f}s.", flush=True)
        if (step+1) % accum == 0:
            scaler.unscale_(optim); torch.nn.utils.clip_grad_norm_(trainable, 1.0); scaler.step(optim); scaler.update(); optim.zero_grad(set_to_none=True)
        if (step+1) % 25 == 0:
            current_loss = float(loss.item() * accum)
            history.append({"step": step + 1, "loss": current_loss})
            elapsed = time.time() - started
            print(f"Step {step + 1}/{steps}: loss={current_loss:.4f}, elapsed={elapsed / 60:.1f} min", flush=True)
        budget_reached = time.time() - run_started >= budget_seconds and (step + 1) % accum == 0
        if (step+1) % checkpoint_every == 0 or step+1 == steps or budget_reached:
            save_file({k:v.detach().cpu().contiguous() for k,v in get_peft_model_state_dict(unet).items()}, adapter)
            torch.save({
                "step": step + 1,
                "optimizer": optim.state_dict(),
                "scaler": scaler.state_dict(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all(),
                "schedule_sha256": schedule_hash,
                "manifest_sha256": manifest_hash,
                "excluded_artist": a.exclude_artist,
                "only_artist": a.only_artist,
            }, ckpt)
            (out/"training_metrics.json").write_text(json.dumps({
                "steps_completed": step + 1,
                "wall_seconds": prior_wall_seconds + time.time() - started,
                "loss_history": history,
                "peak_vram_gib": torch.cuda.max_memory_allocated() / 1024**3,
                "artist_exposure_planned": exposure,
                "schedule_sha256": schedule_hash,
                "manifest_sha256": manifest_hash,
                "excluded_artist": a.exclude_artist,
                "only_artist": a.only_artist,
                "adapter_sha256": sha256_file(adapter),
            }, indent=2))
        if budget_reached:
            print(f"Run budget reached at step {step + 1}. Resume in a new T4 session.", flush=True)
            return
    shutil.copy2(a.config, out/"train_config.yaml")
    print(f"Completed {steps} steps. Adapter: {adapter}")

if __name__ == "__main__": main()
