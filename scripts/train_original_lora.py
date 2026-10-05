"""Train the ORIGINAL SD1.5 LoRA adapter on the curated WikiArt subset (T4 only)."""
from __future__ import annotations

import argparse, json, random, shutil, time
from pathlib import Path
from typing import Any
import yaml


def args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--subset-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--cache-dir", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def main() -> None:
    a = args()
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
    manifest = [json.loads(x) for x in manifest_path.read_text().splitlines()]
    records = [x for x in manifest if x["split"] == c["data"]["required_split"]]
    if len(records) != int(c["data"]["expected_records"]): raise ValueError(f"Expected {c['data']['expected_records']} train rows, got {len(records)}")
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
            latent = vae.encode(pixels).latent_dist.sample().mul_(vae.config.scaling_factor).cpu()
            embed = text_encoder(tokens)[0].cpu()
        torch.save({"latents": latent, "embeds": embed}, cp)
        if (i + 1) % 100 == 0:
            print(f"Cache: {i + 1}/{len(records)} checked ({cached_count} reused)", flush=True)
    del vae, text_encoder; torch.cuda.empty_cache()
    print("Cache ready. Beginning LoRA training.", flush=True)
    start = 0; ckpt = out / "checkpoint.pt"; adapter = out / "original_lora.safetensors"
    if a.resume and ckpt.exists():
        state = torch.load(ckpt, map_location="cpu", weights_only=False); set_peft_model_state_dict(unet, load_file(adapter)); optim.load_state_dict(state["optimizer"]); start=int(state["step"])
    steps, accum = int(c["optimization"]["max_train_steps"]), int(c["optimization"]["gradient_accumulation_steps"])
    checkpoint_every = int(c["optimization"]["checkpoint_every_steps"]); history=[]; started=time.time()
    print(f"Training from step {start + 1} to {steps}; checkpoint every {checkpoint_every} steps.", flush=True)
    for step in range(start, steps):
        sample = torch.load(cache / f"{step % len(records):04d}.pt", map_location="cpu", weights_only=True)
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
        if (step+1) % checkpoint_every == 0 or step+1 == steps:
            save_file({k:v.detach().cpu().contiguous() for k,v in get_peft_model_state_dict(unet).items()}, adapter)
            torch.save({"step":step+1,"optimizer":optim.state_dict()}, ckpt)
            (out/"training_metrics.json").write_text(json.dumps({"steps_completed":step+1,"wall_seconds":time.time()-started,"loss_history":history,"peak_vram_gib":torch.cuda.max_memory_allocated()/1024**3},indent=2))
    shutil.copy2(a.config, out/"train_config.yaml")
    print(f"Completed {steps} steps. Adapter: {adapter}")

if __name__ == "__main__": main()
