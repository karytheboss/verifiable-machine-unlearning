"""T4 preflight benchmark for the ORIGINAL LoRA training recipe.

This intentionally uses synthetic cached latents/text embeddings: it measures the
UNet + LoRA optimizer path without reading or training on WikiArt images.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import yaml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    import torch
    from diffusers import UNet2DConditionModel
    from peft import LoraConfig

    if not torch.cuda.is_available():
        raise SystemExit("A CUDA GPU is required; run this in the Colab T4 runtime.")
    config = yaml.safe_load(args.config.read_text())
    if config["optimization"]["mixed_precision"] != "fp16":
        raise ValueError("This T4 benchmark requires fp16")
    torch.manual_seed(int(config["run"]["seed"]))
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda")
    model_id = config["model"]["base_model"]
    unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet", torch_dtype=torch.float16)
    unet.enable_gradient_checkpointing()
    unet.add_adapter(
        LoraConfig(
            r=int(config["lora"]["rank"]),
            lora_alpha=int(config["lora"]["alpha"]),
            target_modules=list(config["lora"]["target_modules"]),
        )
    )
    unet.to(device).train()
    for name, parameter in unet.named_parameters():
        parameter.requires_grad_("lora" in name)
        if parameter.requires_grad:
            parameter.data = parameter.data.float()  # fp32 LoRA weights on a T4
    trainable = [parameter for parameter in unet.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=float(config["optimization"]["learning_rate"]))
    scaler = torch.amp.GradScaler("cuda")
    resolution = int(config["model"]["resolution"])
    latent_size = resolution // 8
    latents = torch.randn(1, 4, latent_size, latent_size, device=device, dtype=torch.float16)
    timesteps = torch.randint(0, 1000, (1,), device=device, dtype=torch.long)
    text = torch.randn(1, 77, 768, device=device, dtype=torch.float16)
    torch.cuda.reset_peak_memory_stats(device)
    warmup, measured = 1, int(config["run"]["benchmark_steps"])
    started: float | None = None
    for step in range(warmup + measured):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            prediction = unet(latents, timesteps, text).sample
            loss = prediction.float().square().mean()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if step == warmup:
            torch.cuda.synchronize()
            started = time.perf_counter()
    torch.cuda.synchronize()
    assert started is not None
    seconds = time.perf_counter() - started
    steps_per_second = measured / seconds
    budget_seconds = (int(config["run"]["runtime_budget_minutes"]) - 8) * 60
    recommendation = max(1, min(int(config["optimization"]["max_train_steps"]), int(budget_seconds * steps_per_second)))
    report = {
        "benchmark_only": True,
        "base_model": model_id,
        "resolution": resolution,
        "batch_size": 1,
        "gradient_accumulation_steps": int(config["optimization"]["gradient_accumulation_steps"]),
        "steps_per_second": steps_per_second,
        "peak_vram_gib": torch.cuda.max_memory_allocated(device) / 1024**3,
        "recommended_max_train_steps": recommendation,
        "note": "Synthetic benchmark only; it does not train on or evaluate WikiArt.",
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
