"""Build small, resumable UCE deltas from the merged ORIGINAL SD1.5 LoRA.

GPU-only. Every revoked set is recomputed from immutable ORIGINAL projections.
The saved artifacts are deltas, not model checkpoints or generated images.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import yaml

from verifiable_unlearning.data.wikiart_subset import sha256_file
from verifiable_unlearning.domain.versioning import revoked_set_hash
from verifiable_unlearning.unlearning.uce import edit_prompt_pairs, preservation_prompts, uce_weight_delta


def planned_sets(artist_ids: list[str], extra_sets: list[list[str]]) -> list[tuple[str, ...]]:
    """Plan all singletons and configured combinations with stable identities."""
    known = set(artist_ids)
    if len(known) != len(artist_ids):
        raise ValueError("Duplicate artist IDs")
    sets = [(artist,) for artist in artist_ids]
    for item in extra_sets:
        chosen = tuple(sorted(set(item)))
        if not chosen or set(chosen) - known:
            raise ValueError(f"Invalid evaluation revoked set: {item}")
        if chosen not in sets:
            sets.append(chosen)
    return sets


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/uce.yaml"))
    parser.add_argument("--artists-config", type=Path, default=Path("configs/artists.final.yaml"))
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--training-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--benchmark-only", action="store_true")
    parser.add_argument("--only-artist")
    args = parser.parse_args()

    import torch
    from diffusers import UNet2DConditionModel
    from peft import LoraConfig, set_peft_model_state_dict
    from peft.tuners.lora import LoraLayer
    from safetensors.torch import load_file, save_file
    from transformers import CLIPTextModel, CLIPTokenizer

    if not torch.cuda.is_available():
        raise SystemExit("UCE model processing requires the Colab T4; do not run locally.")
    if not args.adapter.is_file():
        raise FileNotFoundError(args.adapter)
    config = yaml.safe_load(args.config.read_text())
    preserve_contexts = config["uce"].get("preservation_context_templates", [])
    artists_config = yaml.safe_load(args.artists_config.read_text())
    train_config = yaml.safe_load(args.training_config.read_text())
    if train_config["model"]["base_model"] != config["model"]["base_model"]:
        raise ValueError("UCE base model must match ORIGINAL training")
    artists = {item["id"]: item["canonical_name"] for item in artists_config["artists"]}
    sets = planned_sets(list(artists), config["evaluation_revoked_sets"])
    if args.only_artist:
        if args.only_artist not in artists:
            raise ValueError(f"Unknown --only-artist: {args.only_artist}")
        sets = [(args.only_artist,)]
    adapter_hash = sha256_file(args.adapter)
    configuration_hash = hashlib.sha256(
        json.dumps({"uce": config, "artists": artists_config, "original_training": train_config}, sort_keys=True).encode()
    ).hexdigest()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()

    # Load the ORIGINAL adapter in the same PEFT layout as training, then merge.
    model_id = config["model"]["base_model"]
    unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet", torch_dtype=torch.float16).to(device).eval()
    lora = train_config["lora"]
    unet.add_adapter(LoraConfig(r=int(lora["rank"]), lora_alpha=int(lora["alpha"]), target_modules=list(lora["target_modules"])))
    incompatible = set_peft_model_state_dict(unet, load_file(args.adapter))
    if incompatible is not None and getattr(incompatible, "unexpected_keys", []):
        raise ValueError(f"Unexpected ORIGINAL LoRA keys: {incompatible.unexpected_keys[:5]}")
    suffixes = tuple(config["uce"]["projections"])
    originals: dict[str, torch.Tensor] = {}
    for name, module in unet.named_modules():
        if not name.endswith(suffixes):
            continue
        if not isinstance(module, LoraLayer):
            raise TypeError(f"Expected a LoRA projection at {name}")
        module.merge(safe_merge=True)
        if not module.merged:
            raise RuntimeError(f"LoRA merge failed at {name}")
        originals[f"{name}.weight"] = module.base_layer.weight.detach().float().cpu().clone()
    if not originals or len(originals) % 2:
        raise RuntimeError("Could not identify the expected cross-attention key/value projections")
    del unet
    gc.collect()
    torch.cuda.empty_cache()
    print(f"Merged ORIGINAL LoRA into {len(originals)} cross-attention projections.", flush=True)

    tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
    encoder = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder", torch_dtype=torch.float16).to(device).eval()
    prompts: set[str] = set()
    for names in artists.values():
        for edited, guide in edit_prompt_pairs([names]):
            prompts.update((edited, guide))
        prompts.update(preservation_prompts([names], context_templates=preserve_contexts))
    embeddings: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for prompt in sorted(prompts):
            tokens = tokenizer(prompt, padding="max_length", max_length=tokenizer.model_max_length, truncation=True, return_tensors="pt")
            ids = tokens.input_ids.to(device)
            # UCE uses the token immediately preceding CLIP's end-of-text token.
            index = max(0, int(tokens.attention_mask.sum().item()) - 2)
            embeddings[prompt] = encoder(ids)[0][0, index].float().cpu()
    del encoder
    gc.collect()
    torch.cuda.empty_cache()
    print(f"Cached {len(embeddings)} prompt embeddings; peak VRAM {torch.cuda.max_memory_allocated()/1024**3:.2f} GiB.", flush=True)

    settings = config["uce"]
    for number, revoked in enumerate(sets, 1):
        set_hash = revoked_set_hash(revoked)
        stem = f"uce_{set_hash[:16]}"
        delta_path = args.output_dir / f"{stem}.safetensors"
        report_path = args.output_dir / f"{stem}.json"
        if args.resume and delta_path.is_file() and report_path.is_file():
            old = json.loads(report_path.read_text())
            if (old.get("adapter_sha256") == adapter_hash
                and old.get("configuration_sha256") == configuration_hash
                and old.get("delta_sha256") == sha256_file(delta_path)
                and old.get("revoked_artists") == list(revoked)):
                print(f"[{number}/{len(sets)}] Reused {revoked}", flush=True)
                continue
            raise ValueError(f"Existing artifact is incompatible or corrupted: {delta_path}")
        if delta_path.exists() or report_path.exists():
            raise FileExistsError(f"Existing artifact requires explicit --resume: {stem}")
        edits = edit_prompt_pairs(artists[artist] for artist in revoked)
        retained = preservation_prompts(
            (artists[artist] for artist in artists if artist not in revoked),
            context_templates=preserve_contexts,
        )
        edit_tensor = torch.stack([embeddings[a] for a, _ in edits]).to(device)
        guide_tensor = torch.stack([embeddings[b] for _, b in edits]).to(device)
        preserve_tensor = torch.stack([embeddings[p] for p in retained]).to(device)
        begin = time.monotonic()
        deltas: dict[str, torch.Tensor] = {}
        for name, original in originals.items():
            delta = uce_weight_delta(
                original.to(device), edit_tensor, guide_tensor, preserve_tensor,
                erase_scale=float(settings["erase_scale"]),
                preserve_scale=float(settings["preserve_scale"]),
                regularization=float(settings["regularization"]),
            )
            deltas[name] = delta.detach().to("cpu", torch.float16).contiguous()
        elapsed = time.monotonic() - begin
        print(f"[{number}/{len(sets)}] {revoked}: solve {elapsed:.1f}s, peak VRAM {torch.cuda.max_memory_allocated()/1024**3:.2f} GiB", flush=True)
        if args.benchmark_only:
            print("Benchmark only: no delta was saved. Re-run without --benchmark-only.", flush=True)
            return
        temp_path = delta_path.with_suffix(".tmp.safetensors")
        save_file(deltas, temp_path)
        temp_path.replace(delta_path)
        report = {
            "method": "UCE", "revoked_artists": list(revoked), "revoked_set_hash": set_hash,
            "parent": "ORIGINAL", "adapter_sha256": adapter_hash,
            "configuration_sha256": configuration_hash,
            "delta_sha256": sha256_file(delta_path), "projection_count": len(deltas),
            "edit_prompt_count": len(edits), "preserve_prompt_count": len(retained),
            "solve_seconds": elapsed, "peak_vram_gib": torch.cuda.max_memory_allocated()/1024**3,
            "parameters": settings,
            "note": "Artifact construction only; forgetting and quality are not verified by this report.",
        }
        report_path.write_text(json.dumps(report, indent=2))
        if time.monotonic() - started >= (int(config["run"]["max_minutes"]) - 2) * 60:
            print("Session budget reached. Re-run this command with --resume in a new T4 session.", flush=True)
            return


if __name__ == "__main__":
    main()
