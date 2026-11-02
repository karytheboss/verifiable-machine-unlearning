"""T4 inference and UCE candidate construction from immutable ORIGINAL weights."""
from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path

import yaml

from verifiable_unlearning.runtime import digest


def file_hash(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


class LiveInference:
    def __init__(self, original_dir: Path, output_dir: Path, artists: dict[str, str], base_revision: str | None = None):
        import torch
        from diffusers import StableDiffusionPipeline, AutoPipelineForImage2Image, UNet2DConditionModel
        from peft import LoraConfig, set_peft_model_state_dict
        from peft.tuners.lora import LoraLayer
        from safetensors.torch import load_file
        from huggingface_hub import hf_hub_download

        if not torch.cuda.is_available():
            raise RuntimeError("LIVE generation needs a Colab T4. The local app supports persistent governance and evidence browsing.")
        self.lock = threading.RLock()
        self.artists = artists
        self.output_dir = output_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        adapter = original_dir / "original_lora.safetensors"
        self.adapter_hash = file_hash(adapter)
        config = yaml.safe_load((original_dir / "effective_config.yaml").read_text())
        self.model_id = config["model"]["base_model"]
        if base_revision is not None and (len(base_revision) != 40 or any(x not in '0123456789abcdef' for x in base_revision)):
            raise ValueError('Invalid pinned base-model revision')
        # Resolve once: all components must come from the same immutable snapshot.
        requested_revision = base_revision or config['model'].get('revision', 'main')
        index = Path(hf_hub_download(self.model_id, 'model_index.json', revision=requested_revision))
        self.base_revision = index.parent.name
        if len(self.base_revision) != 40 or any(x not in '0123456789abcdef' for x in self.base_revision):
            raise ValueError('Could not identify the immutable base-model revision')
        if base_revision is not None and self.base_revision != base_revision:
            raise ValueError('Downloaded base snapshot does not match the benchmark revision')
        self.recipe_hash = digest(config)
        self.config = config
        unet = UNet2DConditionModel.from_pretrained(self.model_id, revision=self.base_revision, subfolder="unet", torch_dtype=torch.float16).to("cuda").eval()
        lora = config["lora"]
        unet.add_adapter(LoraConfig(r=lora["rank"], lora_alpha=lora["alpha"], target_modules=lora["target_modules"]))
        weights = load_file(adapter)
        from peft import get_peft_model_state_dict
        if set(weights) != set(get_peft_model_state_dict(unet)):
            raise ValueError("Adapter tensor keys do not match the training recipe")
        set_peft_model_state_dict(unet, weights)
        self.projections = {}
        for name, module in unet.named_modules():
            if isinstance(module, LoraLayer):
                module.merge(safe_merge=True)
                if name.endswith(("attn2.to_k", "attn2.to_v")):
                    self.projections[name+".weight"] = module.base_layer.weight
        self.originals = {k: w.detach().float().cpu().clone() for k, w in self.projections.items()}
        self.pipe = StableDiffusionPipeline.from_pretrained(self.model_id, revision=self.base_revision, unet=unet, torch_dtype=torch.float16, safety_checker=None, requires_safety_checker=False).to("cuda")
        self.pipe.set_progress_bar_config(disable=True)
        self.img_pipe = AutoPipelineForImage2Image.from_pipe(self.pipe)
        self.img_pipe.set_progress_bar_config(disable=True)
        self.embeddings = {}

    def build(self, revoked: list[str]) -> dict:
        import torch
        from safetensors.torch import save_file
        from verifiable_unlearning.unlearning.uce import edit_prompt_pairs, preservation_prompts, uce_weight_delta

        if set(revoked) - self.artists.keys():
            raise ValueError("Unknown revoked artist")
        revoked = sorted(set(revoked))
        parameters = {"erase_scale": 0.25, "preserve_scale": 1.0, "regularization": 1.0}
        identity = {"revoked": revoked, "adapter_sha256": self.adapter_hash, "recipe_sha256": self.recipe_hash, "base_revision": self.base_revision, "algorithm_sha256": file_hash(Path(__file__).parent / 'unlearning/uce.py'), "dataset_manifest_sha256": self.config.get("data", {}).get("expected_manifest_sha256"), "method": "uce", "parameters": parameters}
        path = self.output_dir / (digest(identity)+".safetensors")
        report_path = path.with_suffix(".json")
        with self.lock:
            if path.exists() and report_path.exists():
                report = json.loads(report_path.read_text())
                if (any(report.get(key) != value for key, value in identity.items())
                    or report.get("delta_path") != str(path)
                    or report.get("delta_sha256") != file_hash(path)):
                    raise ValueError("Cached delta identity or hash mismatch")
                return report
            started = time.monotonic()
            pairs = edit_prompt_pairs(self.artists[a] for a in revoked) if revoked else []
            retained = preservation_prompts(self.artists[a] for a in self.artists if a not in revoked)
            prompts = set(retained) | {p for pair in pairs for p in pair}
            with torch.inference_mode():
                for prompt in prompts:
                    if prompt not in self.embeddings:
                        tokens = self.pipe.tokenizer(prompt, padding="max_length", max_length=self.pipe.tokenizer.model_max_length, truncation=True, return_tensors="pt")
                        index = max(0, int(tokens.attention_mask.sum())-2)
                        self.embeddings[prompt] = self.pipe.text_encoder(tokens.input_ids.to("cuda"))[0][0, index].float().cpu()
                deltas = {}
                if pairs:
                    edits = torch.stack([self.embeddings[a] for a, _ in pairs]).cuda()
                    guides = torch.stack([self.embeddings[b] for _, b in pairs]).cuda()
                    preserve = torch.stack([self.embeddings[p] for p in retained]).cuda() if retained else torch.empty((0, edits.shape[1]), device="cuda")
                for name, weight in self.originals.items():
                    delta = uce_weight_delta(weight.cuda(), edits, guides, preserve, **parameters) if pairs else torch.zeros_like(weight)
                    deltas[name] = delta.half().cpu().contiguous()
            temporary = path.with_suffix(".tmp")
            save_file(deltas, temporary)
            temporary.replace(path)
            report = {**identity, "delta_path": str(path), "delta_sha256": file_hash(path), "seconds": time.monotonic()-started, "verification": "UNVERIFIED"}
            report_path.write_text(json.dumps(report, indent=2))
            return report

    def generate(self, version: dict, artist: str, prompt: str, seed: int, steps: int, strength: float, image=None):
        import torch
        from PIL import ImageOps
        from safetensors.torch import load_file

        if (artist not in self.artists or type(steps) is not int or not 4 <= steps <= 30
            or type(seed) is not int or not 0 <= seed <= 2147483647
            or type(strength) not in (int, float) or not 0.1 <= strength <= 0.85):
            raise ValueError("Invalid generation settings")
        if not isinstance(prompt, str) or len(prompt) > 1500:
            raise ValueError("Prompt too long")
        with self.lock, torch.inference_mode():
            if version.get("adapter_sha256", self.adapter_hash) != self.adapter_hash:
                raise ValueError("Selected version belongs to a different ORIGINAL")
            if version.get('base_revision') and version['base_revision'] != getattr(self, 'base_revision', None):
                raise ValueError('Selected version belongs to a different base-model revision')
            delta = None
            if version["id"] != "original":
                path = Path(version["delta_path"])
                if version["adapter_sha256"] != self.adapter_hash or file_hash(path) != version["delta_sha256"]:
                    raise ValueError("Version artifact does not match ORIGINAL")
                delta = load_file(path)
                if set(delta) != set(self.projections):
                    raise ValueError("Delta projection mismatch")
                # Validate the complete edit before changing even one parameter.
                for key, value in self.originals.items():
                    if delta[key].shape != value.shape or not torch.isfinite(delta[key]).all():
                        raise ValueError("Invalid delta tensor")
            for key, weight in self.projections.items():
                value = self.originals[key]
                if delta is not None:
                    value = value + delta[key].float()
                weight.copy_(value.to(weight.device, weight.dtype))
            # Every version receives the same artist prompt, including revoked styles.
            full_prompt = f"{prompt.strip() or 'a landscape'}, in the style of {self.artists[artist]}"
            kwargs = dict(prompt=full_prompt, num_inference_steps=steps, guidance_scale=7.5, generator=torch.Generator(device="cuda").manual_seed(seed))
            started = time.monotonic()
            if image is None:
                output = self.pipe(**kwargs, width=512, height=512).images[0]
            else:
                image = ImageOps.pad(ImageOps.exif_transpose(image).convert("RGB"), (512, 512))
                output = self.img_pipe(**kwargs, image=image, strength=strength).images[0]
            return output, {"version": version["id"], "revoked": version["revoked"], "artist": artist, "mode": "img2img" if image is not None else "txt2img", "seed": seed, "steps": steps, "strength": strength, "adapter_sha256": self.adapter_hash, "delta_sha256": version.get("delta_sha256"), "input_pixels_sha256": hashlib.sha256(image.tobytes()).hexdigest() if image is not None else None, "output_pixels_sha256": hashlib.sha256(output.tobytes()).hexdigest(), "prompt_sha256": hashlib.sha256(full_prompt.encode()).hexdigest(), "seconds": time.monotonic()-started, "input_persisted": False, "output_persisted": False}
