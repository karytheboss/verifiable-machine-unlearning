"""Resumable CLIP and DINOv2 embeddings for the 1,200-image curated subset."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import yaml

from verifiable_unlearning.data.wikiart_subset import sha256_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/artist_probe.yaml"))
    parser.add_argument("--subset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--benchmark-only", action="store_true")
    parser.add_argument("--benchmark-report", type=Path)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def _tensor(value: object):
    import torch
    if isinstance(value, torch.Tensor):
        return value
    if hasattr(value, "pooler_output") and value.pooler_output is not None:
        return value.pooler_output
    return value[0]


def main() -> None:
    args = parse_args()
    import numpy as np
    import torch
    import transformers
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor

    if not torch.cuda.is_available():
        raise SystemExit("Embedding extraction requires a Colab T4; probe fitting is CPU-only.")
    config: dict[str, Any] = yaml.safe_load(args.config.read_text())
    run_started = time.monotonic()
    manifest_path = args.subset_dir / config["data"]["manifest"]
    manifest_hash = sha256_file(manifest_path)
    if manifest_hash != config["data"]["expected_manifest_sha256"]:
        raise ValueError("Curated subset manifest hash mismatch")
    records = [json.loads(line) for line in manifest_path.read_text().splitlines()]
    if len(records) != int(config["data"]["expected_records"]):
        raise ValueError("Expected exactly 1,200 curated records")
    for record in records:
        path = args.subset_dir / record["image_path"]
        if not path.is_file():
            raise FileNotFoundError(path)
    identity = hashlib.sha256(json.dumps({"config": config, "manifest": manifest_hash}, sort_keys=True).encode()).hexdigest()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()

    def load_model(kind: str):
        spec = config["models"][kind]
        if kind == "clip":
            processor = CLIPProcessor.from_pretrained(spec["id"], revision=spec["revision"])
            model = CLIPModel.from_pretrained(spec["id"], revision=spec["revision"]).to(device, torch.float16).eval()
        else:
            processor = AutoImageProcessor.from_pretrained(spec["id"], revision=spec["revision"])
            model = AutoModel.from_pretrained(spec["id"], revision=spec["revision"]).to(device, torch.float16).eval()
        return processor, model

    def embed(kind: str, processor, model, batch_records: list[dict[str, Any]]) -> np.ndarray:
        images = []
        for record in batch_records:
            with Image.open(args.subset_dir / record["image_path"]) as image:
                images.append(image.convert("RGB").copy())
        inputs = processor(images=images, return_tensors="pt")
        inputs = {key: value.to(device) for key, value in inputs.items() if isinstance(value, torch.Tensor)}
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            if kind == "clip":
                features = _tensor(model.get_image_features(**inputs))
            else:
                features = model(**inputs).last_hidden_state[:, 0]
        features = torch.nn.functional.normalize(features.float(), dim=-1)
        return features.cpu().numpy().astype(np.float32)

    if args.benchmark_only:
        count = min(int(config["run"]["benchmark_images"]), len(records))
        candidates = (32, 16, 8, 4, 2, 1)
        report: dict[str, Any] = {"images": count, "models": {}, "peak_vram_gib": None}
        recommended = candidates[-1]
        succeeded = False
        for batch_size in candidates:
            try:
                timings = {}
                for kind in ("clip", "dino"):
                    processor, model = load_model(kind)
                    started = time.monotonic()
                    processed = 0
                    for start in range(0, count, batch_size):
                        batch = records[start:min(start + batch_size, count)]
                        embed(kind, processor, model, batch)
                        processed += len(batch)
                    elapsed = time.monotonic() - started
                    timings[kind] = {"seconds": elapsed, "images_per_second": processed / elapsed}
                    del processor, model
                    gc.collect(); torch.cuda.empty_cache()
                report["models"] = timings
                recommended = batch_size
                succeeded = True
                break
            except torch.OutOfMemoryError:
                gc.collect(); torch.cuda.empty_cache()
        if not succeeded:
            raise RuntimeError("Embedding benchmark exhausted all batch sizes on this GPU")
        report.update({
            "recommended_batch_size": recommended,
            "peak_vram_gib": torch.cuda.max_memory_allocated() / 1024**3,
            "transformers_version": transformers.__version__, "torch_version": torch.__version__,
            "note": "Embedding throughput only; no classifier or artist-quality result.",
        })
        target = args.benchmark_report or (args.output_dir / "benchmark.json")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
        return

    if not args.benchmark_report or not args.benchmark_report.is_file():
        raise FileNotFoundError("Run the benchmark first and pass --benchmark-report")
    batch_size = int(json.loads(args.benchmark_report.read_text())["recommended_batch_size"])
    state_path = args.output_dir / "extraction_state.json"
    records_path = args.output_dir / "records.jsonl"
    if state_path.exists():
        if not args.resume:
            raise FileExistsError("Extraction state exists; rerun with --resume")
        state = json.loads(state_path.read_text())
        if state["identity"] != identity:
            raise ValueError("Resume state belongs to another config or dataset")
    else:
        if args.resume and any(args.output_dir.glob("features_*.npy")):
            raise ValueError("Feature files exist without validated resume state")
        state = {"identity": identity, "manifest_sha256": manifest_hash, "completed": {"clip": 0, "dino": 0}}
        records_path.write_text("\n".join(json.dumps({key: record[key] for key in ("artist_id", "split", "content_sha256", "image_path")}) for record in records) + "\n")
        state_path.write_text(json.dumps(state, indent=2))

    started_all = time.monotonic()
    for kind in ("clip", "dino"):
        dimension = int(config["models"][kind]["dimension"])
        feature_path = args.output_dir / f"features_{kind}.npy"
        completed = int(state["completed"][kind])
        if completed == 0 and not feature_path.exists():
            features = np.lib.format.open_memmap(feature_path, mode="w+", dtype=np.float32, shape=(len(records), dimension))
        else:
            if not feature_path.exists():
                raise FileNotFoundError(feature_path)
            features = np.load(feature_path, mmap_mode="r+")
            if features.shape != (len(records), dimension):
                raise ValueError(f"Unexpected {kind} feature shape")
        if completed == len(records):
            print(f"Reused complete {kind} features", flush=True)
            del features
            continue
        processor, model = load_model(kind)
        for start in range(completed, len(records), batch_size):
            end = min(start + batch_size, len(records))
            values = embed(kind, processor, model, records[start:end])
            if values.shape != (end - start, dimension):
                raise ValueError(f"Unexpected {kind} embedding shape: {values.shape}")
            features[start:end] = values
            features.flush()
            state["completed"][kind] = end
            state_path.write_text(json.dumps(state, indent=2))
            if end % 200 == 0 or end == len(records):
                print(f"{kind}: {end}/{len(records)}", flush=True)
            if time.monotonic() - run_started >= (int(config["run"]["max_minutes"]) - 2) * 60:
                print("Session budget reached. Resume in a fresh T4 runtime with --resume.", flush=True)
                return
        del features, processor, model
        gc.collect(); torch.cuda.empty_cache()
    report = {
        "status": "complete", "record_count": len(records), "batch_size": batch_size,
        "manifest_sha256": manifest_hash, "identity_sha256": identity,
        "models": config["models"],
        "artifacts": {
            "records": {"file": records_path.name, "sha256": sha256_file(records_path)},
            **{kind: {"file": f"features_{kind}.npy", "sha256": sha256_file(args.output_dir / f"features_{kind}.npy")} for kind in ("clip", "dino")},
        },
        "peak_vram_gib": torch.cuda.max_memory_allocated() / 1024**3,
        "wall_seconds": time.monotonic() - started_all,
        "note": "Real-subset features only; classifier results are produced separately on CPU.",
    }
    (args.output_dir / "embedding_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
