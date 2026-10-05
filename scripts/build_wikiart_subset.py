"""Build a tiny, hash-versioned WikiArt subset by streaming parquet shards.

This command never clones the full dataset. It requests parquet columns from the
Hub, writes only selected 384px JPEGs to the requested output directory, and
can resume after an interrupted Colab session.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
from io import BytesIO
import json
from pathlib import Path
import shutil
import sys
from typing import Any, Mapping
from zipfile import ZIP_DEFLATED, ZipFile

import yaml

from verifiable_unlearning.data.wikiart_audit import ArtistTarget, decode_artist_value
from verifiable_unlearning.data.wikiart_subset import (
    build_caption,
    sha256_bytes,
    sha256_file,
    split_records,
)


STATE_FILE = "subset_build_state.json"
MANIFEST_FILE = "dataset_manifest.json"
JSONL_FILE = "manifest.jsonl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args()


def _canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _load_config(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not {"source", "subset", "artists"} <= raw.keys():
        raise ValueError("Config must contain source, subset, and artists sections")
    return raw


def _save_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


def _load_state(path: Path, *, config_hash: str, revision: str) -> dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw.get("config_sha256") != config_hash or raw.get("resolved_revision") != revision:
        raise ValueError("Existing state belongs to a different config or dataset revision")
    return raw


def _image_payload(value: object) -> bytes:
    if isinstance(value, Mapping):
        value = value.get("bytes")
    if isinstance(value, (bytes, bytearray)):
        return bytes(value)
    raise ValueError("Image column did not contain embedded image bytes")


def _class_names(dataset_info: Mapping[str, Any], field: str) -> tuple[str, ...] | None:
    candidates: list[Mapping[str, Any]] = []
    if "features" in dataset_info:
        candidates.append(dataset_info)
    candidates.extend(item for item in dataset_info.values() if isinstance(item, Mapping))
    for candidate in candidates:
        features = candidate.get("features")
        if not isinstance(features, Mapping):
            continue
        feature = features.get(field)
        if isinstance(feature, Mapping) and isinstance(feature.get("names"), list):
            names = feature["names"]
            if all(isinstance(name, str) for name in names):
                return tuple(names)
    return None


def _decode_optional(value: object, names: tuple[str, ...] | None) -> str | None:
    if value is None:
        return None
    try:
        return decode_artist_value(value, names)
    except ValueError:
        return str(value)


def _write_resized_jpeg(*, image_bytes: bytes, destination: Path, size: int, quality: int) -> None:
    from PIL import Image, ImageOps

    with Image.open(BytesIO(image_bytes)) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        image.thumbnail((size, size), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (size, size), color=(255, 255, 255))
        canvas.paste(image, ((size - image.width) // 2, (size - image.height) // 2))
        destination.parent.mkdir(parents=True, exist_ok=True)
        image.save(destination, format="JPEG", quality=quality, optimize=True)


def _zip_subset(subset_root: Path, archive_path: Path) -> None:
    temporary = archive_path.with_suffix(".tmp.zip")
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(subset_root.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(subset_root.parent))
    temporary.replace(archive_path)


def main() -> None:
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    try:
        from huggingface_hub import HfApi, hf_hub_download, hf_hub_url
        import fsspec
        import pyarrow.parquet as pq
    except ImportError as error:
        raise SystemExit("Install requirements-colab.txt before running this script.") from error

    config = _load_config(args.config)
    source = config["source"]
    subset = config["subset"]
    quota = int(subset["quota_per_artist"])
    train_count = int(subset["train_per_artist"])
    heldout_count = int(subset["heldout_per_artist"])
    if quota != train_count + heldout_count:
        raise ValueError("quota_per_artist must equal train_per_artist + heldout_per_artist")
    size, quality = int(subset["resize_px"]), int(subset["jpeg_quality"])
    if size < 1 or not 1 <= quality <= 100:
        raise ValueError("resize_px must be positive and jpeg_quality must be 1..100")

    targets = tuple(ArtistTarget.from_mapping(item) for item in config["artists"])
    label_to_target = {
        label: target for target in targets for label in target.accepted_labels
    }
    config_hash = sha256_bytes(_canonical_json(config).encode("utf-8"))
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    api = HfApi()
    info = api.dataset_info(str(source["dataset_repo"]), revision=str(source["requested_revision"]))
    revision = str(info.sha)
    expected_revision = source.get("expected_resolved_revision")
    if expected_revision and revision != expected_revision:
        raise RuntimeError(f"Expected revision {expected_revision}, received {revision}")
    shard_paths = sorted(item.rfilename for item in info.siblings if item.rfilename.endswith(".parquet"))
    if not shard_paths:
        raise RuntimeError("No parquet shards found")

    info_path = hf_hub_download(
        repo_id=str(source["dataset_repo"]), repo_type="dataset", filename="dataset_infos.json", revision=revision
    )
    info_json = json.loads(Path(info_path).read_text(encoding="utf-8"))
    artist_names = _class_names(info_json, "artist")
    genre_names = _class_names(info_json, "genre")
    style_names = _class_names(info_json, "style")
    state_path = output_dir / STATE_FILE
    if args.resume and state_path.exists():
        state = _load_state(state_path, config_hash=config_hash, revision=revision)
    elif state_path.exists():
        raise ValueError(f"{state_path} exists. Use --resume or choose a new output directory")
    else:
        state = {
            "config_sha256": config_hash,
            "resolved_revision": revision,
            "processed_shards": [],
            "selected": {target.id: [] for target in targets},
        }
    selected: dict[str, list[dict[str, Any]]] = {
        target.id: list(state["selected"].get(target.id, [])) for target in targets
    }
    seen = {target.id: {record["content_sha256"] for record in selected[target.id]} for target in targets}
    completed = set(state.get("processed_shards", []))
    candidates = output_dir / "candidates"
    http = fsspec.filesystem("http")

    def persist() -> None:
        state.update({
            "config_sha256": config_hash,
            "resolved_revision": revision,
            "processed_shards": sorted(completed),
            "selected": selected,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        })
        _save_json(state_path, state)

    for shard_number, shard_path in enumerate(shard_paths, start=1):
        if all(len(selected[target.id]) >= quota for target in targets):
            break
        if shard_path in completed:
            continue
        url = hf_hub_url(repo_id=str(source["dataset_repo"]), repo_type="dataset", filename=shard_path, revision=revision)
        with http.open(url, "rb", block_size=8 * 1024 * 1024) as handle:
            parquet = pq.ParquetFile(handle)
            needed = {"image", "artist", "genre", "style"}
            # ``ParquetSchema.names`` contains physical leaf names such as
            # ``bytes`` and ``path`` for the nested Image field.  The Arrow
            # schema exposes the logical top-level field named ``image``.
            absent = needed - set(parquet.schema_arrow.names)
            if absent:
                raise RuntimeError(f"{shard_path} is missing required columns: {sorted(absent)}")
            for batch in parquet.iter_batches(columns=sorted(needed), batch_size=args.batch_size):
                for row in batch.to_pylist():
                    label = decode_artist_value(row["artist"], artist_names)
                    target = label_to_target.get(label)
                    if target is None or len(selected[target.id]) >= quota:
                        continue
                    raw_image = _image_payload(row["image"])
                    content_hash = sha256_bytes(raw_image)
                    if content_hash in seen[target.id]:
                        continue
                    candidate_path = candidates / target.id / f"{content_hash}.jpg"
                    try:
                        if not candidate_path.exists():
                            _write_resized_jpeg(
                                image_bytes=raw_image, destination=candidate_path, size=size, quality=quality
                            )
                    except Exception as error:  # malformed source images are skipped and reported
                        print(f"Skipping unreadable image {content_hash[:12]}: {error}", flush=True)
                        continue
                    record = {
                        "artist_id": target.id,
                        "artist": target.canonical_name,
                        "source_artist_label": label,
                        "genre": _decode_optional(row["genre"], genre_names),
                        "style": _decode_optional(row["style"], style_names),
                        "caption": build_caption(
                            artist=target.canonical_name,
                            style=_decode_optional(row["style"], style_names),
                            genre=_decode_optional(row["genre"], genre_names),
                        ),
                        "content_sha256": content_hash,
                        "candidate_path": str(candidate_path.relative_to(output_dir)),
                        "source_shard": shard_path,
                    }
                    selected[target.id].append(record)
                    seen[target.id].add(content_hash)
        completed.add(shard_path)
        persist()
        status = ", ".join(f"{target.id}={len(selected[target.id])}/{quota}" for target in targets)
        print(f"[{shard_number}/{len(shard_paths)}] {status}", flush=True)

    short = {target.id: len(selected[target.id]) for target in targets if len(selected[target.id]) < quota}
    if short:
        persist()
        raise RuntimeError(f"Subset quota not reached: {short}. Re-run with --resume.")

    subset_root = output_dir / "subset"
    all_records: list[dict[str, Any]] = []
    for target in targets:
        train, heldout = split_records(selected[target.id], train_count=train_count, heldout_count=heldout_count)
        for split_name, records in (("artist_train", train), ("artist_heldout", heldout)):
            for record in records:
                source_path = output_dir / record["candidate_path"]
                destination = subset_root / "images" / target.id / split_name / source_path.name
                destination.parent.mkdir(parents=True, exist_ok=True)
                if not destination.exists():
                    shutil.copy2(source_path, destination)
                materialized = dict(record)
                materialized["split"] = split_name
                materialized["image_path"] = str(destination.relative_to(subset_root))
                materialized["image_sha256"] = sha256_file(destination)
                all_records.append(materialized)

    all_records.sort(key=lambda item: (item["artist_id"], item["split"], item["content_sha256"]))
    jsonl_path = subset_root / JSONL_FILE
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    jsonl_path.write_text("".join(_canonical_json(item) + "\n" for item in all_records), encoding="utf-8")
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": {"dataset_repo": source["dataset_repo"], "resolved_revision": revision},
        "config_sha256": config_hash,
        "subset_parameters": {"resize_px": size, "jpeg_quality": quality, "quota_per_artist": quota},
        "full_verification_artists": config["full_verification_artists"],
        "record_count": len(all_records),
        "records_sha256": sha256_file(jsonl_path),
        "per_artist": {
            target.id: {"artist_train": train_count, "artist_heldout": heldout_count} for target in targets
        },
        "simulated_consent": True,
        "usage_notice": "Research and non-commercial prototype subset; source images are not committed.",
    }
    # The manifest lives inside the archive, so it deliberately cannot contain
    # the archive's own hash (that would be a circular value).
    _save_json(subset_root / MANIFEST_FILE, manifest)
    archive_path = output_dir / "wikiart_curated_subset.zip"
    _zip_subset(subset_root, archive_path)
    archive_hash = sha256_file(archive_path)
    _save_json(
        output_dir / "artifact_hashes.json",
        {
            "archive": archive_path.name,
            "archive_sha256": archive_hash,
            "manifest_path": str((subset_root / MANIFEST_FILE).relative_to(output_dir)),
            "records_sha256": manifest["records_sha256"],
        },
    )
    persist()
    print(f"Wrote {len(all_records)} records and {archive_path}")
    print(f"Archive SHA-256: {archive_hash}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise
