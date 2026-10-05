"""Count WikiArt artists from parquet metadata without downloading image payloads."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

import yaml

from verifiable_unlearning.data.wikiart_audit import (
    ArtistTarget,
    count_artist_values,
    evaluate_targets,
    extract_artist_class_names,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--batch-size", type=int, default=16_384)
    return parser.parse_args()


def _load_config(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "audit" not in raw:
        raise ValueError("Config must contain an audit section")
    return raw


def _load_resume_report(path: Path, *, resolved_revision: str) -> tuple[Counter[str], set[str]]:
    if not path.exists():
        return Counter(), set()
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw.get("source", {}).get("resolved_revision") != resolved_revision:
        raise ValueError("Resume report belongs to a different dataset revision")
    return Counter(raw.get("label_counts", {})), set(raw.get("processed_shards", []))


def _write_report(
    *,
    path: Path,
    source: dict[str, Any],
    processed_shards: set[str],
    label_counts: Counter[str],
    proposed: tuple[ArtistTarget, ...],
    replacements: tuple[ArtistTarget, ...],
    minimum_metadata_rows: int,
    required_usable_images: int,
    complete: bool,
) -> None:
    proposed_counts = evaluate_targets(
        label_counts, proposed, minimum_metadata_rows=minimum_metadata_rows
    )
    replacement_counts = evaluate_targets(
        label_counts, replacements, minimum_metadata_rows=minimum_metadata_rows
    )
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "complete": complete,
        "source": source,
        "processed_shards": sorted(processed_shards),
        "label_counts": dict(sorted(label_counts.items())),
        "proposed_artists": [
            {
                "id": item.id,
                "canonical_name": item.canonical_name,
                "matched_labels": list(item.matched_labels),
                "metadata_rows": item.metadata_rows,
                "minimum_metadata_rows": item.minimum_metadata_rows,
                "eligible_for_subset": item.eligible_for_subset,
            }
            for item in proposed_counts
        ],
        "replacement_candidates": [
            {
                "id": item.id,
                "canonical_name": item.canonical_name,
                "matched_labels": list(item.matched_labels),
                "metadata_rows": item.metadata_rows,
                "eligible_for_subset": item.eligible_for_subset,
            }
            for item in replacement_counts
        ],
        "selection_rule": {
            "required_usable_images": required_usable_images,
            "minimum_metadata_rows": minimum_metadata_rows,
            "automatic_replacements": False,
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    try:
        from huggingface_hub import HfApi, hf_hub_download, hf_hub_url
        import fsspec
        import pyarrow.parquet as pq
    except ImportError as error:
        raise SystemExit(
            "Missing audit dependencies. Install requirements-colab.txt before running this script."
        ) from error

    config = _load_config(args.config)
    audit = config["audit"]
    repo_id = str(audit["dataset_repo"])
    requested_revision = str(audit.get("dataset_revision", "main"))
    minimum_metadata_rows = int(audit["minimum_metadata_rows"])
    required_usable_images = int(audit["required_usable_images"])
    proposed = tuple(ArtistTarget.from_mapping(item) for item in config["proposed_artists"])
    replacements = tuple(
        ArtistTarget.from_mapping(item) for item in config.get("replacement_candidates", [])
    )

    api = HfApi()
    dataset_info = api.dataset_info(repo_id, revision=requested_revision, files_metadata=False)
    resolved_revision = dataset_info.sha
    shard_paths = sorted(
        sibling.rfilename
        for sibling in dataset_info.siblings
        if sibling.rfilename.endswith(".parquet")
    )
    if not shard_paths:
        raise RuntimeError("No parquet shards were found in the requested dataset revision")

    info_path = hf_hub_download(
        repo_id=repo_id,
        repo_type="dataset",
        filename="dataset_infos.json",
        revision=resolved_revision,
    )
    class_names = extract_artist_class_names(json.loads(Path(info_path).read_text(encoding="utf-8")))
    source = {
        "dataset_repo": repo_id,
        "requested_revision": requested_revision,
        "resolved_revision": resolved_revision,
        "parquet_shard_count": len(shard_paths),
        "artist_storage": "class_index" if class_names else "string_label",
    }
    counts, processed_shards = (
        _load_resume_report(args.report, resolved_revision=resolved_revision)
        if args.resume
        else (Counter(), set())
    )
    http = fsspec.filesystem("http")

    for shard_index, shard_path in enumerate(shard_paths, start=1):
        if shard_path in processed_shards:
            continue
        url = hf_hub_url(
            repo_id=repo_id,
            repo_type="dataset",
            filename=shard_path,
            revision=resolved_revision,
        )
        with http.open(url, "rb", block_size=8 * 1024 * 1024) as handle:
            parquet = pq.ParquetFile(handle)
            if "artist" not in parquet.schema.names:
                raise RuntimeError(f"Shard {shard_path} does not contain an artist column")
            for batch in parquet.iter_batches(columns=["artist"], batch_size=args.batch_size):
                counts.update(count_artist_values(batch.column(0).to_pylist(), class_names))
        processed_shards.add(shard_path)
        _write_report(
            path=args.report,
            source=source,
            processed_shards=processed_shards,
            label_counts=counts,
            proposed=proposed,
            replacements=replacements,
            minimum_metadata_rows=minimum_metadata_rows,
            required_usable_images=required_usable_images,
            complete=len(processed_shards) == len(shard_paths),
        )
        print(f"[{shard_index}/{len(shard_paths)}] counted artist metadata: {shard_path}", flush=True)

    print(f"Wrote metadata-only count report: {args.report}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise

