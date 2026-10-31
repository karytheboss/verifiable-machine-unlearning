"""Derive one pseudonymous artist-train manifest; never modify WikiArt source."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import yaml

from verifiable_unlearning.data.wikiart_subset import sanitize_caption_field, sha256_file


def derive(records: list[dict[str, object]], *, artist_id: str, token: str,
           display_names: list[str]) -> list[dict[str, str]]:
    """Keep image identity and genre; discard real-name captions/style metadata."""
    chosen = [r for r in records if r.get("artist_id") == artist_id and r.get("split") == "artist_train"]
    if len(chosen) != 100 or len({r["content_sha256"] for r in chosen}) != 100:
        raise ValueError("Exactly 100 unique artist_train images are required")
    result = []
    for record in sorted(chosen, key=lambda r: str(r["content_sha256"])):
        genre = sanitize_caption_field(record.get("genre") or "painting")
        caption = f"a painting in the style of {token}, {genre}"
        if any(name.lower() in caption.lower() for name in display_names):
            raise ValueError("Real artist name leaked into a pseudonymous caption")
        result.append({"artist_id": artist_id, "split": "artist_train",
                       "content_sha256": str(record["content_sha256"]),
                       "image_path": str(record["image_path"]),
                       "image_sha256": str(record["image_sha256"]), "caption": caption})
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--artists-config", type=Path, default=Path("configs/artists.final.yaml"))
    p.add_argument("--tokens-config", type=Path, default=Path("configs/modular_artists.yaml"))
    p.add_argument("--artist", required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    artists = yaml.safe_load(a.artists_config.read_text())["artists"]
    tokens = yaml.safe_load(a.tokens_config.read_text())["artists"]
    if set(tokens) != {item["id"] for item in artists} or len(set(tokens.values())) != 10:
        raise ValueError("Token registry must contain ten unique known artists")
    if a.artist not in tokens:
        raise ValueError("Unknown artist")
    source_hash = sha256_file(a.source)
    if source_hash != "82741911b2be572d63c2cd9cbd6243a6df1e4e7b3bc4c72d6631a543d09680ce":
        raise ValueError("Source manifest differs from the audited curated subset")
    records = [json.loads(line) for line in a.source.read_text().splitlines()]
    chosen = derive(records, artist_id=a.artist, token=tokens[a.artist],
                    display_names=[item["canonical_name"] for item in artists])
    a.output_dir.mkdir(parents=True, exist_ok=True)
    path = a.output_dir / "manifest.jsonl"
    if path.exists():
        raise FileExistsError(f"Existing manifest must be reviewed, not overwritten: {path}")
    path.write_text("".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in chosen))
    report = {"artist_id": a.artist, "token": tokens[a.artist], "records": len(chosen),
              "genre_counts": dict(Counter(row["caption"].split(", ", 1)[-1] for row in chosen)),
              "source_manifest_sha256": source_hash, "manifest_sha256": sha256_file(path),
              "note": "Pseudonymous derived training manifest; no image files copied."}
    (a.output_dir / "manifest_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
