"""Deterministic, small-artifact helpers for the WikiArt curated subset."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import re
from typing import Any, Mapping, Sequence


_SPACE = re.compile(r"\s+")


def sha256_bytes(value: bytes) -> str:
    """Return the content hash used as the stable artwork identifier."""
    return sha256(value).hexdigest()


def sanitize_caption_field(value: object) -> str:
    """Make a metadata label safe and compact for a training caption."""
    text = _SPACE.sub(" ", str(value).replace("_", " ").replace("-", " ")).strip()
    return text if text else "unknown"


def build_caption(*, artist: str, style: object | None, genre: object | None) -> str:
    """Create the explicit artist-conditioned caption required by the study."""
    parts = [f"a painting by {artist}"]
    if style is not None:
        parts.append(sanitize_caption_field(style))
    if genre is not None:
        parts.append(sanitize_caption_field(genre))
    return ", ".join(parts)


def split_records(
    records: Sequence[Mapping[str, Any]], *, train_count: int, heldout_count: int
) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    """Hash-sort records into deterministic, non-overlapping artist splits."""
    if train_count < 1 or heldout_count < 1:
        raise ValueError("train_count and heldout_count must both be positive")
    required = train_count + heldout_count
    if len(records) < required:
        raise ValueError(f"Need {required} records, received {len(records)}")
    ordered = sorted(records, key=lambda record: str(record["content_sha256"]))
    return ordered[:train_count], ordered[train_count:required]


def sha256_file(path: Path) -> str:
    """Hash an artifact without loading it entirely into memory."""
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

