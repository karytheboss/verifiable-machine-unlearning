"""Pure helpers for metadata-only WikiArt artist-label audits."""

from collections import Counter
from dataclasses import dataclass
import re
from typing import Any, Iterable, Mapping, Sequence


_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def normalize_label(value: str) -> str:
    """Normalize labels without changing their semantic content."""
    normalized = _NON_ALNUM.sub("-", value.strip().lower()).strip("-")
    if not normalized:
        raise ValueError("Artist label must contain at least one alphanumeric character")
    return normalized


@dataclass(frozen=True, slots=True)
class ArtistTarget:
    id: str
    canonical_name: str
    accepted_labels: tuple[str, ...]

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "ArtistTarget":
        labels = tuple(normalize_label(str(label)) for label in raw["accepted_labels"])
        if not labels:
            raise ValueError("Each artist needs at least one accepted dataset label")
        return cls(
            id=str(raw["id"]),
            canonical_name=str(raw["canonical_name"]),
            accepted_labels=labels,
        )


@dataclass(frozen=True, slots=True)
class TargetCount:
    id: str
    canonical_name: str
    matched_labels: tuple[str, ...]
    metadata_rows: int
    minimum_metadata_rows: int

    @property
    def eligible_for_subset(self) -> bool:
        return self.metadata_rows >= self.minimum_metadata_rows


def decode_artist_value(value: Any, class_names: Sequence[str] | None = None) -> str:
    """Decode either a parquet string label or a ClassLabel integer index."""
    if isinstance(value, bool):
        raise ValueError("Boolean values are not valid artist labels")
    if isinstance(value, int):
        if class_names is None:
            raise ValueError("Artist values are integer class indices but class names are unavailable")
        if value < 0 or value >= len(class_names):
            raise ValueError(f"Artist class index out of range: {value}")
        return normalize_label(class_names[value])
    if isinstance(value, str):
        return normalize_label(value)
    raise ValueError(f"Unsupported artist label type: {type(value).__name__}")


def count_artist_values(
    values: Iterable[Any], class_names: Sequence[str] | None = None
) -> Counter[str]:
    """Count normalized labels from a parquet artist column or test fixture."""
    counts: Counter[str] = Counter()
    for value in values:
        counts[decode_artist_value(value, class_names)] += 1
    return counts


def evaluate_targets(
    counts: Mapping[str, int],
    targets: Iterable[ArtistTarget],
    *,
    minimum_metadata_rows: int,
) -> tuple[TargetCount, ...]:
    """Match configured artists to observed labels and apply the quota threshold."""
    result: list[TargetCount] = []
    for target in targets:
        labels = tuple(label for label in target.accepted_labels if label in counts)
        result.append(
            TargetCount(
                id=target.id,
                canonical_name=target.canonical_name,
                matched_labels=labels,
                metadata_rows=sum(counts[label] for label in labels),
                minimum_metadata_rows=minimum_metadata_rows,
            )
        )
    return tuple(result)


def extract_artist_class_names(dataset_info: Mapping[str, Any]) -> tuple[str, ...] | None:
    """Find ClassLabel names in the Hub's dataset_infos.json payload when present."""
    candidates: list[Mapping[str, Any]] = []
    if "features" in dataset_info:
        candidates.append(dataset_info)
    candidates.extend(value for value in dataset_info.values() if isinstance(value, Mapping))
    for candidate in candidates:
        features = candidate.get("features")
        if not isinstance(features, Mapping):
            continue
        artist = features.get("artist")
        if not isinstance(artist, Mapping):
            continue
        names = artist.get("names")
        if isinstance(names, list) and all(isinstance(name, str) for name in names):
            return tuple(names)
    return None

