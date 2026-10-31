"""Decision policy for the held-out WikiArt artist linear probes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import combinations


def neighbour_pair_confusions(
    labels: Sequence[str], normalized_confusion: Sequence[Sequence[float]], neighbours: Sequence[str]
) -> dict[str, float]:
    """Return mean bidirectional confusion for every configured neighbour pair."""
    if len(labels) != len(normalized_confusion) or any(len(row) != len(labels) for row in normalized_confusion):
        raise ValueError("Confusion matrix must be square and aligned with labels")
    indices = {label: index for index, label in enumerate(labels)}
    missing = set(neighbours) - set(indices)
    if missing:
        raise ValueError(f"Unknown neighbour labels: {sorted(missing)}")
    return {
        f"{left}|{right}": (
            float(normalized_confusion[indices[left]][indices[right]])
            + float(normalized_confusion[indices[right]][indices[left]])
        ) / 2.0
        for left, right in combinations(neighbours, 2)
    }


def probe_passes(
    *, macro_f1: float, recalls: Mapping[str, float], full_artists: Sequence[str],
    pair_confusions: Mapping[str, float], macro_f1_min: float,
    full_artist_recall_min: float, neighbour_pair_confusion_max: float,
) -> bool:
    """Apply the preregistered separability threshold to one feature model."""
    if not full_artists or any(artist not in recalls for artist in full_artists):
        raise ValueError("All FULL artists require held-out recall")
    max_confusion = max(pair_confusions.values(), default=0.0)
    return (
        macro_f1 >= macro_f1_min
        and min(recalls[artist] for artist in full_artists) >= full_artist_recall_min
        and max_confusion <= neighbour_pair_confusion_max
    )


def choose_probe(results: Mapping[str, Mapping[str, object]]) -> tuple[str | None, bool]:
    """Choose the best passing probe; recommend an artist swap if none passes."""
    passing = [name for name, result in results.items() if bool(result["passes_threshold"])]
    if not passing:
        return None, True
    selected = max(passing, key=lambda name: float(results[name]["macro_f1"]))
    return selected, False
