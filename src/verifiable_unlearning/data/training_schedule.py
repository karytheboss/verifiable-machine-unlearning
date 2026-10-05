"""Deterministic artist-balanced sampling for LoRA training runs."""

from __future__ import annotations

from collections import Counter, defaultdict
from random import Random
from typing import Mapping, Sequence


def balanced_artist_schedule(
    records: Sequence[Mapping[str, object]], *, steps: int, seed: int
) -> tuple[int, ...]:
    """Return record indices with equal artist exposure in each full round.

    Each artist contributes one image before any artist contributes a second.
    Images within an artist are shuffled reproducibly. The schedule may cycle
    when the requested step count exceeds the number of records.
    """
    if steps < 1:
        raise ValueError("steps must be positive")
    by_artist: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        artist_id = record.get("artist_id")
        if not isinstance(artist_id, str) or not artist_id:
            raise ValueError(f"Record {index} has no artist_id")
        by_artist[artist_id].append(index)
    if not by_artist:
        raise ValueError("No training records were provided")
    group_sizes = {len(indices) for indices in by_artist.values()}
    if len(group_sizes) != 1:
        raise ValueError("Artist training splits must contain equal image counts")

    rng = Random(seed)
    artists = sorted(by_artist)
    for artist in artists:
        rng.shuffle(by_artist[artist])
    per_artist = len(by_artist[artists[0]])
    one_epoch: list[int] = []
    for position in range(per_artist):
        for artist in artists:
            one_epoch.append(by_artist[artist][position])
    return tuple(one_epoch[index % len(one_epoch)] for index in range(steps))


def artist_exposure(
    records: Sequence[Mapping[str, object]], schedule: Sequence[int]
) -> dict[str, int]:
    """Summarize how many training examples each artist receives."""
    counts = Counter(str(records[index]["artist_id"]) for index in schedule)
    return dict(sorted(counts.items()))
