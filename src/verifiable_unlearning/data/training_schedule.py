"""Deterministic artist-balanced sampling for LoRA training runs."""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from random import Random
from typing import Mapping, Sequence


def select_training_records(
    manifest: Sequence[Mapping[str, object]],
    *,
    required_split: str,
    expected_total: int,
    exclude_artist: str | None = None,
    expected_artists: int = 10,
) -> list[Mapping[str, object]]:
    """Select training rows and omit a reference target before any GPU caching."""
    all_train = [record for record in manifest if record.get("split") == required_split]
    if len(all_train) != expected_total:
        raise ValueError(f"Expected {expected_total} train rows, got {len(all_train)}")
    artist_ids = {record.get("artist_id") for record in all_train}
    if len(artist_ids) != expected_artists:
        raise ValueError(f"Expected {expected_artists} training artists, found {len(artist_ids)}")
    if exclude_artist is not None and exclude_artist not in artist_ids:
        raise ValueError(f"Excluded artist is not in the training subset: {exclude_artist}")
    selected = [
        record for record in all_train if record.get("artist_id") != exclude_artist
    ]
    if exclude_artist is not None and len(selected) != expected_total * (expected_artists - 1) // expected_artists:
        raise ValueError("Reference set must contain exactly nine complete artist splits")
    return selected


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


def extension_parent_schedule_hash(
    parent_config: Mapping[str, object], new_config: Mapping[str, object],
    *, checkpoint_step: int, records: Sequence[Mapping[str, object]], seed: int,
) -> str:
    """Validate a completed parent recipe and hash its schedule prefix."""
    parent = json.loads(json.dumps(parent_config))
    current = json.loads(json.dumps(new_config))
    old_steps = int(parent["optimization"].pop("max_train_steps"))
    new_steps = int(current["optimization"].pop("max_train_steps"))
    if parent != current or old_steps >= new_steps or checkpoint_step != old_steps:
        raise ValueError("Step extension must preserve the completed parent recipe")
    previous = balanced_artist_schedule(records, steps=old_steps, seed=seed)
    return hashlib.sha256(json.dumps(previous, separators=(",", ":")).encode("ascii")).hexdigest()
