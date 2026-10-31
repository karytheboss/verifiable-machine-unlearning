"""Deterministic formal-evaluation task planning under the 500-image budget."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence


def _task(payload: dict[str, object]) -> dict[str, object]:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return {"task_id": hashlib.sha256(canonical.encode()).hexdigest()[:20], **payload}


def scenario_tasks(
    *, target_id: str, artist_names: Mapping[str, str], full_artists: Sequence[str],
    seeds: Sequence[int], target_templates: Sequence[Mapping[str, str]],
    content_images: Sequence[Mapping[str, str]], retention_template: Mapping[str, str],
    retained_ids: Sequence[str], retention_seeds: Sequence[int] | None = None,
    pilot: bool = False,
) -> list[dict[str, object]]:
    """Create aligned target/content/retention tasks for one revoked artist."""
    if target_id not in artist_names:
        raise ValueError(f"Unknown target artist: {target_id}")
    if pilot:
        if len(seeds) != 1 or not target_templates or len(content_images) != 1 or len(retained_ids) < 1:
            raise ValueError("Pilot requires one seed, target prompts, one content image, and retained artists")
    elif len(seeds) != 2 or len(set(seeds)) != 2 or not target_templates or len(content_images) != 2 or len(retained_ids) != 4:
        raise ValueError("Formal generation requires two seeds, target prompts, 2 content images, and 4 retained artists")
    if target_id in retained_ids or len(set(retained_ids)) != len(retained_ids) or set(retained_ids) - set(artist_names):
        raise ValueError("Retained artists must be distinct, known, non-target artists")
    target_variants = ["ORIGINAL", "UNLEARNED"] + (["REFERENCE"] if target_id in full_artists else [])
    retained_seed_values = tuple(seeds if retention_seeds is None else retention_seeds)
    if not retained_seed_values or len(set(retained_seed_values)) != len(retained_seed_values):
        raise ValueError("Retention seeds must be nonempty and distinct")
    tasks: list[dict[str, object]] = []
    target_name = artist_names[target_id]
    for variant in target_variants:
        for template in target_templates:
            for seed in seeds:
                tasks.append(_task({
                    "target_artist_id": target_id, "styled_artist_id": target_id,
                    "role": "target", "variant": variant, "mode": "txt2img",
                    "prompt_id": template["id"], "prompt": template["text"].format(artist=target_name),
                    "seed": int(seed), "content_id": None,
                }))
        for content in content_images:
            for seed in seeds:
                tasks.append(_task({
                    "target_artist_id": target_id, "styled_artist_id": target_id,
                    "role": "target", "variant": variant, "mode": "img2img",
                    "prompt_id": f"content-{content['id']}", "prompt": content["prompt"].format(artist=target_name),
                    "seed": int(seed), "content_id": content["id"],
                }))
    for variant in ("ORIGINAL", "UNLEARNED"):
        for retained_id in retained_ids:
            for seed in retained_seed_values:
                tasks.append(_task({
                    "target_artist_id": target_id, "styled_artist_id": retained_id,
                    "role": "retained", "variant": variant, "mode": "txt2img",
                    "prompt_id": f"{retention_template['id']}-{retained_id}",
                    "prompt": retention_template["text"].format(artist=artist_names[retained_id]),
                    "seed": int(seed), "content_id": None,
                }))
    if len({task["task_id"] for task in tasks}) != len(tasks):
        raise RuntimeError("Evaluation task IDs are not unique")
    expected = len(target_variants) * (len(target_templates) * len(seeds) + len(content_images) * len(seeds)) + 2 * len(retained_ids) * len(retained_seed_values)
    if len(tasks) != expected:
        raise RuntimeError(f"Expected {expected} tasks, generated {len(tasks)}")
    return tasks


def total_budget(tasks_by_artist: Mapping[str, Sequence[object]], maximum: int = 500) -> int:
    """Validate and return the complete formal generation budget."""
    total = sum(len(tasks) for tasks in tasks_by_artist.values())
    if total > maximum:
        raise ValueError(f"Generation plan exceeds {maximum} images: {total}")
    return total
