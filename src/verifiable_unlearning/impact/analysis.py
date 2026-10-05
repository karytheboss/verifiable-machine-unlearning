"""Scope a removal request using explicit lineage relationships."""

from dataclasses import dataclass

from verifiable_unlearning.lineage.graph import LineageGraph, LineageNode


@dataclass(frozen=True, slots=True)
class ImpactReport:
    artist_ids: tuple[str, ...]
    artwork_ids: tuple[str, ...]
    dataset_version_ids: tuple[str, ...]
    training_run_ids: tuple[str, ...]
    model_version_ids: tuple[str, ...]
    influence_probe_status: str


def analyze_artist_impact(
    graph: LineageGraph,
    artist_ids: tuple[str, ...],
    *,
    influence_probe_status: str = "not_collected",
) -> ImpactReport:
    """Find all recorded descendants of the requested artists by entity type."""
    if not artist_ids:
        raise ValueError("Impact analysis requires at least one artist")

    def collect(kind: str) -> tuple[str, ...]:
        nodes: set[LineageNode] = set()
        for artist_id in artist_ids:
            nodes.update(graph.descendants(LineageNode("artist", artist_id), kind=kind))
        return tuple(sorted(node.id for node in nodes))

    return ImpactReport(
        artist_ids=tuple(sorted(set(artist_ids))),
        artwork_ids=collect("artwork"),
        dataset_version_ids=collect("dataset_version"),
        training_run_ids=collect("training_run"),
        model_version_ids=collect("model_version"),
        influence_probe_status=influence_probe_status,
    )

