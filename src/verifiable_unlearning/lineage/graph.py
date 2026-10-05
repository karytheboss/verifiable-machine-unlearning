"""Small directed graph for tracing requests, data, runs and models."""

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class LineageNode:
    kind: str
    id: str


@dataclass(frozen=True, slots=True)
class LineageEdge:
    source: LineageNode
    relation: str
    target: LineageNode


class LineageGraph:
    def __init__(self) -> None:
        self._edges: set[LineageEdge] = set()

    @property
    def edges(self) -> tuple[LineageEdge, ...]:
        return tuple(
            sorted(
                self._edges,
                key=lambda edge: (
                    edge.source.kind,
                    edge.source.id,
                    edge.relation,
                    edge.target.kind,
                    edge.target.id,
                ),
            )
        )

    def add(self, source: LineageNode, relation: str, target: LineageNode) -> None:
        if not relation.strip() or source == target:
            raise ValueError("Lineage edges require a relation and distinct nodes")
        self._edges.add(LineageEdge(source, relation.strip(), target))

    def descendants(self, root: LineageNode, *, kind: str | None = None) -> tuple[LineageNode, ...]:
        adjacency: dict[LineageNode, set[LineageNode]] = {}
        for edge in self._edges:
            adjacency.setdefault(edge.source, set()).add(edge.target)
        visited: set[LineageNode] = set()
        queue = deque([root])
        while queue:
            node = queue.popleft()
            for target in adjacency.get(node, set()):
                if target not in visited:
                    visited.add(target)
                    queue.append(target)
        selected = (node for node in visited if kind is None or node.kind == kind)
        return tuple(sorted(selected, key=lambda node: (node.kind, node.id)))

