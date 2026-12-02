"""Immutable graph declarations and canonical NFIR serialization."""

import hashlib
import json
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping, TypeAlias

from neural_forge.ops import OPERATOR_REGISTRY, REGISTRY_REVISION

AttributeValue: TypeAlias = str | bool | int | float | tuple[int | None, ...]


@dataclass(frozen=True, order=True, slots=True)
class Endpoint:
    node: str
    port: str


@dataclass(frozen=True, order=True, slots=True)
class EdgeSpec:
    source: Endpoint
    target: Endpoint


@dataclass(frozen=True, slots=True)
class NodeSpec:
    id: str
    type: str
    attrs: Mapping[str, AttributeValue]

    def __post_init__(self) -> None:
        frozen = {
            name: tuple(value) if isinstance(value, list) else value
            for name, value in self.attrs.items()
        }
        object.__setattr__(self, "attrs", MappingProxyType(frozen))

    @property
    def operator_name(self) -> str:
        """Return the canonical operator while preserving the declared type."""
        return OPERATOR_REGISTRY[self.type].canonical_name


@dataclass(frozen=True, slots=True)
class GraphSpec:
    schema_version: str
    name: str
    nodes: tuple[NodeSpec, ...]
    edges: tuple[EdgeSpec, ...]
    registry_revision: str = field(default=REGISTRY_REVISION, init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "nodes", tuple(sorted(self.nodes, key=lambda node: node.id)))
        object.__setattr__(self, "edges", tuple(sorted(self.edges)))

    def _canonical_json(self, *, semantic: bool) -> str:
        document = {
            "schema_version": self.schema_version,
            "nodes": [
                {
                    "id": node.id,
                    "type": node.operator_name if semantic else node.type,
                    "attrs": dict(node.attrs),
                }
                for node in self.nodes
            ],
            "edges": [
                {
                    "from": {"node": edge.source.node, "port": edge.source.port},
                    "to": {"node": edge.target.node, "port": edge.target.port},
                }
                for edge in self.edges
            ],
        }
        if semantic:
            document["registry_revision"] = self.registry_revision
        else:
            document["name"] = self.name
        return json.dumps(
            document, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        )

    def to_json(self) -> str:
        """Serialize normalized, re-parseable NFIR wire JSON."""
        return self._canonical_json(semantic=False)

    @property
    def graph_digest(self) -> str:
        """Return the SHA-256 digest of the graph's computation."""
        semantic_json = self._canonical_json(semantic=True)
        return hashlib.sha256(semantic_json.encode("utf-8")).hexdigest()


def graph_digest(graph: GraphSpec) -> str:
    return graph.graph_digest
