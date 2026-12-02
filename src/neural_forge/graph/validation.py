"""Semantic validation and allocation-free graph inspection."""

from dataclasses import dataclass
from math import prod
from types import MappingProxyType
from typing import Mapping

from neural_forge.diagnostics import NFError, ValidationReport
from neural_forge.ops.inference import infer_operator
from neural_forge.runtime import TensorSpec

from .model import Endpoint, GraphSpec
from .parser import MAX_SAMPLE_ELEMENTS
from .topology import analyze_topology


@dataclass(frozen=True, slots=True)
class ResourcePolicy:
    max_parameters: int = 5_000_000
    max_sample_elements: int = MAX_SAMPLE_ELEMENTS
    max_diagnostics: int = 100

    def __post_init__(self) -> None:
        for key, limit in (
            ("max_parameters", 5_000_000),
            ("max_sample_elements", MAX_SAMPLE_ELEMENTS),
            ("max_diagnostics", 100),
        ):
            value = getattr(self, key)
            if type(value) is not int or not 1 <= value <= limit:
                raise ValueError(f"{key} must be an integer between 1 and {limit}")


def _tensor_json(spec: TensorSpec) -> dict[str, object]:
    return {"shape": list(spec.shape), "dtype": spec.dtype, "layout": spec.layout}


@dataclass(frozen=True, slots=True)
class NodeInspection:
    id: str
    type: str
    outputs: Mapping[str, TensorSpec]
    parameter_count: int
    macs_per_sample: int | None

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "type": self.type,
            "outputs": {port: _tensor_json(spec) for port, spec in self.outputs.items()},
            "parameter_count": self.parameter_count,
            "macs_per_sample": self.macs_per_sample,
        }


@dataclass(frozen=True, slots=True)
class ValidatedGraph:
    graph: GraphSpec
    order: tuple[str, ...]
    incoming: Mapping[str, Mapping[str, Endpoint]]
    port_specs: Mapping[Endpoint, TensorSpec]
    output: TensorSpec
    nodes: tuple[NodeInspection, ...]
    parameter_count: int

    def to_dict(self) -> dict[str, object]:
        unknown_macs = [node.id for node in self.nodes if node.macs_per_sample is None]
        element_size = 4 if self.output.dtype == "float32" else 8
        return {
            "name": self.graph.name,
            "schema_version": self.graph.schema_version,
            "registry_revision": self.graph.registry_revision,
            "graph_digest": self.graph.graph_digest,
            "node_count": len(self.nodes),
            "edge_count": len(self.graph.edges),
            "parameter_count": self.parameter_count,
            "parameter_bytes": self.parameter_count * element_size,
            "known_macs_per_sample": sum(node.macs_per_sample or 0 for node in self.nodes),
            "nodes_without_mac_estimate": unknown_macs,
            "output": _tensor_json(self.output),
            "nodes": [node.to_dict() for node in self.nodes],
        }


@dataclass(frozen=True, slots=True)
class GraphValidationReport(ValidationReport):
    validated_graph: ValidatedGraph | None = None

    def require_valid(self) -> ValidatedGraph:
        if self.validated_graph is not None:
            return self.validated_graph
        for diagnostic in self.diagnostics:
            if diagnostic.severity == "error":
                raise diagnostic
        raise RuntimeError("A validation report did not produce a graph or an error")


def validate(graph: GraphSpec, *, policy: ResourcePolicy = ResourcePolicy()) -> GraphValidationReport:
    """Validate the topology, propagate tensor specs, and enforce the resource policy."""
    topology = analyze_topology(graph, max_diagnostics=policy.max_diagnostics)
    if topology.diagnostics:
        return GraphValidationReport(topology.diagnostics)

    by_id = {node.id: (index, node) for index, node in enumerate(graph.nodes)}
    port_specs: dict[Endpoint, TensorSpec] = {}
    nodes = []
    diagnostics = []
    parameter_count = 0
    model_output = None
    for node_id in topology.order:
        index, node = by_id[node_id]
        path = f"/nodes/{index}"
        inputs = {}
        for port, source in topology.incoming[node_id].items():
            if source not in port_specs:
                diagnostics.append(NFError(
                    "E300_SHAPE_BLOCKED", "Upstream output shape is unknown",
                    severity="warning", node_id=node_id, port=port, json_path=path,
                    actual={"source_node": source.node, "source_port": source.port},
                    hint="Resolve the upstream diagnostic to infer this shape.",
                ))
                break
            inputs[port] = port_specs[source]
        else:
            try:
                inference = infer_operator(node, inputs)
                position = next((
                    (port, prod(spec.shape[1:])) for port, spec in inference.outputs.items()
                    if prod(spec.shape[1:]) > policy.max_sample_elements
                ), None)
                if position is not None:
                    port, elements = position
                    raise NFError(
                        "E300_TENSOR_LIMIT", "Output exceeds the per-sample element limit",
                        port=port, expected=policy.max_sample_elements, actual=elements,
                        hint="Reduce the output dimensions.",
                    )
            except NFError as error:
                error.node_id = error.node_id or node_id
                error.json_path = error.json_path or path
                diagnostics.append(error)
            else:
                parameter_count += inference.parameter_count
                if parameter_count > policy.max_parameters:
                    diagnostics.append(NFError(
                        "E300_PARAMETER_LIMIT", "Graph exceeds the parameter limit",
                        node_id=node_id, json_path=path,
                        expected=policy.max_parameters, actual=parameter_count,
                        hint="Reduce layer widths, channels, or kernel sizes.",
                    ))
                    break
                if node.type == "Output":
                    model_output = inputs["in"]
                for port, spec in inference.outputs.items():
                    port_specs[Endpoint(node_id, port)] = spec
                nodes.append(NodeInspection(
                    node_id, node.type, inference.outputs, inference.parameter_count,
                    inference.macs_per_sample,
                ))
        if len(diagnostics) >= policy.max_diagnostics:
            break

    if diagnostics:
        return GraphValidationReport(tuple(diagnostics))
    if model_output is None:
        raise RuntimeError("Validated topology is missing the model output")
    return GraphValidationReport(validated_graph=ValidatedGraph(
        graph, topology.order, topology.incoming, MappingProxyType(port_specs), model_output,
        tuple(nodes), parameter_count,
    ))
