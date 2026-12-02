"""Validate NFIR edge bindings and derive a deterministic execution order."""

from collections import deque
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from itertools import chain, islice
from types import MappingProxyType

from neural_forge.diagnostics import NFError
from neural_forge.ops import OPERATOR_REGISTRY

from .model import EdgeSpec, Endpoint, GraphSpec


@dataclass(frozen=True, slots=True)
class TopologyResult:
    """Validated bindings and order, or diagnostics for the rejected graph."""

    order: tuple[str, ...] = ()
    incoming: Mapping[str, Mapping[str, Endpoint]] = field(
        default_factory=lambda: MappingProxyType({})
    )
    diagnostics: tuple[NFError, ...] = ()


def _endpoint_error(
    endpoint: Endpoint, ports: Mapping[str, tuple[str, ...]], path: str
) -> NFError | None:
    allowed = ports.get(endpoint.node)
    if allowed is None:
        return NFError(
            "E200_DANGLING_EDGE",
            "Edge endpoint references an unknown node",
            node_id=endpoint.node,
            port=endpoint.port,
            json_path=f"{path}/node",
            hint="Connect the edge to an existing node.",
        )
    if endpoint.port not in allowed:
        return NFError(
            "E200_UNKNOWN_PORT",
            "Edge endpoint references an unknown port",
            node_id=endpoint.node,
            port=endpoint.port,
            json_path=f"{path}/port",
            expected=list(allowed),
            hint="Use a declared output port for the source and input port for the target.",
        )
    return None


def _bind_edges(
    graph: GraphSpec,
    input_ports: Mapping[str, tuple[str, ...]],
    output_ports: Mapping[str, tuple[str, ...]],
    incoming: dict[str, dict[str, Endpoint]],
    attempted_targets: set[Endpoint],
    outgoing: dict[str, list[str]],
) -> Iterator[NFError]:
    seen: set[EdgeSpec] = set()
    for index, edge in enumerate(graph.edges):
        source, target = edge.source, edge.target
        path = f"/edges/{index}"
        if edge in seen:
            yield NFError(
                "E200_DUPLICATE_EDGE",
                "Edge duplicates an existing connection",
                node_id=target.node,
                port=target.port,
                json_path=path,
                hint="Keep a single connection between these ports.",
            )
            continue
        seen.add(edge)

        self_loop = source.node == target.node
        if self_loop:
            yield NFError(
                "E200_SELF_LOOP",
                "Edge connects a node to itself",
                node_id=target.node,
                port=target.port,
                json_path=path,
                hint="Connect this input to an upstream node.",
            )

        source_error = _endpoint_error(source, output_ports, f"{path}/from")
        target_error = _endpoint_error(target, input_ports, f"{path}/to")
        if source_error is not None:
            yield source_error
        if target_error is not None:
            yield target_error
        else:
            attempted_targets.add(target)
        if self_loop or source_error is not None or target_error is not None:
            continue

        if target.port in incoming[target.node]:
            yield NFError(
                "E200_MULTIPLE_INPUT_EDGES",
                "Input port has multiple incoming edges",
                node_id=target.node,
                port=target.port,
                json_path=path,
                expected=1,
                hint="Keep one incoming edge per input port or use a merge operator.",
            )
            continue
        incoming[target.node][target.port] = source
        outgoing[source.node].append(target.node)


def _missing_inputs(
    input_ports: Mapping[str, tuple[str, ...]], attempted_targets: set[Endpoint]
) -> Iterator[NFError]:
    for index, (node_id, ports) in enumerate(input_ports.items()):
        for port in ports:
            if Endpoint(node_id, port) not in attempted_targets:
                yield NFError(
                    "E200_MISSING_INPUT_EDGE",
                    "Required input port is disconnected",
                    node_id=node_id,
                    port=port,
                    json_path=f"/nodes/{index}",
                    expected=1,
                    actual=0,
                    hint="Connect one upstream output to this port.",
                )


def _reachable(start: str, neighbors: Mapping[str, Iterable[str]]) -> set[str]:
    # Each pending node enters the stack once, even with parallel port bindings.
    visited = {start}
    pending = [start]
    while pending:
        for neighbor in neighbors[pending.pop()]:
            if neighbor not in visited:
                visited.add(neighbor)
                pending.append(neighbor)
    return visited


def _ordered_nodes(
    incoming: Mapping[str, Mapping[str, Endpoint]], outgoing: Mapping[str, list[str]]
) -> tuple[str, ...]:
    indegree = {node_id: len(sources) for node_id, sources in incoming.items()}
    pending = deque(node_id for node_id, count in indegree.items() if count == 0)
    order = []
    while pending:
        node_id = pending.popleft()
        order.append(node_id)
        for neighbor in outgoing[node_id]:
            indegree[neighbor] -= 1
            if indegree[neighbor] == 0:
                pending.append(neighbor)
    return tuple(order)


def _reachability_errors(
    graph: GraphSpec, from_input: set[str], to_output: set[str]
) -> Iterator[NFError]:
    for index, node in enumerate(graph.nodes):
        from_start = node.id in from_input
        to_end = node.id in to_output
        if not (from_start and to_end):
            yield NFError(
                "E200_UNREACHABLE_NODE",
                "Node must lie on a path from Input to Output",
                node_id=node.id,
                json_path=f"/nodes/{index}",
                actual={"from_input": from_start, "to_output": to_end},
                hint="Place the node on a path to Output or remove it from the graph.",
            )


def analyze_topology(graph: GraphSpec, *, max_diagnostics: int = 100) -> TopologyResult:
    """Validate a parsed graph. JSON pointers refer to its canonical NFIR order."""
    if type(max_diagnostics) is not int or max_diagnostics < 1:
        raise ValueError("max_diagnostics must be a positive integer")

    input_ports = {}
    output_ports = {}
    for node in graph.nodes:
        operator = OPERATOR_REGISTRY[node.type]
        input_ports[node.id] = operator.input_ports(node.attrs)
        output_ports[node.id] = operator.output_ports(node.attrs)
    incoming: dict[str, dict[str, Endpoint]] = {node.id: {} for node in graph.nodes}
    outgoing: dict[str, list[str]] = {node.id: [] for node in graph.nodes}
    attempted_targets: set[Endpoint] = set()
    binding_errors = _bind_edges(
        graph, input_ports, output_ports, incoming, attempted_targets, outgoing
    )
    diagnostics = tuple(
        islice(chain(binding_errors, _missing_inputs(input_ports, attempted_targets)), max_diagnostics)
    )
    if diagnostics:
        return TopologyResult(diagnostics=diagnostics)

    start = next(node.id for node in graph.nodes if node.type == "Input")
    end = next(node.id for node in graph.nodes if node.type == "Output")
    for neighbors in outgoing.values():
        neighbors.sort()
    backwards = {node_id: [source.node for source in ports.values()] for node_id, ports in incoming.items()}
    from_input = _reachable(start, outgoing)
    to_output = _reachable(end, backwards)
    order = _ordered_nodes(incoming, outgoing)

    cycle_diagnostics = ()
    if len(order) != len(graph.nodes):
        ordered = set(order)
        cycle_diagnostics = (NFError(
            "E200_CYCLE",
            "Graph contains a directed cycle",
            json_path="/edges",
            actual={"unresolved_nodes": [node.id for node in graph.nodes if node.id not in ordered]},
            hint="Remove a connection that leads back to an upstream node.",
        ),)
    diagnostics = cycle_diagnostics + tuple(islice(
        _reachability_errors(graph, from_input, to_output), max_diagnostics - len(cycle_diagnostics)
    ))
    if diagnostics:
        return TopologyResult(diagnostics=diagnostics)

    return TopologyResult(order, MappingProxyType({
        node_id: MappingProxyType(ports) for node_id, ports in incoming.items()
    }))
