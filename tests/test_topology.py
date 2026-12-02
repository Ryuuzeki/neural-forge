import json
import random
from pathlib import Path

import pytest

from neural_forge.graph import load_graph, parse_graph
from neural_forge.graph.model import Endpoint
from neural_forge.graph.topology import analyze_topology


def document(operators, edges):
    return {
        "schema_version": "1.0",
        "name": "Topology fixture",
        "nodes": [
            {"id": "x", "type": "Input", "attrs": {"shape": [None, 4]}},
            *[
                {"id": node_id, "type": operator, "attrs": attrs}
                for node_id, operator, attrs in operators
            ],
            {"id": "y", "type": "Output", "attrs": {}},
        ],
        "edges": [
            {"from": {"node": source, "port": out_port}, "to": {"node": target, "port": in_port}}
            for source, out_port, target, in_port in edges
        ],
    }


def analyze(operators, edges, **kwargs):
    return analyze_topology(parse_graph(json.dumps(document(operators, edges))), **kwargs)


@pytest.mark.parametrize("example", ["minimal", "mlp", "residual"])
def test_examples_bind_and_order_every_node(example):
    path = Path(__file__).resolve().parents[1] / "examples" / f"{example}.nfir.json"
    graph = load_graph(path)
    result = analyze_topology(graph)
    assert result.diagnostics == ()
    assert result.order[0] == "x"
    assert result.order[-1] == "y"
    indices = {node: index for index, node in enumerate(result.order)}
    assert len(indices) == len(graph.nodes)
    for edge in graph.edges:
        assert indices[edge.source.node] < indices[edge.target.node]
        assert result.incoming[edge.target.node][edge.target.port] == edge.source


def test_diamond_binds_both_merge_inputs_in_stable_order():
    result = analyze(
        [("right", "ReLU", {}), ("merge", "Add", {}), ("left", "ReLU", {})],
        [
            ("x", "out", "right", "in"), ("x", "out", "left", "in"),
            ("right", "out", "merge", "b"), ("left", "out", "merge", "a"),
            ("merge", "out", "y", "in"),
        ],
    )
    assert result.diagnostics == ()
    assert result.order == ("x", "left", "right", "merge", "y")
    assert result.incoming["merge"] == {"a": Endpoint("left", "out"), "b": Endpoint("right", "out")}
    with pytest.raises(TypeError):
        result.incoming["merge"]["b"] = Endpoint("left", "out")
    with pytest.raises(TypeError):
        result.incoming["merge"] = {}


def test_split_ports_can_feed_two_bindings_on_one_concat_node():
    result = analyze(
        [("split", "Split", {"axis": 1, "sizes": [2, 2]}),
         ("concat", "Concat", {"axis": 1, "inputs_count": 2})],
        [
            ("x", "out", "split", "in"), ("split", "out0", "concat", "in1"),
            ("split", "out1", "concat", "in0"), ("concat", "out", "y", "in"),
        ],
    )
    assert result.diagnostics == ()
    assert result.order == ("x", "split", "concat", "y")
    assert result.incoming["concat"] == {"in0": Endpoint("split", "out1"), "in1": Endpoint("split", "out0")}


@pytest.mark.parametrize(
    ("operators", "edges", "expected"),
    [
        ([], [("absent", "out", "y", "in")],
         [("E200_DANGLING_EDGE", "absent", "out", "/edges/0/from/node")]),
        ([], [("x", "out", "absent", "in"), ("x", "out", "y", "in")],
         [("E200_DANGLING_EDGE", "absent", "in", "/edges/0/to/node")]),
        ([], [("x", "in", "y", "in")],
         [("E200_UNKNOWN_PORT", "x", "in", "/edges/0/from/port")]),
        ([], [("x", "out", "y", "out")],
         [("E200_UNKNOWN_PORT", "y", "out", "/edges/0/to/port"),
          ("E200_MISSING_INPUT_EDGE", "y", "in", "/nodes/1")]),
        ([], [("x", "out", "y", "in"), ("x", "out", "y", "in")],
         [("E200_DUPLICATE_EDGE", "y", "in", "/edges/1")]),
        ([("relu", "ReLU", {})], [("relu", "out", "relu", "in"), ("relu", "out", "y", "in")],
         [("E200_SELF_LOOP", "relu", "in", "/edges/0")]),
        ([], [("x", "out", "x", "in"), ("x", "out", "y", "in")],
         [("E200_SELF_LOOP", "x", "in", "/edges/0"),
          ("E200_UNKNOWN_PORT", "x", "in", "/edges/0/to/port")]),
        ([("relu", "ReLU", {})],
         [("x", "out", "relu", "in"), ("relu", "out", "y", "in"), ("x", "out", "y", "in")],
         [("E200_MULTIPLE_INPUT_EDGES", "y", "in", "/edges/2")]),
        ([], [], [("E200_MISSING_INPUT_EDGE", "y", "in", "/nodes/1")]),
    ],
)
def test_invalid_bindings_return_diagnostic_locations(operators, edges, expected):
    result = analyze(operators, edges)
    assert result.order == ()
    assert result.incoming == {}
    assert [
        (error.code, error.node_id, error.port, error.json_path) for error in result.diagnostics
    ] == expected


def test_node_reachable_from_input_can_still_be_an_orphan():
    result = analyze(
        [("orphan", "ReLU", {})],
        [("x", "out", "orphan", "in"), ("x", "out", "y", "in")],
    )
    error, = result.diagnostics
    assert error.code == "E200_UNREACHABLE_NODE"
    assert error.node_id == "orphan"
    assert error.actual == {"from_input": True, "to_output": False}


def test_cycle_is_detected_when_all_nodes_lie_on_a_path():
    result = analyze(
        [("a", "Add", {}), ("b", "ReLU", {})],
        [("x", "out", "a", "a"), ("b", "out", "a", "b"),
         ("a", "out", "b", "in"), ("b", "out", "y", "in")],
    )
    error, = result.diagnostics
    assert error.code == "E200_CYCLE"
    assert error.actual == {"unresolved_nodes": ["a", "b", "y"]}
    assert result.order == ()


def test_disconnected_cycle_has_both_cycle_and_reachability_errors():
    result = analyze(
        [("a", "ReLU", {}), ("b", "ReLU", {})],
        [("x", "out", "y", "in"), ("a", "out", "b", "in"), ("b", "out", "a", "in")],
    )
    cycle, first, second = result.diagnostics
    assert cycle.code == "E200_CYCLE"
    assert [first.node_id, second.node_id] == ["a", "b"]
    for error in (first, second):
        assert error.code == "E200_UNREACHABLE_NODE"
        assert error.actual == {"from_input": False, "to_output": False}


def test_diagnostics_are_bounded_and_independent_endpoint_errors_are_reported():
    edges = [("left", "out", "right", "in"), ("x", "out", "y", "in")]
    result = analyze([], edges)
    assert [(error.code, error.node_id) for error in result.diagnostics] == [
        ("E200_DANGLING_EDGE", "left"), ("E200_DANGLING_EDGE", "right"),
    ]
    assert len(analyze([], edges, max_diagnostics=1).diagnostics) == 1

    operators = [(f"n{index:03}", "ReLU", {}) for index in range(110)]
    many = analyze(operators, [])
    assert len(many.diagnostics) == 100
    assert many.diagnostics[0].node_id == "n000"
    assert many.diagnostics[-1].node_id == "n099"


@pytest.mark.parametrize("limit", [0, -1, 1.0, True])
def test_invalid_diagnostic_limit_is_an_explicit_caller_error(limit):
    with pytest.raises(ValueError, match="positive integer"):
        analyze([], [], max_diagnostics=limit)


def test_generated_dags_order_all_edges_independent_of_document_order():
    randomizer = random.Random(23015)
    for count in (1, 3, 7, 14, 32, 128):
        names = randomizer.sample([f"n{id:03}" for id in range(200)], count)
        operators = []
        edges = []
        predecessors = ["x"]
        for node in names:
            if randomizer.choice((True, False)):
                operators.append((node, "Add", {}))
                edges.append((predecessors[-1], "out", node, "a"))
                edges.append((randomizer.choice(predecessors), "out", node, "b"))
            else:
                operators.append((node, "ReLU", {}))
                edges.append((predecessors[-1], "out", node, "in"))
            predecessors.append(node)
        edges.append((predecessors[-1], "out", "y", "in"))
        original = analyze(operators, edges)
        randomizer.shuffle(operators)
        randomizer.shuffle(edges)
        shuffled = analyze(operators, edges)
        assert original.diagnostics == shuffled.diagnostics == ()
        assert original.order == shuffled.order
        assert original.incoming == shuffled.incoming
        indices = {node: index for index, node in enumerate(original.order)}
        assert len(indices) == count + 2
        for source, out_port, target, in_port in edges:
            assert indices[source] < indices[target]
            assert original.incoming[target][in_port] == Endpoint(source, out_port)
