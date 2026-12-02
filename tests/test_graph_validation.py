import json
from pathlib import Path

import pytest

from neural_forge import ResourcePolicy, load_graph, parse_graph, validate
from neural_forge.cli import main
from neural_forge.diagnostics import NFError
from neural_forge.graph import Endpoint

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.mark.parametrize(("name", "parameters", "macs", "output_width"), [
    ("minimal", 0, 0, 2),
    ("mlp", 101_770, 101_632, 10),
    ("cnn", 31_530, 144_256, 10),
    ("residual", 72, 64, 8),
])
def test_known_shapes_and_counts(name, parameters, macs, output_width):
    graph = load_graph(EXAMPLES / f"{name}.nfir.json")
    validated = validate(graph).require_valid()
    stats = validated.to_dict()
    assert stats["parameter_count"] == parameters
    assert stats["parameter_bytes"] == 4 * parameters
    assert stats["known_macs_per_sample"] == macs
    assert stats["output"] == {"shape": [None, output_width], "dtype": "float32", "layout": "strided"}
    assert stats["graph_digest"] == graph.graph_digest
    index = {node: index for index, node in enumerate(validated.order)}
    assert all(index[edge.source.node] < index[edge.target.node] for edge in graph.edges)
    assert Endpoint(validated.order[0], "out") in validated.port_specs
    with pytest.raises(TypeError):
        validated.port_specs[Endpoint("fake", "out")] = validated.output


def test_invalid_shape_is_actionable_and_blocks_downstream_shapes(tmp_path, capsys):
    candidate = json.loads((EXAMPLES / "residual.nfir.json").read_text())
    next(node for node in candidate["nodes"] if node["id"] == "dense")["attrs"]["out_features"] = 3
    text = json.dumps(candidate)
    report = validate(parse_graph(text))
    assert report.ok is False
    assert report.validated_graph is None
    error, blocked = report.diagnostics
    assert error.code == "E300_SHAPE_MISMATCH"
    assert error.node_id == "merge" and error.port == "b"
    assert blocked.code == "E300_SHAPE_BLOCKED" and blocked.node_id == "y"
    with pytest.raises(NFError) as caught:
        report.require_valid()
    assert caught.value is error

    source = tmp_path / "invalid.nfir.json"
    source.write_text(text, encoding="utf-8")
    assert main(["validate", str(source), "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["ok"] is False
    assert main(["validate", str(source), "--json", "--structure-only"]) == 0
    assert json.loads(capsys.readouterr().out)["scope"] == "structure"


def test_topology_errors_prevent_inference(monkeypatch):
    candidate = json.loads((EXAMPLES / "minimal.nfir.json").read_text())
    candidate["edges"] = []

    def inference_should_not_run(*args):
        pytest.fail("inference ran on an invalid topology")

    monkeypatch.setattr("neural_forge.graph.validation.infer_operator", inference_should_not_run)
    report = validate(parse_graph(json.dumps(candidate)))
    assert not report.ok
    assert all(error.code.startswith("E200_") for error in report.diagnostics)


def test_parameter_and_sample_budgets_are_checked_without_allocation():
    mlp = load_graph(EXAMPLES / "mlp.nfir.json")
    limited = validate(mlp, policy=ResourcePolicy(max_parameters=100_000))
    assert limited.diagnostics[0].code == "E300_PARAMETER_LIMIT"
    assert limited.diagnostics[0].actual == 100_480
    limited = validate(mlp, policy=ResourcePolicy(max_sample_elements=500, max_diagnostics=1))
    assert len(limited.diagnostics) == 1
    assert limited.diagnostics[0].code == "E300_TENSOR_LIMIT"
    assert limited.diagnostics[0].node_id == "x"
    with pytest.raises(ValueError, match="max_diagnostics"):
        ResourcePolicy(max_diagnostics=0)
