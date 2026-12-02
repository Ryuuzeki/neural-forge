import json
import random
import sys
from dataclasses import FrozenInstanceError
from importlib.resources import files
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from neural_forge.diagnostics import NFError
from neural_forge.graph import graph_digest, load_graph, parse_graph
from neural_forge.ops import OPERATOR_REGISTRY, REGISTRY_REVISION

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture
def document():
    return json.loads((EXAMPLES / "minimal.nfir.json").read_text(encoding="utf-8"))


def parse(document):
    return parse_graph(json.dumps(document))


def add_node(document, operator, attrs):
    node = {"id": "extra", "type": operator, "attrs": attrs}
    document["nodes"].append(node)
    return node


@pytest.mark.parametrize("name", ["minimal", "mlp", "residual"])
def test_packaged_schema_and_round_trip(name):
    schema_file = files("neural_forge.graph").joinpath("nfir.schema.json")
    schema = json.loads(schema_file.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    assert set(schema["$defs"]["node"]["properties"]["type"]["enum"]) == set(OPERATOR_REGISTRY)
    validator = Draft202012Validator(schema)
    path = EXAMPLES / f"{name}.nfir.json"
    validator.validate(json.loads(path.read_text(encoding="utf-8")))

    graph = load_graph(path)
    canonical = graph.to_json()
    validator.validate(json.loads(canonical))
    assert parse_graph(canonical.encode("utf-8")) == graph
    assert graph.registry_revision == REGISTRY_REVISION
    assert len(graph_digest(graph)) == 64


def test_immutable_normalized_nodes(document):
    graph = parse(document)
    node = graph.nodes[0]
    assert node.id == "x"
    assert node.attrs == {"shape": (None, 2), "dtype": "float32"}
    with pytest.raises(TypeError):
        node.attrs["dtype"] = "float64"
    with pytest.raises(FrozenInstanceError):
        graph.name = "other"
    with pytest.raises(FrozenInstanceError):
        graph.edges[0].source.port = "other"


def test_semantic_digest_and_ordering():
    graph = load_graph(EXAMPLES / "residual.nfir.json")
    document = json.loads(graph.to_json())
    randomizer = random.Random(42)
    for _ in range(12):
        randomizer.shuffle(document["nodes"])
        randomizer.shuffle(document["edges"])
        assert parse(document).to_json() == graph.to_json()
        assert graph_digest(parse(document)) == graph.graph_digest

    document["name"] = "Residual 🌿"
    assert graph_digest(parse(document)) == graph.graph_digest
    dense = next(node for node in document["nodes"] if node["id"] == "dense")
    dense["attrs"]["out_features"] = 9
    assert graph_digest(parse(document)) != graph.graph_digest
    dense["attrs"]["out_features"] = 8
    assert graph_digest(parse(document)) == graph.graph_digest
    document["edges"].pop()
    assert graph_digest(parse(document)) != graph.graph_digest


def test_operator_alias_retains_declared_type(document):
    node = add_node(document, "LazyLinear", {"out_features": 4})
    alias = parse(document)
    declared = alias.nodes[0]
    assert declared.type == "LazyLinear"
    assert declared.operator_name == "Linear"
    assert parse_graph(alias.to_json()) == alias
    node["type"] = "Linear"
    node["attrs"]["bias"] = True
    assert parse(document).graph_digest == alias.graph_digest


@pytest.mark.parametrize(
    ("operator", "attrs", "explicit"),
    [
        ("Conv1D", {"out_channels": 3, "kernel_size": 2},
         {"out_channels": 3, "kernel_size": (2,), "stride": (1,), "padding": (0,),
          "dilation": (1,), "groups": 1, "bias": True}),
        ("MaxPool2D", {"kernel_size": [2, 3]},
         {"kernel_size": (2, 3), "stride": (2, 3), "padding": (0, 0),
          "dilation": (1, 1), "ceil_mode": False, "return_indices": False}),
        ("AvgPool2D", {"kernel_size": 2},
         {"kernel_size": (2, 2), "stride": (2, 2), "padding": (0, 0),
          "ceil_mode": False, "count_include_pad": True}),
        ("AdaptiveAvgPool2D", {"output_size": 3}, {"output_size": (3, 3)}),
        ("Dropout", {"p": 0}, {"p": 0.0, "inplace": False}),
        ("GELU", {}, {"approximate": "none"}),
        ("Flatten", {}, {"start_dim": 1, "end_dim": -1}),
    ],
)
def test_operator_default_normalization(document, operator, attrs, explicit):
    node = add_node(document, operator, attrs)
    graph = parse(document)
    assert graph.nodes[0].attrs == explicit
    node["attrs"] = explicit
    assert parse(document).graph_digest == graph.graph_digest


def test_registry_ports():
    assert OPERATOR_REGISTRY["Input"].input_ports({}) == ()
    assert OPERATOR_REGISTRY["Output"].output_ports({}) == ()
    assert OPERATOR_REGISTRY["Add"].input_ports({}) == ("a", "b")
    assert OPERATOR_REGISTRY["Concat"].input_ports({"inputs_count": 3}) == ("in0", "in1", "in2")
    assert OPERATOR_REGISTRY["Split"].output_ports({"sizes": (1, 2)}) == ("out0", "out1")
    assert OPERATOR_REGISTRY["Linear"].input_ports({}) == ("in",)
    assert OPERATOR_REGISTRY["Linear"].output_ports({}) == ("out",)


@pytest.mark.parametrize(
    ("source", "code"),
    [
        (b"\xff", "E100_JSON_ENCODING"),
        ("\udfff", "E100_JSON_ENCODING"),
        ("{", "E100_INVALID_JSON"),
        ("[" * 2000 + "]" * 2000, "E100_INVALID_JSON"),
        ('{"x":{"key":1,"key":2}}', "E100_DUPLICATE_KEY"),
        ('{"x":1e999}', "E100_NONFINITE_NUMBER"),
        ('{"x":NaN}', "E100_NONFINITE_NUMBER"),
        ('{"x":Infinity}', "E100_NONFINITE_NUMBER"),
        ('{"x":-Infinity}', "E100_NONFINITE_NUMBER"),
        ("[]", "E100_SCHEMA"),
    ],
)
def test_strict_json_ingress(source, code):
    with pytest.raises(NFError) as caught:
        parse_graph(source)
    assert caught.value.code == code


def test_nesting_near_python_recursion_limit_is_a_diagnostic():
    limit = sys.getrecursionlimit()
    for level in range(limit - 25, limit + 1):
        with pytest.raises(NFError):
            parse_graph("[" * level + "0" + "]" * level)


def test_parser_rejects_non_text_python_input():
    with pytest.raises(TypeError, match="str or bytes"):
        parse_graph({})


def test_encoded_size_limit(document, tmp_path):
    valid = json.dumps(document).encode("utf-8")
    payload = valid + b" " * ((1 << 20) - len(valid))
    assert parse_graph(payload).name == document["name"]
    with pytest.raises(NFError, match="1 MiB") as caught:
        parse_graph("\u03bb" * (1 << 19) + " ")
    assert caught.value.code == "E100_GRAPH_TOO_LARGE"
    path = tmp_path / "large.nfir.json"
    path.write_bytes(payload + b" ")
    with pytest.raises(NFError) as caught:
        load_graph(path)
    assert caught.value.code == "E100_GRAPH_TOO_LARGE"


def test_missing_file_diagnostic_is_path_free(tmp_path):
    with pytest.raises(NFError) as caught:
        load_graph(tmp_path / "missing.nfir.json")
    diagnostic = caught.value.to_dict()
    assert diagnostic["code"] == "E600_GRAPH_READ"
    assert "missing.nfir.json" not in json.dumps(diagnostic)


@pytest.mark.parametrize(
    ("section", "changes", "code", "pointer"),
    [
        (None, {"schema_version": "2.0"}, "E100_SCHEMA_VERSION", "/schema_version"),
        (None, {"name": ""}, "E100_SCHEMA", "/name"),
        (None, {"name": "\ud800"}, "E100_JSON_ENCODING", "/name"),
        (None, {"ui": {}}, "E100_SCHEMA", ""),
        ("node", {"id": "two-dashes"}, "E100_SCHEMA", "/nodes/0/id"),
        ("node", {"id": "x\n"}, "E100_SCHEMA", "/nodes/0/id"),
        ("node", {"id": "y"}, "E100_DUPLICATE_NODE_ID", "/nodes/1/id"),
        ("node", {"type": "os.system"}, "E100_UNKNOWN_OPERATOR", "/nodes/0/type"),
        ("edge", {"port": ""}, "E100_SCHEMA", "/edges/0/from/port"),
        ("edge", {"port": "\udfff"}, "E100_SCHEMA", "/edges/0/from/port"),
    ],
)
def test_structured_validation_errors(document, section, changes, code, pointer):
    target = {
        None: document,
        "node": document["nodes"][0],
        "edge": document["edges"][0]["from"],
    }[section]
    target.update(changes)
    with pytest.raises(NFError) as caught:
        parse(document)
    assert caught.value.code == code
    assert caught.value.json_path == pointer
    assert "os.system" not in json.dumps(caught.value.to_dict())


def test_single_input_output_with_budget(document):
    document["nodes"][0]["attrs"]["shape"] = [None, 1000, 1001]
    with pytest.raises(NFError) as caught:
        parse(document)
    assert caught.value.code == "E300_INPUT_BUDGET"
    document["nodes"][0]["attrs"]["shape"] = [None, 1000, 1000]
    assert parse(document).nodes[0].attrs["shape"] == (None, 1000, 1000)
    document["nodes"].append({"id": "x2", "type": "Input", "attrs": {"shape": [None, 1]}})
    with pytest.raises(NFError) as caught:
        parse(document)
    assert caught.value.code == "E100_IO_COUNT"
    assert caught.value.actual == 2


@pytest.mark.parametrize(
    ("operator", "attrs"),
    [
        ("Linear", {}),
        ("Linear", {"out_features": True}),
        ("Linear", {"out_features": 4.0}),
        ("Linear", {"out_features": 4, "bies": False}),
        ("Linear", {"out_features": 4, "in_features": 2}),
        ("Conv1D", {"out_channels": 3, "kernel_size": [2, 3]}),
        ("Conv2D", {"out_channels": 3, "kernel_size": [2, 0]}),
        ("MaxPool2D", {"kernel_size": 2, "return_indices": True}),
        ("AvgPool2D", {"kernel_size": 2, "ceil_mode": True}),
        ("AdaptiveAvgPool2D", {"output_size": [2, None]}),
        ("Dropout", {"p": 1}),
        ("Dropout", {"inplace": True}),
        ("LayerNorm", {"normalized_shape": 5}),
        ("Reshape", {"shape": [-1, -1]}),
        ("Flatten", {"start_dim": 0}),
        ("Transpose", {"dim0": 1, "dim1": 0}),
        ("Concat", {"axis": 1, "inputs_count": 17}),
        ("Split", {"axis": 1, "sizes": [2, 0]}),
        ("Softmax", {"dim": 0}),
        ("LeakyReLU", {"negative_slope": 10 ** 350}),
    ],
)
def test_operator_attributes_are_strict(document, operator, attrs):
    add_node(document, operator, attrs)
    with pytest.raises(NFError) as caught:
        parse(document)
    assert caught.value.code == "E300_INVALID_ATTRIBUTE"
    assert caught.value.node_id == "extra"
    assert caught.value.json_path.startswith("/nodes/2/attrs")


def test_parser_leaves_endpoint_references_to_topology_validation(document):
    document["edges"][0]["to"] = {"node": "other", "port": "other"}
    graph = parse(document)
    assert graph.edges[0].target.node == "other"
