import ast
import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest
import torch

from neural_forge import load_graph, parse_graph, validate
from neural_forge.diagnostics import NFError
from neural_forge.ops import OPERATOR_REGISTRY
from neural_forge.runtime.compiler import compile_graph
from neural_forge.studio.export import export_graph

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def graph(shape, nodes, connections, *, dtype="float32", name="Export test"):
    return parse_graph(json.dumps({
        "schema_version": "1.0",
        "name": name,
        "nodes": [
            {"id": "x", "type": "Input", "attrs": {"shape": shape, "dtype": dtype}},
            *[{"id": key, "type": operator, "attrs": attrs} for key, operator, attrs in nodes],
            {"id": "y", "type": "Output", "attrs": {}},
        ],
        "edges": [
            {"from": {"node": source, "port": out_port}, "to": {"node": target, "port": in_port}}
            for source, out_port, target, in_port in connections
        ],
    }))


def unary(operator, shape, attrs, *, dtype="float64", node_id="layer"):
    return graph(shape, [(node_id, operator, attrs)], [
        ("x", "out", node_id, "in"), (node_id, "out", "y", "in"),
    ], dtype=dtype)


def archive_files(validated):
    with ZipFile(io.BytesIO(export_graph(validated))) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def instantiate(files):
    namespace = {}
    exec(compile(files["model.py"], "model.py", "exec"), namespace)  # Controlled generated fixtures.
    return namespace["NeuralForgeModel"]()


def assert_parity(candidate, *, backward=False):
    validated = validate(candidate).require_valid()
    files = archive_files(validated)
    manifest = json.loads(files["manifest.json"])
    reference = compile_graph(validated, seed=27).model
    generated = instantiate(files)
    prefixes = {
        module["runtime_prefix"]: module["source_prefix"] for module in manifest["modules"].values()
    }

    def exported_key(key):
        prefix, name = key.rsplit(".", 1)
        return f"{prefixes[prefix]}.{name}"

    generated.load_state_dict({exported_key(k): value for k, value in reference.state_dict().items()})
    shape = manifest["input"]["shape"]
    dtype = getattr(torch, manifest["input"]["dtype"])
    assert generated.input_shape == tuple(shape)
    assert generated.input_dtype == dtype
    sample = torch.rand((2, *shape[1:]), dtype=dtype, generator=torch.Generator().manual_seed(701))
    tolerance = {"rtol": 1e-7, "atol": 1e-9} if dtype == torch.float64 else {"rtol": 1e-4, "atol": 1e-6}
    reference.eval()
    generated.eval()
    with torch.inference_mode():
        actual, expected = generated(sample), reference(sample)
    assert tuple(actual.shape) == (2, *manifest["output"]["shape"][1:])
    torch.testing.assert_close(actual, expected, **tolerance)

    if backward:
        reference.train()
        generated.train()
        original_input = sample.clone().requires_grad_()
        exported_input = sample.clone().requires_grad_()
        reference(original_input).square().sum().backward()
        generated(exported_input).square().sum().backward()
        torch.testing.assert_close(exported_input.grad, original_input.grad, **tolerance)
        generated_params = dict(generated.named_parameters())
        for key, parameter in reference.named_parameters():
            exported_parameter = generated_params[exported_key(key)]
            torch.testing.assert_close(exported_parameter.grad, parameter.grad, **tolerance)


@pytest.mark.parametrize("name", ["minimal", "mlp", "cnn", "residual"])
def test_studio_examples_forward_and_backward_parity(name):
    assert_parity(load_graph(EXAMPLES / f"{name}.nfir.json"), backward=True)


def test_split_outputs_and_concat_inputs_respect_port_numbers():
    candidate = graph(
        [None, 6],
        [("split", "Split", {"axis": -1, "sizes": [2, 4]}),
         ("concat", "Concat", {"inputs_count": 2, "axis": -1})],
        [("x", "out", "split", "in"), ("split", "out0", "concat", "in1"),
         ("split", "out1", "concat", "in0"), ("concat", "out", "y", "in")],
        dtype="float64",
    )
    assert_parity(candidate, backward=True)
    model = instantiate(archive_files(validate(candidate).require_valid()))
    tensor = torch.arange(6, dtype=torch.float64).reshape(1, 6)
    torch.testing.assert_close(model(tensor), tensor[:, [2, 3, 4, 5, 0, 1]])


UNARY_CASES = [
    ("Linear", [None, 4], {"out_features": 3, "bias": False}),
    ("LazyLinear", [None, 4], {"out_features": 3}),
    ("ReLU", [None, 4], {}),
    ("GELU", [None, 4], {"approximate": "tanh"}),
    ("Sigmoid", [None, 4], {}),
    ("Tanh", [None, 4], {}),
    ("LeakyReLU", [None, 4], {"negative_slope": 0.125}),
    ("Softmax", [None, 4], {"dim": -1}),
    ("Conv1D", [None, 4, 7], {"out_channels": 6, "kernel_size": 3, "dilation": 2, "groups": 2}),
    ("Conv2D", [None, 4, 7, 6], {"out_channels": 6, "kernel_size": [2, 3], "groups": 2}),
    ("MaxPool1D", [None, 2, 8], {"kernel_size": 3, "padding": 1, "dilation": 2}),
    ("MaxPool2D", [None, 2, 8, 8], {"kernel_size": [2, 3], "stride": 1}),
    ("AvgPool1D", [None, 2, 8], {"kernel_size": 3, "padding": 1, "count_include_pad": False}),
    ("AvgPool2D", [None, 2, 8, 8], {"kernel_size": [2, 3], "padding": [1, 1]}),
    ("AdaptiveAvgPool1D", [None, 2, 8], {"output_size": 2}),
    ("AdaptiveAvgPool2D", [None, 2, 8, 8], {"output_size": [2, 3]}),
    ("Dropout", [None, 4], {"p": 0.25}),
    ("BatchNorm1D", [None, 4], {"track_running_stats": False}),
    ("BatchNorm2D", [None, 2, 3, 4], {}),
    ("LayerNorm", [None, 2, 3, 4], {"normalized_shape": [3, 4], "bias": False}),
    ("Flatten", [None, 2, 3, 4], {"start_dim": -2}),
    ("Reshape", [None, 2, 4], {"shape": [2, 2, -1]}),
    ("Transpose", [None, 2, 3, 4], {"dim0": -2, "dim1": -1}),
]


@pytest.mark.parametrize(("operator", "shape", "attrs"), UNARY_CASES, ids=[row[0] for row in UNARY_CASES])
def test_every_unary_operator_exports_and_runs_on_float64(operator, shape, attrs):
    assert_parity(unary(operator, shape, attrs))


def test_operator_fixture_matrix_matches_registry():
    assert {row[0] for row in UNARY_CASES} | {"Input", "Output", "Add", "Concat", "Split"} == set(OPERATOR_REGISTRY)


def test_archives_are_deterministic_checksummed_and_metadata_stays_inert():
    label = 'Quoted " model\nimport os; raise RuntimeError("injected")'
    candidate = graph([None, 2], [("class", "Linear", {"out_features": 1})], [
        ("x", "out", "class", "in"), ("class", "out", "y", "in"),
    ], name=label)
    validated = validate(candidate).require_valid()
    assert export_graph(validated) == export_graph(validated)
    files = archive_files(validated)
    assert set(files) == {"model.py", "manifest.json", "requirements.txt", "README.md"}
    manifest = json.loads(files["manifest.json"])
    assert manifest["graph_name"] == label
    assert manifest["graph_digest"] == candidate.graph_digest
    assert manifest["modules"]["class"]["source_prefix"] == "node_class"
    assert manifest["torch_version"] == torch.__version__.split("+")[0]
    assert files["requirements.txt"].decode().strip() == f'torch=={manifest["torch_version"]}'
    assert manifest["files_sha256"] == {
        name: hashlib.sha256(data).hexdigest() for name, data in files.items() if name != "manifest.json"
    }
    assert label.encode() not in files["model.py"]
    imports = [node for node in ast.parse(files["model.py"]).body if isinstance(node, (ast.Import, ast.ImportFrom))]
    for node in imports:
        assert node.module in {"torch", "torch.nn"} if isinstance(node, ast.ImportFrom) else all(
            item.name == "torch" for item in node.names
        )
    assert instantiate(files)(torch.ones(1, 2)).shape == (1, 1)


def test_export_runs_standalone_in_isolated_interpreter(tmp_path):
    validated = validate(load_graph(EXAMPLES / "mlp.nfir.json")).require_valid()
    files = archive_files(validated)
    (tmp_path / "model.py").write_bytes(files["model.py"])
    subprocess.run([sys.executable, "-I", "-c", """
import runpy
import sys
import torch

model = runpy.run_path('model.py')['NeuralForgeModel']().eval()
with torch.inference_mode():
    result = model(torch.zeros((1, *model.input_shape[1:]), dtype=model.input_dtype))
assert result.shape == (1, 10)
assert 'neural_forge' not in sys.modules
"""], cwd=tmp_path, check=True, timeout=60, capture_output=True)


def test_export_checks_input_contract_and_missing_templates(monkeypatch):
    candidate = load_graph(EXAMPLES / "mlp.nfir.json")
    with pytest.raises(NFError) as caught:
        export_graph(candidate)
    assert caught.value.code == "E400_EXPORT_UNVALIDATED"

    validated = validate(candidate).require_valid()
    model = instantiate(archive_files(validated))
    with pytest.raises(TypeError, match="torch.Tensor"):
        model([1.0])
    with pytest.raises(ValueError, match="dtype"):
        model(torch.ones(1, 784, dtype=torch.float64))
    with pytest.raises(ValueError, match="sample dimensions"):
        model(torch.ones(1, 783))

    from neural_forge.studio import export as exporter

    monkeypatch.delitem(exporter._FUNCTIONS, "ReLU")
    with pytest.raises(NFError) as caught:
        export_graph(validated)
    assert caught.value.code == "E400_EXPORT_UNSUPPORTED"
