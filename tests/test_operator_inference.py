import json
from itertools import product

import pytest
import torch
from torch import nn

from neural_forge.diagnostics import NFError
from neural_forge.graph import parse_graph
from neural_forge.ops import OPERATOR_REGISTRY
from neural_forge.ops.inference import _RULES, infer_operator
from neural_forge.runtime import TensorSpec


def _node(operator, attrs):
    nodes = [{"id": "target", "type": operator, "attrs": attrs}]
    if operator != "Input":
        nodes.append({"id": "source", "type": "Input", "attrs": {"shape": [None, 1]}})
    if operator != "Output":
        nodes.append({"id": "sink", "type": "Output", "attrs": {}})
    graph = parse_graph(json.dumps({
        "schema_version": "1.0", "name": "Operator parity", "nodes": nodes, "edges": [],
    }))
    return next(node for node in graph.nodes if node.id == "target")


def _oracle(shape, module):
    with torch.no_grad():
        result = module.eval().double()(torch.ones(2, *shape, dtype=torch.float64))
    return (None, *result.shape[1:]), sum(parameter.numel() for parameter in module.parameters())


UNARY_CASES = [
    ("Linear", {"out_features": 5}, (3, 4), lambda: nn.Linear(4, 5)),
    ("Linear", {"out_features": 5, "bias": False}, (4,), lambda: nn.Linear(4, 5, bias=False)),
    ("LazyLinear", {"out_features": 6}, (3, 4), lambda: nn.LazyLinear(6)),
    ("ReLU", {}, (3, 4), nn.ReLU),
    ("GELU", {"approximate": "tanh"}, (3, 4), lambda: nn.GELU(approximate="tanh")),
    ("Sigmoid", {}, (4,), nn.Sigmoid),
    ("Tanh", {}, (4,), nn.Tanh),
    ("LeakyReLU", {"negative_slope": 0.2}, (4,), lambda: nn.LeakyReLU(0.2)),
    ("Softmax", {"dim": -2}, (3, 4), lambda: nn.Softmax(dim=-2)),
    ("Dropout", {"p": 0.3}, (4,), lambda: nn.Dropout(0.3)),
    ("Conv1D", {"out_channels": 6, "kernel_size": 3, "dilation": 2, "groups": 2}, (4, 9),
     lambda: nn.Conv1d(4, 6, 3, dilation=2, groups=2)),
    ("Conv2D", {"out_channels": 6, "kernel_size": [3, 2], "stride": [2, 1], "padding": [1, 0],
                "dilation": [2, 1], "groups": 2, "bias": False}, (4, 8, 7),
     lambda: nn.Conv2d(4, 6, (3, 2), stride=(2, 1), padding=(1, 0), dilation=(2, 1), groups=2, bias=False)),
    ("MaxPool1D", {"kernel_size": 3, "stride": 2, "padding": 1, "dilation": 2}, (2, 9),
     lambda: nn.MaxPool1d(3, stride=2, padding=1, dilation=2)),
    ("MaxPool2D", {"kernel_size": [3, 2], "stride": [2, 1], "padding": [1, 0], "dilation": [2, 1]},
     (2, 9, 7), lambda: nn.MaxPool2d((3, 2), stride=(2, 1), padding=(1, 0), dilation=(2, 1))),
    ("AvgPool1D", {"kernel_size": 3, "padding": 1, "count_include_pad": False}, (2, 8),
     lambda: nn.AvgPool1d(3, padding=1, count_include_pad=False)),
    ("AvgPool2D", {"kernel_size": [3, 2], "stride": [2, 1], "padding": [1, 0]}, (2, 8, 7),
     lambda: nn.AvgPool2d((3, 2), stride=(2, 1), padding=(1, 0))),
    ("AdaptiveAvgPool1D", {"output_size": 4}, (2, 9), lambda: nn.AdaptiveAvgPool1d(4)),
    ("AdaptiveAvgPool2D", {"output_size": [3, 5]}, (2, 9, 7), lambda: nn.AdaptiveAvgPool2d((3, 5))),
    ("BatchNorm1D", {}, (4,), lambda: nn.BatchNorm1d(4)),
    ("BatchNorm1D", {"track_running_stats": False}, (4, 3), lambda: nn.BatchNorm1d(4, track_running_stats=False)),
    ("BatchNorm2D", {"affine": False}, (4, 3, 2), lambda: nn.BatchNorm2d(4, affine=False)),
    ("LayerNorm", {"normalized_shape": [3, 4]}, (3, 4), lambda: nn.LayerNorm((3, 4))),
    ("LayerNorm", {"normalized_shape": [4], "bias": False}, (3, 4), lambda: nn.LayerNorm(4, bias=False)),
    ("LayerNorm", {"normalized_shape": [4], "elementwise_affine": False}, (3, 4),
     lambda: nn.LayerNorm(4, elementwise_affine=False)),
    ("Flatten", {}, (2, 3, 4), nn.Flatten),
    ("Flatten", {"start_dim": -2, "end_dim": -1}, (2, 3, 4), lambda: nn.Flatten(-2, -1)),
]


@pytest.mark.parametrize("operator,attrs,shape,module", UNARY_CASES, ids=[case[0] for case in UNARY_CASES])
def test_unary_operators_match_pytorch_shape_dtype_and_parameter_count(operator, attrs, shape, module):
    expected_shape, expected_parameters = _oracle(shape, module())
    result = infer_operator(_node(operator, attrs), {"in": TensorSpec((None, *shape), "float64")})
    assert result.outputs["out"] == TensorSpec(expected_shape, "float64")
    assert result.parameter_count == expected_parameters


def test_all_registered_operators_have_static_rules():
    assert {spec.canonical_name for spec in OPERATOR_REGISTRY.values()} == set(_RULES)


def test_graph_boundaries_and_frozen_results():
    input_result = infer_operator(_node("Input", {"shape": [None, 3], "dtype": "float64"}), {})
    assert input_result.outputs == {"out": TensorSpec((None, 3), "float64")}
    output_result = infer_operator(_node("Output", {}), {"in": input_result.outputs["out"]})
    assert output_result.outputs == {}
    assert output_result.parameter_count == output_result.macs_per_sample == 0
    with pytest.raises(TypeError):
        input_result.outputs["out"] = TensorSpec((None, 6))


def test_resize_and_merge_operators_match_torch_with_preserved_batch():
    fixed = 3
    spec = TensorSpec((fixed, 2, 3, 4))
    tensor = torch.ones(spec.shape)

    transposed = infer_operator(_node("Transpose", {"dim0": 1, "dim1": -1}), {"in": spec})
    assert transposed.outputs["out"].shape == tensor.transpose(1, -1).shape
    reshaped = infer_operator(_node("Reshape", {"shape": [4, -1]}), {"in": spec})
    assert reshaped.outputs["out"].shape == tensor.reshape(fixed, 4, -1).shape
    reshaped = infer_operator(_node("Reshape", {"shape": [4, 6]}), {"in": spec})
    assert reshaped.outputs["out"].shape == tensor.reshape(fixed, 4, 6).shape

    summed = infer_operator(_node("Add", {}), {"a": spec, "b": spec})
    assert summed.outputs["out"].shape == torch.add(tensor, tensor).shape
    split = infer_operator(_node("Split", {"axis": -1, "sizes": [1, 3]}), {"in": spec})
    chunks = tensor.split([1, 3], dim=-1)
    assert [value.shape for value in split.outputs.values()] == [chunk.shape for chunk in chunks]
    concat = infer_operator(
        _node("Concat", {"axis": -1, "inputs_count": 2}),
        {"in0": split.outputs["out0"], "in1": split.outputs["out1"]},
    )
    assert concat.outputs["out"].shape == torch.cat(chunks, dim=-1).shape
    assert concat.outputs["out"] == spec


@pytest.mark.parametrize("stride,padding,dilation,groups", product((1, 2), repeat=4))
def test_conv_rounding_and_groups_match_pytorch(stride, padding, dilation, groups):
    attrs = {
        "kernel_size": 3, "stride": stride, "padding": padding, "dilation": dilation,
        "groups": groups, "out_channels": 6, "bias": False,
    }
    module = nn.Conv2d(4, **attrs)
    expected_shape, expected_parameters = _oracle((4, 8, 11), module)
    result = infer_operator(_node("Conv2D", attrs), {"in": TensorSpec((None, 4, 8, 11))})
    assert result.outputs["out"].shape == expected_shape
    assert result.parameter_count == expected_parameters
    assert result.macs_per_sample == module.weight.numel() * expected_shape[2] * expected_shape[3]


def test_macs_count_for_batched_linear_and_unestimated_ops():
    spec = TensorSpec((None, 3, 4, 5))
    result = infer_operator(_node("Linear", {"out_features": 6}), {"in": spec})
    assert result.parameter_count == 5 * 6 + 6
    assert result.macs_per_sample == 3 * 4 * 5 * 6
    assert infer_operator(_node("MaxPool2D", {"kernel_size": 2}), {"in": spec}).macs_per_sample is None


def test_concat_accepts_the_maximum_number_of_numbered_ports():
    specs = {f"in{index}": TensorSpec((None, index + 1)) for index in reversed(range(16))}
    result = infer_operator(_node("Concat", {"axis": 1, "inputs_count": 16}), specs)
    assert result.outputs["out"].shape == (None, 136)


@pytest.mark.parametrize(
    "operator,attrs,shape,code",
    [
        ("Conv1D", {"kernel_size": 1, "out_channels": 2}, (None, 3), "E300_SHAPE_MISMATCH"),
        ("Conv2D", {"kernel_size": 3, "out_channels": 2}, (None, 4, 2, 3), "E300_SHAPE_MISMATCH"),
        ("Conv1D", {"kernel_size": 1, "out_channels": 3, "groups": 2}, (None, 4, 2), "E300_SHAPE_MISMATCH"),
        ("Conv1D", {"kernel_size": 1, "out_channels": 4, "groups": 2}, (None, 3, 2), "E300_SHAPE_MISMATCH"),
        ("Conv2D", {"kernel_size": 3, "out_channels": 2, "dilation": 1 << 62}, (None, 4, 2, 3),
         "E300_INVALID_ATTRIBUTE"),
        ("AvgPool1D", {"kernel_size": 1, "padding": 1}, (None, 3, 5), "E300_INVALID_ATTRIBUTE"),
        ("MaxPool2D", {"kernel_size": 3, "padding": 2, "dilation": 2}, (None, 3, 9, 9), "E300_INVALID_ATTRIBUTE"),
        ("MaxPool2D", {"kernel_size": 1, "stride": 1 << 31}, (None, 3, 9, 9), "E300_INVALID_ATTRIBUTE"),
        ("MaxPool1D", {"kernel_size": 3, "dilation": 2}, (None, 3, 4), "E300_SHAPE_MISMATCH"),
        ("BatchNorm1D", {}, (None, 3, 4, 4), "E300_SHAPE_MISMATCH"),
        ("BatchNorm2D", {}, (None, 3, 4), "E300_SHAPE_MISMATCH"),
        ("LayerNorm", {"normalized_shape": [2, 3, 4]}, (2, 3, 4), "E300_SHAPE_MISMATCH"),
        ("LayerNorm", {"normalized_shape": [2, 4]}, (None, 3, 4), "E300_SHAPE_MISMATCH"),
        ("Flatten", {"start_dim": -3}, (None, 3, 4), "E300_SHAPE_MISMATCH"),
        ("Flatten", {"start_dim": 2, "end_dim": 1}, (None, 3, 4), "E300_SHAPE_MISMATCH"),
        ("Reshape", {"shape": [-1, 5]}, (None, 3, 4), "E300_SHAPE_MISMATCH"),
        ("Reshape", {"shape": [2, 3]}, (None, 3, 4), "E300_SHAPE_MISMATCH"),
        ("Reshape", {"shape": [12, -1, 2]}, (None, 3, 4), "E300_SHAPE_MISMATCH"),
        ("Transpose", {"dim0": -2, "dim1": -1}, (None, 3), "E300_SHAPE_MISMATCH"),
        ("Softmax", {"dim": 2}, (None, 3), "E300_SHAPE_MISMATCH"),
        ("Split", {"axis": -1, "sizes": [2, 2]}, (None, 3), "E300_SHAPE_MISMATCH"),
        ("Linear", {"out_features": 1_000_000}, (None, 2, 4), "E300_TENSOR_LIMIT"),
        ("Linear", {"out_features": 1 << 63}, (None, 2, 4), "E300_INVALID_ATTRIBUTE"),
        ("AdaptiveAvgPool2D", {"output_size": [1024, 1024]}, (None, 3, 4, 5), "E300_TENSOR_LIMIT"),
    ],
)
def test_shape_errors_carry_context(operator, attrs, shape, code):
    with pytest.raises(NFError) as captured:
        infer_operator(_node(operator, attrs), {"in": TensorSpec(shape)})
    diagnostic = captured.value
    assert diagnostic.code == code
    assert diagnostic.node_id == "target"
    assert diagnostic.port == ("out" if code == "E300_TENSOR_LIMIT" else "in")
    assert diagnostic.hint


@pytest.mark.parametrize(
    "operator,attrs,reference,other,code",
    [
        ("Add", {}, TensorSpec((None, 3)), TensorSpec((None, 1)), "E300_SHAPE_MISMATCH"),
        ("Add", {}, TensorSpec((None, 3)), TensorSpec((None, 3), "float64"), "E300_DTYPE_MISMATCH"),
        ("Concat", {"axis": 2, "inputs_count": 2}, TensorSpec((None, 3, 4)), TensorSpec((None, 3)),
         "E300_SHAPE_MISMATCH"),
        ("Concat", {"axis": 1, "inputs_count": 2}, TensorSpec((None, 3)), TensorSpec((None, 3), "float64"),
         "E300_DTYPE_MISMATCH"),
        ("Concat", {"axis": 1, "inputs_count": 2}, TensorSpec((None, 3, 4)), TensorSpec((None, 3, 5)),
         "E300_SHAPE_MISMATCH"),
    ],
)
def test_merge_errors_point_to_the_mismatched_port(operator, attrs, reference, other, code):
    inputs = {"a": reference, "b": other} if operator == "Add" else {"in0": reference, "in1": other}
    with pytest.raises(NFError) as captured:
        infer_operator(_node(operator, attrs), inputs)
    assert captured.value.code == code
    assert captured.value.port == ("b" if operator == "Add" else "in1")
