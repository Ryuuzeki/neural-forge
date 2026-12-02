import json
from dataclasses import FrozenInstanceError, replace

import pytest
import torch
from torch import nn

from neural_forge.diagnostics import NFError
from neural_forge.graph import load_graph, parse_graph
from neural_forge.graph.validation import validate
from neural_forge.ops import OPERATOR_REGISTRY
from neural_forge.runtime.compiler import (
    _LAYER_TYPES,
    _SHAPE_FUNCTIONS,
    _STATELESS_FUNCTIONS,
    backward_loss,
    compile_graph,
    predict,
)


def _graph(shape, nodes=(), edges=(), *, dtype="float64"):
    input_attrs = {"shape": [None, *shape], "dtype": dtype}
    return parse_graph(json.dumps({
        "name": "Runtime parity",
        "schema_version": "1.0",
        "nodes": [
            {"id": id_, "type": type_, "attrs": attrs}
            for id_, type_, attrs in [("x", "Input", input_attrs), *nodes, ("y", "Output", {})]
        ],
        "edges": [
            {"from": {"node": src, "port": output}, "to": {"node": tgt, "port": input_}}
            for src, output, tgt, input_ in edges
        ],
    }))


def _chain(shape, nodes=(), *, dtype="float64"):
    ids = ["x", *(id_ for id_, _, _ in nodes), "y"]
    return _graph(shape, nodes, [(src, "out", dst, "in") for src, dst in zip(ids, ids[1:])], dtype=dtype)


def _compile(graph, **kwargs):
    return compile_graph(validate(graph).require_valid(), **kwargs)


def _assert_parity(model, oracle, tensor, layer_pairs):
    for node_id, reference_layer in layer_pairs.items():
        reference_layer.load_state_dict(model.layers[f"node_{node_id}"].state_dict())

    actual_input = tensor.clone().requires_grad_()
    reference_input = tensor.clone().requires_grad_()
    actual = model(actual_input)
    expected = oracle(reference_input)
    torch.testing.assert_close(actual, expected, rtol=1e-7, atol=1e-9)
    actual.square().sum().backward()
    expected.square().sum().backward()
    torch.testing.assert_close(actual_input.grad, reference_input.grad, rtol=1e-7, atol=1e-9)
    for node_id, reference_layer in layer_pairs.items():
        actual_layer = model.layers[f"node_{node_id}"]
        for name, reference_parameter in reference_layer.named_parameters():
            gradient = actual_layer.get_parameter(name).grad
            torch.testing.assert_close(gradient, reference_parameter.grad, rtol=1e-7, atol=1e-9)


def test_registered_runtime_adapters_cover_the_operator_catalog():
    expected = {spec.canonical_name for spec in OPERATOR_REGISTRY.values()} - {"Input", "Output"}
    assert set(_LAYER_TYPES) | set(_STATELESS_FUNCTIONS) | _SHAPE_FUNCTIONS == expected


def test_mlp_forward_and_backward_match_independent_pytorch_layers():
    graph = _chain((784,), [
        ("fc1", "Linear", {"out_features": 128}),
        ("relu", "ReLU", {}),
        ("fc2", "Linear", {"out_features": 10}),
    ])
    compiled = _compile(graph, seed=27)
    reference = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10)).double()
    tensor = torch.linspace(-1, 1, 2 * 784, dtype=torch.float64).reshape(2, 784)
    _assert_parity(compiled.model, reference, tensor, {"fc1": reference[0], "fc2": reference[2]})
    assert compiled.parameter_count == 101_770
    assert compiled.graph_digest == graph.graph_digest
    assert compiled.plan.registry_revision == graph.registry_revision
    assert compiled.validated.graph is graph
    assert list(compiled.model.state_dict()) == [
        "layers.node_fc1.weight", "layers.node_fc1.bias", "layers.node_fc2.weight", "layers.node_fc2.bias",
    ]


def test_cnn_forward_and_backward_match_independent_pytorch_layers():
    graph = _chain((1, 28, 28), [
        ("conv", "Conv2D", {"out_channels": 16, "kernel_size": 3, "padding": 1}),
        ("relu", "ReLU", {}),
        ("pool", "MaxPool2D", {"kernel_size": 2}),
        ("flat", "Flatten", {}),
        ("dense", "Linear", {"out_features": 10}),
    ])
    compiled = _compile(graph, seed=42)
    reference = nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(3136, 10),
    ).double()
    tensor = torch.linspace(-2, 2, 2 * 28 * 28, dtype=torch.float64).reshape(2, 1, 28, 28)
    _assert_parity(compiled.model, reference, tensor, {"conv": reference[0], "dense": reference[4]})
    assert compiled.parameter_count == 31_530


@pytest.mark.parametrize("batch", [1, 2, 32])
def test_residual_fanout_gradients_accumulate_like_pytorch(batch):
    graph = _graph((4,), [("proj", "Linear", {"out_features": 4}), ("sum", "Add", {})], [
        ("x", "out", "proj", "in"),
        ("proj", "out", "sum", "a"),
        ("x", "out", "sum", "b"),
        ("sum", "out", "y", "in"),
    ])
    compiled = _compile(graph, seed=31)
    reference = nn.Linear(4, 4).double()
    tensor = torch.ones(batch, 4, dtype=torch.float64)
    _assert_parity(compiled.model, lambda x: reference(x) + x, tensor, {"proj": reference})
    projection, addition = compiled.plan.steps
    assert compiled.plan.input_slot not in projection.release_slots
    assert compiled.plan.input_slot in addition.release_slots
    assert compiled.plan.output_slot not in addition.release_slots


def test_split_and_concat_use_numeric_ports_and_release_unused_outputs():
    width = 12
    graph = _graph((width + 1,), [
        ("split", "Split", {"axis": -1, "sizes": [1] * (width + 1)}),
        ("cat", "Concat", {"axis": -1, "inputs_count": width}),
    ], [
        ("x", "out", "split", "in"),
        *(("split", f"out{width - 1 - i}", "cat", f"in{i}") for i in range(width)),
        ("cat", "out", "y", "in"),
    ])
    compiled = _compile(graph, seed=7)
    values = torch.arange(2 * (width + 1), dtype=torch.float64).reshape(2, width + 1)
    actual_input = values.clone().requires_grad_()
    expected_input = values.clone().requires_grad_()
    actual = compiled.model(actual_input)
    expected = expected_input[:, :width].flip(1)
    torch.testing.assert_close(actual, expected)
    actual.square().sum().backward()
    expected.square().sum().backward()
    torch.testing.assert_close(actual_input.grad, expected_input.grad)
    split, cat = compiled.plan.steps
    assert split.output_slots[-1] in split.release_slots
    assert split.output_slots[-1] not in cat.input_slots
    assert cat.input_slots == split.output_slots[:-1][::-1]
    with pytest.raises(FrozenInstanceError):
        cat.input_slots = ()


@pytest.mark.parametrize(
    "operator,attrs,shape,factory",
    [
        ("Conv1D", {"out_channels": 6, "kernel_size": 2, "groups": 2}, (4, 7),
         lambda: nn.Conv1d(4, 6, 2, groups=2)),
        ("LayerNorm", {"normalized_shape": [3, 4], "bias": False}, (3, 4),
         lambda: nn.LayerNorm((3, 4), bias=False)),
        ("BatchNorm2D", {}, (3, 4, 5), lambda: nn.BatchNorm2d(3)),
        ("GELU", {"approximate": "tanh"}, (3,), lambda: nn.GELU(approximate="tanh")),
        ("Sigmoid", {}, (3,), nn.Sigmoid),
        ("Tanh", {}, (3,), nn.Tanh),
        ("LeakyReLU", {"negative_slope": 0.2}, (3,), lambda: nn.LeakyReLU(0.2)),
        ("Softmax", {"dim": -2}, (2, 3), lambda: nn.Softmax(-2)),
        ("MaxPool1D", {"kernel_size": 2, "stride": 1}, (2, 5), lambda: nn.MaxPool1d(2, stride=1)),
        ("AvgPool1D", {"kernel_size": 3, "padding": 1}, (2, 5), lambda: nn.AvgPool1d(3, padding=1)),
        ("AvgPool2D", {"kernel_size": [2, 3], "stride": [1, 2]}, (2, 5, 7),
         lambda: nn.AvgPool2d((2, 3), stride=(1, 2))),
        ("AdaptiveAvgPool1D", {"output_size": 3}, (2, 5), lambda: nn.AdaptiveAvgPool1d(3)),
        ("AdaptiveAvgPool2D", {"output_size": [2, 3]}, (2, 5, 7), lambda: nn.AdaptiveAvgPool2d((2, 3))),
        ("Transpose", {"dim0": 1, "dim1": -1}, (2, 3, 4), lambda: lambda x: x.transpose(1, -1)),
        ("Reshape", {"shape": [2, -1]}, (4, 3), lambda: lambda x: x.reshape(x.shape[0], 2, -1)),
    ],
)
def test_other_registered_operators_run_forward(operator, attrs, shape, factory):
    compiled = _compile(_chain(shape, [("op", operator, attrs)]), seed=17)
    reference = factory()
    if isinstance(reference, nn.Module):
        reference = reference.double().eval()
    compiled.model.eval()
    tensor = torch.linspace(-1, 1, 2 * torch.Size(shape).numel(), dtype=torch.float64).reshape(2, *shape)
    pairs = {"op": reference} if compiled.plan.steps[0].module_key is not None else {}
    _assert_parity(compiled.model, reference, tensor, pairs)


def test_seeded_lazylinear_matches_default_initialization_without_global_rng_change():
    graph = _chain((3,), [("training", "LazyLinear", {"out_features": 4})])
    global_state = torch.get_rng_state().clone()
    first = _compile(graph, seed=19)
    second = _compile(graph, seed=19)
    assert torch.equal(torch.get_rng_state(), global_state)
    first_layer = first.model.layers["node_training"]
    second_layer = second.model.layers["node_training"]
    assert type(first_layer) is nn.Linear
    assert first.plan.steps[0].node.type == "LazyLinear"
    assert first.plan.steps[0].operator == "Linear"

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(19)
        reference = nn.Linear(3, 4, dtype=torch.float64)
    torch.testing.assert_close(first_layer.weight, reference.weight, rtol=0, atol=0)
    torch.testing.assert_close(first_layer.bias, reference.bias, rtol=0, atol=0)
    torch.testing.assert_close(first_layer.weight, second_layer.weight, rtol=0, atol=0)
    with torch.no_grad():
        first_layer.weight.zero_()
    assert torch.count_nonzero(second_layer.weight).item() == second_layer.weight.numel()
    assert tuple(first.model.parameters()) == tuple(first_layer.parameters())


@pytest.mark.parametrize("init_policy", ["xavier_uniform", "kaiming_normal"])
def test_custom_initializers_zero_bias_and_keep_seed_repeatable(init_policy):
    graph = _chain((4,), [("items", "Linear", {"out_features": 4})])
    first = _compile(graph, seed=7, init_policy=init_policy).model.layers["node_items"]
    second = _compile(graph, seed=7, init_policy=init_policy).model.layers["node_items"]
    torch.testing.assert_close(first.weight, second.weight, rtol=0, atol=0)
    assert first.bias.count_nonzero().item() == 0


def test_predict_detaches_identity_output_and_restores_mode_after_failure():
    identity = _compile(_chain((4,))).model.train()
    tensor = torch.ones(2, 4, dtype=torch.float64, requires_grad=True)
    output = predict(identity, tensor)
    assert torch.equal(output, tensor)
    assert not output.requires_grad
    assert identity.training

    graph = _chain((4,), [("norm", "BatchNorm1D", {}), ("drop", "Dropout", {"p": 0.5})])
    model = _compile(graph).model.train()
    norm = model.layers["node_norm"]
    dropout = model.layers["node_drop"].eval()
    with pytest.raises(NFError, match="shape"):
        predict(model, torch.ones(2, 5, dtype=torch.float64))
    assert model.training and norm.training and not dropout.training
    snapshot = norm.running_mean.clone()
    prediction = predict(model, tensor)
    assert not prediction.requires_grad
    assert torch.equal(snapshot, norm.running_mean)
    assert model.training and norm.training and not dropout.training
    model(tensor)
    assert not torch.equal(snapshot, norm.running_mean)
    assert norm.num_batches_tracked.item() == 1


def test_dropout_follows_torch_training_mode():
    model = _compile(_chain((32,), [("drop", "Dropout", {"p": 0.5})])).model
    tensor = torch.ones(2, 32, dtype=torch.float64)
    assert torch.equal(predict(model, tensor), tensor)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17)
        output = model.train()(tensor)
    assert set(output.flatten().tolist()) == {0.0, 2.0}


def test_float64_smooth_graph_passes_finite_difference_and_clipping_reports_raw_norm():
    graph = _chain((2,), [("dense", "Linear", {"out_features": 2}), ("activation", "Tanh", {})])
    model = _compile(graph, seed=4).model
    input_ = torch.tensor([[0.1, 0.3], [0.4, 0.2]], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(model, (input_,), eps=1e-6, atol=1e-9, rtol=1e-7)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    optimizer.zero_grad(set_to_none=True)
    assert all(parameter.grad is None for parameter in model.parameters())
    summary = backward_loss(model, model(input_).sum(), clip_max_norm=0.01)
    assert summary["dense"] > 0.01
    norm = torch.linalg.vector_norm(torch.cat([p.grad.flatten() for p in model.parameters()]))
    assert norm.item() <= 0.01
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    assert all(parameter.grad is None for parameter in model.parameters())


def test_backward_rejects_non_finite_loss_or_gradient():
    model = _compile(_chain((2,), [("dense", "Linear", {"out_features": 2})]), seed=4).model
    tensor = torch.ones(1, 2, dtype=torch.float64)
    output = model(tensor)
    with pytest.raises(NFError) as error:
        backward_loss(model, output.sum() * torch.nan)
    assert error.value.code == "E500_NON_FINITE_LOSS"
    assert all(parameter.grad is None for parameter in model.parameters())
    with pytest.raises(NFError) as error:
        backward_loss(model, (output - output.detach()).sqrt().sum())
    assert error.value.code == "E500_NON_FINITE_GRADIENT"
    assert error.value.node_id == "dense"


@pytest.mark.parametrize("kwargs,code", [
    ({"init_policy": "unknown"}, "E400_INIT_POLICY"),
    ({"seed": -1}, "E400_SEED"), ({"seed": True}, "E400_SEED"),
    ({"check_outputs": "false"}, "E400_OUTPUT_CONTRACT"),
    ({"device": "not-a-device"}, "E500_DEVICE"),
])
def test_compile_policy_errors_are_structured(kwargs, code):
    with pytest.raises(NFError) as error:
        _compile(_chain((2,)), **kwargs)
    assert error.value.code == code


def test_compiler_rejects_raw_graph_and_wrong_param_count():
    graph = load_graph("examples/mlp.nfir.json")
    with pytest.raises(NFError) as error:
        compile_graph(graph)
    assert error.value.code == "E400_UNVALIDATED_GRAPH"
    validated = validate(graph).require_valid()
    with pytest.raises(NFError) as error:
        compile_graph(replace(validated, parameter_count=0))
    assert error.value.code == "E400_PARAMETER_COUNT"


def test_output_validation_and_backend_errors_point_to_the_failing_node():
    model = _compile(_chain((4,), [("norm", "BatchNorm1D", {})])).model
    with pytest.raises(NFError) as error:
        model(torch.ones(1, 4, dtype=torch.float64))
    assert error.value.code == "E400_FORWARD"
    assert error.value.node_id == "norm"
    assert error.value.cause_type == "ValueError"

    remove_hook = model.layers["node_norm"].register_forward_hook(lambda _m, _args, result: result[:, :3])
    try:
        with pytest.raises(NFError) as error:
            model(torch.ones(2, 4, dtype=torch.float64))
        assert error.value.code == "E400_OUTPUT_CONTRACT"
        assert error.value.node_id == "norm"
        assert error.value.port == "out"
    finally:
        remove_hook.remove()
