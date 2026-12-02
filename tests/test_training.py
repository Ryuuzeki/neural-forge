import json

import pytest
import torch
from torch.nn import functional as F

from neural_forge import parse_graph, validate
from neural_forge.diagnostics import NFError
from neural_forge.runtime.compiler import compile_graph
from neural_forge.training import (
    DatasetSplit,
    TrainConfig,
    TrainingDataset,
    evaluate,
    regression_dataset,
    train,
    xor_dataset,
)


@pytest.fixture(scope="module", autouse=True)
def _limit_torch_threads_for_tiny_fixtures():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def _compiled(width, ops=(), dtype="float32", seed=42):
    declarations = [("Input", {"shape": [None, width], "dtype": dtype}), *ops, ("Output", {})]
    graph = parse_graph(json.dumps({
        "schema_version": "1.0", "name": "Supervised fixture",
        "nodes": [{"id": f"n{i}", "type": operator, "attrs": attrs}
                  for i, (operator, attrs) in enumerate(declarations)],
        "edges": [
            {"from": {"node": f"n{i}", "port": "out"}, "to": {"node": f"n{i + 1}", "port": "in"}}
            for i in range(len(declarations) - 1)
        ],
    }))
    return compile_graph(validate(graph).require_valid(), seed=seed)


def test_xor_fixture_overfits_using_the_handbook_training_configuration():
    compiled = _compiled(2, [("Linear", {"out_features": 8}), ("Tanh", {}), ("Linear", {"out_features": 1})])
    dataset = xor_dataset()
    config = TrainConfig("binary", 0.05, epochs=500, batch_size=4)
    records = []
    result = train(compiled, dataset, config, on_epoch=records.append)

    assert result.status == "COMPLETED"
    assert result.batches_completed == len(result.epochs) == 500
    assert records == list(result.epochs)
    assert result.epochs[-1].train.loss < result.epochs[0].train.loss
    assert result.epochs[-1].validation is None and result.test is None

    fit = evaluate(compiled, dataset.train, config)
    assert fit.sample_count == 4 and fit.accuracy == 1.0


def test_regression_meets_validation_mse_target_on_distinct_reproducible_splits():
    dataset = regression_dataset()
    again = regression_dataset(seed=42)
    splits = [dataset.train, dataset.validation, dataset.test]
    for actual, expected in zip(splits, (again.train, again.validation, again.test)):
        torch.testing.assert_close(actual.inputs, expected.inputs, rtol=0, atol=0)
        torch.testing.assert_close(actual.targets, 3 * actual.inputs + 2, rtol=0, atol=0)

    example_ids = [set(split.inputs.flatten().tolist()) for split in splits]
    assert len(set.union(*example_ids)) == sum(map(len, splits)) == 192
    assert min(set.union(*example_ids)) == -1 and max(set.union(*example_ids)) == 1

    config = TrainConfig("regression", 0.05, "sgd", epochs=200, batch_size=32)
    compiled = _compiled(1, [("Linear", {"out_features": 1})])
    result = train(compiled, dataset, config)
    assert result.status == "COMPLETED"
    assert result.batches_completed == 800
    assert result.epochs[-1].validation.loss <= 0.01
    assert result.epochs[-1].validation.sample_count == len(dataset.validation)
    assert result.epochs[-1].validation.accuracy is None
    assert result.test.loss <= 0.01 and result.test.sample_count == len(dataset.test)


@pytest.mark.parametrize(
    "name,factory,options,torch_options",
    [
        ("sgd", torch.optim.SGD, {"momentum": 0.7, "weight_decay": 0.01},
         {"momentum": 0.7, "weight_decay": 0.01}),
        ("adam", torch.optim.Adam, {"betas": [0.8, 0.99], "eps": 1e-7},
         {"betas": (0.8, 0.99), "eps": 1e-7, "weight_decay": 0.0}),
        ("adamw", torch.optim.AdamW, {}, {"weight_decay": 0.0}),
        ("rmsprop", torch.optim.RMSprop, {"alpha": 0.95}, {"alpha": 0.95, "weight_decay": 0.0}),
    ],
)
def test_one_optimizer_step_matches_an_independent_torch_reference(name, factory, options, torch_options):
    compiled = _compiled(1, [("Linear", {"out_features": 1})], dtype="float64")
    reference = torch.nn.Linear(1, 1).double()
    layer = compiled.model.layers["node_n1"]
    reference.load_state_dict(layer.state_dict())
    inputs = torch.tensor([[-0.3], [0.1], [0.7]], dtype=torch.float64)
    targets = torch.tensor([[-0.2], [0.4], [1.3]], dtype=torch.float64)
    split = DatasetSplit(inputs, targets)
    config = TrainConfig("regression", 0.02, name, batch_size=3, **options)
    result = train(compiled, TrainingDataset(split), config)

    optimizer = factory(reference.parameters(), lr=0.02, **torch_options)
    optimizer.zero_grad(set_to_none=True)
    F.mse_loss(reference(inputs), targets).backward()
    optimizer.step()
    torch.testing.assert_close(layer.weight, reference.weight, rtol=0, atol=1e-12)
    torch.testing.assert_close(layer.bias, reference.bias, rtol=0, atol=1e-12)
    assert result.batches_completed == 1


def test_evaluation_weights_short_batches_and_preserves_mixed_mode():
    compiled = _compiled(1, [("Dropout", {"p": 0.5})])
    compiled.model.train()
    dropout = compiled.model.layers["node_n1"].eval()
    split = DatasetSplit(torch.tensor([[1.0], [1.0], [10.0]]), torch.zeros((3, 1)))
    result = evaluate(compiled, split, TrainConfig("regression", 0.01, batch_size=2))
    assert result.sample_count == 3
    assert result.loss == pytest.approx(34.0)
    assert result.mae == pytest.approx(4.0)
    assert compiled.model.training and not dropout.training


def test_evaluation_computes_cross_entropy_and_logit_based_accuracy():
    inputs = torch.tensor([[2.0, -1.0, 0.0], [0.0, 3.0, -1.0], [0.0, 2.0, 1.0]])
    targets = torch.tensor([0, 1, 2], dtype=torch.long)
    split = DatasetSplit(inputs, targets)
    result = evaluate(_compiled(3), split, TrainConfig("multiclass", 0.01, batch_size=2))
    assert result.sample_count == 3
    assert result.accuracy == pytest.approx(2 / 3)
    assert result.loss == pytest.approx(F.cross_entropy(inputs, targets).item())


def test_cancel_during_training_leaves_only_finished_updates_and_restores_mode():
    compiled = _compiled(1, [("Linear", {"out_features": 1})])
    compiled.model.eval()
    config = TrainConfig("regression", 0.05, "sgd", epochs=9, batch_size=8)
    polls = iter((False, True))
    records = []
    result = train(compiled, regression_dataset(), config, on_epoch=records.append, is_cancelled=lambda: next(polls))
    assert result.status == "CANCELLED"
    assert result.batches_completed == 1
    assert result.epochs == () and result.test is None
    assert records == []
    assert not compiled.model.training


def test_cancel_after_epoch_preserves_completed_record_and_skips_test_evaluation():
    records = []
    compiled = _compiled(1, [("Linear", {"out_features": 1})])
    config = TrainConfig("regression", 0.05, "sgd", epochs=2, batch_size=32)
    result = train(compiled, regression_dataset(), config, on_epoch=records.append, is_cancelled=lambda: bool(records))
    assert result.status == "CANCELLED"
    assert result.batches_completed == 4
    assert len(result.epochs) == 1 and result.epochs[0].validation is not None
    assert result.test is None


def test_dropout_training_is_seeded_and_reentrant_runs_fail_cleanly():
    graph_ops = [("Linear", {"out_features": 1}), ("Dropout", {"p": 0.25})]
    config = TrainConfig("regression", 0.05, "sgd", epochs=2, batch_size=32, seed=11)
    dataset = regression_dataset(seed=11)
    rng = torch.get_rng_state().clone()
    first = _compiled(1, graph_ops)
    second = _compiled(1, graph_ops)

    def assert_busy(_):
        with pytest.raises(NFError) as error:
            train(second, dataset, config)
        assert error.value.code == "E400_TRAIN_BUSY"

    result = train(first, dataset, config, on_epoch=assert_busy)
    assert result == train(second, dataset, config)
    assert torch.equal(rng, torch.get_rng_state())
    for first_parameter, second_parameter in zip(first.model.parameters(), second.model.parameters()):
        torch.testing.assert_close(first_parameter, second_parameter, rtol=0, atol=0)


@pytest.mark.parametrize("updates", [
    {"task": "bad"}, {"optimizer": "unknown"}, {"learning_rate": float("nan")}, {"epochs": 1001},
    {"batch_size": True}, {"batch_size": 129}, {"learning_rate": -1}, {"seed": True},
    {"momentum": 0.4}, {"eps": 0}, {"alpha": 1}, {"betas": [0.9]}, {"betas": [1.0, 0.5]},
    {"clip_max_norm": float("inf")}, {"weight_decay": -0.1}, {"learning_rate": 10 ** 500},
])
def test_train_config_rejects_invalid_options(updates):
    args = {"task": "regression", "learning_rate": 0.01} | updates
    with pytest.raises(NFError) as error:
        TrainConfig(**args)
    assert error.value.code == "E300_TRAIN_CONFIG"


def test_task_mismatch_and_invalid_labels_fail_before_a_model_update():
    terminal = [("Linear", {"out_features": 1}), ("Sigmoid", {})]
    with pytest.raises(NFError) as error:
        train(_compiled(2, terminal), xor_dataset(), TrainConfig("binary", 0.01))
    assert error.value.code == "E300_TASK_MISMATCH"

    with pytest.raises(NFError) as error:
        train(_compiled(2, [("Linear", {"out_features": 1})]), xor_dataset(), TrainConfig("multiclass", 0.01))
    assert error.value.code == "E300_TASK_MISMATCH"

    compiled = _compiled(2, [("Linear", {"out_features": 2})])
    prior = [parameter.detach().clone() for parameter in compiled.model.parameters()]
    inputs = torch.ones(2, 2)
    float_labels = DatasetSplit(inputs, torch.ones(2))
    with pytest.raises(NFError) as error:
        train(compiled, TrainingDataset(float_labels), TrainConfig("multiclass", 0.01))
    assert error.value.code == "E300_DTYPE_MISMATCH"
    for before, after in zip(prior, compiled.model.parameters()):
        torch.testing.assert_close(before, after, rtol=0, atol=0)


def test_bad_splits_and_evaluation_non_finite_values_fail_with_diagnostics():
    with pytest.raises(NFError) as error:
        DatasetSplit(torch.empty((0, 1)), torch.empty((0, 1)))
    assert error.value.code == "E300_DATASET"
    split = DatasetSplit(torch.ones(2, 1), torch.ones(2, 1))
    with pytest.raises(NFError) as error:
        TrainingDataset(split, validation=split)
    assert error.value.code == "E300_DATASET"

    huge = DatasetSplit(torch.tensor([[1e30]]), torch.zeros((1, 1)))
    with pytest.raises(NFError) as error:
        evaluate(_compiled(1), huge, TrainConfig("regression", 0.1))
    assert error.value.code == "E500_NON_FINITE_LOSS"
