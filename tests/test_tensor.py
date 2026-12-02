from dataclasses import FrozenInstanceError

import pytest
import torch

from neural_forge.diagnostics import NFError
from neural_forge.runtime import (
    FiniteSummary,
    TensorPolicy,
    TensorSpec,
    estimate_tensor_bytes,
    finite_summary,
    move_batch,
    validate_tensor,
)


@pytest.mark.parametrize("batch_size", [1, 32])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("contiguous", [True, False])
def test_validate_returns_original_tensor(batch_size, dtype, contiguous):
    tensor = torch.zeros((batch_size, 3, 2), dtype=getattr(torch, dtype)).transpose(1, 2)
    if contiguous:
        tensor = tensor.contiguous()
    assert tensor.is_contiguous() is contiguous
    assert validate_tensor(tensor, TensorSpec((None, 2, 3), dtype=dtype), TensorPolicy()) is tensor


def test_small_float64_operation_matches_independent_expected_values():
    tensor = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float64)
    original = validate_tensor(tensor, TensorSpec((2, 2), dtype="float64"), TensorPolicy())
    result = original @ torch.tensor([2.0, -3.0], dtype=torch.float64)
    torch.testing.assert_close(result, torch.tensor([-4.0, -6.0], dtype=torch.float64))


def test_spec_owns_immutable_shape_and_byte_estimation_is_logical():
    shape = [None, 2, 3]
    spec = TensorSpec(shape)
    shape[1] = 7
    assert spec.shape == (None, 2, 3)
    with pytest.raises(FrozenInstanceError):
        spec.dtype = "float64"
    assert estimate_tensor_bytes(spec, batch_size=32) == 768
    assert estimate_tensor_bytes(TensorSpec((2, 3), dtype="float64")) == 48
    with pytest.raises(NFError, match="positive batch size"):
        estimate_tensor_bytes(spec)
    with pytest.raises(NFError, match="does not match the fixed tensor batch"):
        estimate_tensor_bytes(TensorSpec((2, 3)), batch_size=3)


@pytest.mark.parametrize(
    ("kwargs", "code"),
    [
        ({"shape": (None,)}, "E300_SHAPE_MISMATCH"),
        ({"shape": (None, True)}, "E300_SHAPE_MISMATCH"),
        ({"shape": (None, None)}, "E300_SHAPE_MISMATCH"),
        ({"shape": (None, 0)}, "E300_SHAPE_MISMATCH"),
        ({"shape": (None, 1_001, 1_000)}, "E300_TENSOR_LIMIT"),
        ({"shape": (None, 2), "dtype": "float16"}, "E300_DTYPE_MISMATCH"),
        ({"shape": (None, 2), "layout": "sparse"}, "E300_LAYOUT_MISMATCH"),
    ],
)
def test_invalid_specs_raise_diagnostics(kwargs, code):
    with pytest.raises(NFError) as failure:
        TensorSpec(**kwargs)
    assert failure.value.code == code


@pytest.mark.parametrize(
    ("kwargs", "code"),
    [
        ({"device": "auto"}, "E500_DEVICE"),
        ({"max_batch_elements": True}, "E300_TENSOR_LIMIT"),
        ({"max_batch_elements": 0}, "E300_TENSOR_LIMIT"),
        ({"check_input_finite": 1}, "E300_TENSOR_POLICY"),
    ],
)
def test_invalid_policies_raise_diagnostics(kwargs, code):
    with pytest.raises(NFError) as failure:
        TensorPolicy(**kwargs)
    assert failure.value.code == code


@pytest.mark.parametrize(
    ("tensor", "spec", "code"),
    [
        (torch.zeros(3), TensorSpec((None, 3)), "E300_SHAPE_MISMATCH"),
        (torch.zeros(0, 3), TensorSpec((None, 3)), "E300_SHAPE_MISMATCH"),
        (torch.zeros(2, 3), TensorSpec((4, 3)), "E300_SHAPE_MISMATCH"),
        (torch.zeros(2, 3), TensorSpec((None, 2)), "E300_SHAPE_MISMATCH"),
        (torch.zeros(2, 3, dtype=torch.float64), TensorSpec((None, 3)), "E300_DTYPE_MISMATCH"),
        (torch.zeros(2, 3, device="meta"), TensorSpec((None, 3)), "E500_DEVICE"),
        (torch.zeros(2, 3).to_sparse(), TensorSpec((None, 3)), "E300_LAYOUT_MISMATCH"),
        ([[0.0, 1.0]], TensorSpec((None, 2)), "E300_TENSOR_TYPE"),
    ],
)
def test_validation_rejects_metadata_mismatch(tensor, spec, code):
    with pytest.raises(NFError) as failure:
        validate_tensor(tensor, spec, TensorPolicy())
    assert failure.value.code == code


def test_guard_rejects_batch_before_finite_check(monkeypatch):
    def unexpected_finite_check(_tensor):
        pytest.fail("element guard must run before checking values")

    monkeypatch.setattr(torch, "isfinite", unexpected_finite_check)
    with pytest.raises(NFError) as failure:
        validate_tensor(torch.zeros(2, 3), TensorSpec((None, 3)), TensorPolicy(max_batch_elements=5))
    assert failure.value.code == "E300_TENSOR_LIMIT"


def test_finite_summary_reports_counts_and_policy_can_disable_input_check():
    tensor = torch.tensor([[1.0, float("nan"), float("inf"), float("-inf")]])
    summary = finite_summary(tensor)
    assert summary == FiniteSummary(elements=4, nan=1, positive_inf=1, negative_inf=1)
    assert not summary.is_finite
    assert finite_summary(torch.tensor([1.0])).is_finite
    assert finite_summary(torch.tensor([1])).is_finite

    spec = TensorSpec((None, 4))
    with pytest.raises(NFError) as failure:
        validate_tensor(tensor, spec, TensorPolicy())
    assert failure.value.code == "E500_NON_FINITE"
    assert failure.value.actual == {"elements": 4, "nan": 1, "positive_inf": 1, "negative_inf": 1}
    assert validate_tensor(tensor, spec, TensorPolicy(check_input_finite=False)) is tensor


@pytest.mark.parametrize(
    ("tensor", "code"),
    [
        (torch.empty(1, device="meta"), "E500_DEVICE"),
        (torch.tensor([1 + 2j]), "E300_DTYPE_MISMATCH"),
    ],
)
def test_finite_summary_rejects_unsupported_values(tensor, code):
    with pytest.raises(NFError) as failure:
        finite_summary(tensor)
    assert failure.value.code == code


@pytest.mark.parametrize(
    ("task", "targets", "output_spec"),
    [
        ("multiclass", torch.tensor([0, 1]), TensorSpec((None, 2))),
        ("binary", torch.tensor([[0.0], [0.5]]), TensorSpec((None, 1))),
        (
            "regression",
            torch.tensor([[7.0], [-4.0]], dtype=torch.float64),
            TensorSpec((2, 1), dtype="float64"),
        ),
    ],
)
def test_move_batch_preserves_values_and_dtypes_for_valid_targets(task, targets, output_spec):
    inputs = torch.zeros((2, 3), dtype=getattr(torch, output_spec.dtype))
    result = move_batch(
        inputs,
        targets,
        TensorSpec((None, 3), dtype=output_spec.dtype),
        TensorPolicy(),
        task=task,
        output_spec=output_spec,
    )
    assert result[0] is inputs
    assert result[1] is targets


@pytest.mark.parametrize(
    ("task", "targets", "output_spec", "code"),
    [
        ("unknown", torch.tensor([1, 0]), TensorSpec((None, 2)), "E300_TASK_MISMATCH"),
        ("multiclass", torch.tensor([1, 0]), TensorSpec((3, 2)), "E300_SHAPE_MISMATCH"),
        ("multiclass", torch.tensor([0, 0]), TensorSpec((None, 1)), "E300_TASK_MISMATCH"),
        ("multiclass", torch.tensor([1.0, 0.0]), TensorSpec((None, 2)), "E300_DTYPE_MISMATCH"),
        ("multiclass", torch.tensor([0, 2]), TensorSpec((None, 2)), "E300_TARGET_RANGE"),
        ("multiclass", torch.empty(2, dtype=torch.int64, device="meta"), TensorSpec((None, 2)), "E500_DEVICE"),
        ("binary", torch.tensor([[-0.1], [1.0]]), TensorSpec((None, 1)), "E300_TARGET_RANGE"),
        ("binary", torch.tensor([[float("nan")], [1.0]]), TensorSpec((None, 1)), "E500_NON_FINITE"),
        ("regression", torch.tensor([1.0, 2.0]), TensorSpec((None, 1)), "E300_SHAPE_MISMATCH"),
        ("regression", torch.zeros(2, 1), TensorSpec((None, 1), dtype="float64"), "E300_DTYPE_MISMATCH"),
    ],
)
def test_move_batch_rejects_invalid_labels(task, targets, output_spec, code):
    with pytest.raises(NFError) as failure:
        move_batch(
            torch.zeros(2, 3),
            targets,
            TensorSpec((None, 3)),
            TensorPolicy(),
            task=task,
            output_spec=output_spec,
        )
    assert failure.value.code == code


def test_explicit_unavailable_cuda_fails_instead_of_falling_back(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(NFError) as failure:
        validate_tensor(torch.zeros(1, 2), TensorSpec((None, 2)), TensorPolicy(device="cuda"))
    assert failure.value.code == "E500_DEVICE"


def test_bad_cuda_index_is_rejected_before_device_initialization(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    with pytest.raises(NFError) as failure:
        validate_tensor(torch.zeros(1, 2), TensorSpec((None, 2)), TensorPolicy(device="cuda:99999"))
    assert failure.value.code == "E500_DEVICE"


def test_cuda_initialization_failure_is_an_explicit_device_error(monkeypatch):
    def fail_initialization():
        raise RuntimeError("driver failed")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", fail_initialization)
    with pytest.raises(NFError) as failure:
        validate_tensor(torch.zeros(1, 2), TensorSpec((None, 2)), TensorPolicy(device="cuda"))
    assert failure.value.code == "E500_DEVICE"
    assert failure.value.cause_type == "RuntimeError"



@pytest.mark.parametrize(
    ("error", "code"),
    [(torch.OutOfMemoryError("allocation failed"), "E500_OOM"), (RuntimeError("transfer failed"), "E500_DEVICE")],
)
def test_transfer_errors_are_reported_with_stable_codes(monkeypatch, error, code):
    def fail_transfer(_self, **_kwargs):
        raise error

    monkeypatch.setattr(torch.Tensor, "to", fail_transfer)
    with pytest.raises(NFError) as failure:
        move_batch(
            torch.zeros(1, 2),
            torch.tensor([0]),
            TensorSpec((None, 2)),
            TensorPolicy(),
            task="multiclass",
            output_spec=TensorSpec((None, 2)),
        )
    assert failure.value.code == code


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device is unavailable to the installed PyTorch")
def test_cuda_device_transfer_and_backward():
    spec = TensorSpec((None, 2))
    policy = TensorPolicy(device=f"cuda:{torch.cuda.current_device()}")
    inputs, targets = move_batch(
        torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
        torch.tensor([0, 1]),
        spec,
        policy,
        task="multiclass",
        output_spec=spec,
    )
    assert validate_tensor(inputs, spec, TensorPolicy(device="cuda")) is inputs
    assert targets.device == inputs.device

    inputs.requires_grad_()
    loss = inputs.square().sum()
    loss.backward()
    assert loss.item() == 30.0
    torch.testing.assert_close(inputs.grad.cpu(), torch.tensor([[2.0, 4.0], [6.0, 8.0]]))
