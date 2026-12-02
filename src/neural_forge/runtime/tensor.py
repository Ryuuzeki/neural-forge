"""Validate PyTorch tensors and make batch transfers explicit."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import prod
import re
from typing import TYPE_CHECKING, Literal

from neural_forge.diagnostics import NFError

if TYPE_CHECKING:
    import torch

_MAX_SAMPLE_ELEMENTS = 1_000_000
_DTYPE_BYTES = {"float32": 4, "float64": 8}
_DEVICE = re.compile(r"cpu|cuda(?::(?:0|[1-9][0-9]*))?")


@dataclass(frozen=True, slots=True)
class TensorSpec:
    """Describe a strided float tensor with an optional dynamic batch."""

    shape: tuple[int | None, ...]
    dtype: Literal["float32", "float64"] = "float32"
    layout: Literal["strided"] = "strided"

    def __post_init__(self) -> None:
        if not isinstance(self.shape, (tuple, list)) or not 2 <= len(self.shape) <= 4:
            raise NFError(
                "E300_SHAPE_MISMATCH",
                "A tensor specification must have rank 2 through 4",
                hint="Provide a batch dimension followed by one to three sample dimensions.",
            )
        shape = tuple(self.shape)
        for index, dimension in enumerate(shape):
            if index == 0 and dimension is None:
                continue
            if type(dimension) is not int or dimension <= 0:
                raise NFError(
                    "E300_SHAPE_MISMATCH",
                    "Tensor dimensions must be positive integers",
                    hint="Use None only for the first dimension to represent a dynamic batch.",
                )
        object.__setattr__(self, "shape", shape)

        sample_elements = prod(shape[1:])
        if sample_elements > _MAX_SAMPLE_ELEMENTS:
            raise NFError(
                "E300_TENSOR_LIMIT",
                "The tensor specification exceeds the sample element limit",
                expected=_MAX_SAMPLE_ELEMENTS,
                actual=sample_elements,
                hint="Reduce the sample dimensions.",
            )
        if not isinstance(self.dtype, str) or self.dtype not in _DTYPE_BYTES:
            raise NFError(
                "E300_DTYPE_MISMATCH",
                "The tensor specification dtype is unsupported",
                expected=list(_DTYPE_BYTES),
                hint="Choose float32 for normal execution or float64 for numerical checks.",
            )
        if self.layout != "strided":
            raise NFError(
                "E300_LAYOUT_MISMATCH",
                "The tensor specification layout is unsupported",
                expected="strided",
                hint="Use the strided layout for dense tensors.",
            )


@dataclass(frozen=True, slots=True)
class TensorPolicy:
    """Configure the execution device and per-tensor validation limits."""

    device: str = "cpu"
    max_batch_elements: int = 128 * _MAX_SAMPLE_ELEMENTS
    check_input_finite: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.device, str) or not _DEVICE.fullmatch(self.device):
            raise NFError(
                "E500_DEVICE",
                "The device request is unsupported",
                hint="Use cpu, cuda, or cuda followed by a device index.",
            )
        if type(self.max_batch_elements) is not int or self.max_batch_elements <= 0:
            raise NFError(
                "E300_TENSOR_LIMIT",
                "max_batch_elements must be a positive integer",
                hint="Set an element limit greater than zero.",
            )
        if type(self.check_input_finite) is not bool:
            raise NFError(
                "E300_TENSOR_POLICY",
                "check_input_finite must be a boolean",
                hint="Use True to check input values or False to skip that check.",
            )


@dataclass(frozen=True, slots=True)
class FiniteSummary:
    """Count non-finite tensor values without reporting sample data."""

    elements: int
    nan: int
    positive_inf: int
    negative_inf: int

    @property
    def is_finite(self) -> bool:
        return self.nan == self.positive_inf == self.negative_inf == 0


def estimate_tensor_bytes(spec: TensorSpec, batch_size: int | None = None) -> int:
    """Estimate logical tensor bytes without allocating or measuring storage."""
    batch_dimension = spec.shape[0]
    if batch_size is None:
        batch_size = batch_dimension
    if type(batch_size) is not int or batch_size < 1:
        raise NFError(
            "E300_SHAPE_MISMATCH",
            "A positive batch size is required",
            hint="Pass a positive batch_size for a dynamic batch.",
        )
    if batch_dimension is not None and batch_size != batch_dimension:
        raise NFError(
            "E300_SHAPE_MISMATCH",
            "The requested batch size does not match the fixed tensor batch",
            expected=batch_dimension,
            actual=batch_size,
            hint="Use the batch size declared in the tensor specification.",
        )
    return batch_size * prod(spec.shape[1:]) * _DTYPE_BYTES[spec.dtype]


def _resolve_device(device: str) -> torch.device:
    import torch

    if device == "cpu":
        return torch.device(device)
    try:
        if not torch.cuda.is_available():
            raise NFError(
                "E500_DEVICE",
                "CUDA was requested but is unavailable",
                actual=device,
                hint="Use CPU or install a CUDA-enabled PyTorch build with a compatible driver.",
            )
        _, separator, index = device.partition(":")
        if not separator:
            return torch.device("cuda", torch.cuda.current_device())
        device_count = torch.cuda.device_count()
    except RuntimeError as exc:
        raise NFError(
            "E500_DEVICE",
            "PyTorch could not initialize the requested CUDA device",
            actual=device,
            hint="Check the installed driver and CUDA-enabled PyTorch build.",
            cause_type=type(exc).__name__,
        ) from exc
    # Check index length before converting an arbitrary device string.
    max_index = str(device_count - 1)
    if device_count == 0 or len(index) > len(max_index) or int(index) >= device_count:
        raise NFError(
            "E500_DEVICE",
            "The requested CUDA device index is unavailable",
            expected={"device_count": device_count},
            actual=device,
            hint="Choose an available CUDA device index.",
        )
    return torch.device("cuda", int(index))


def _check_dense_tensor(tensor: torch.Tensor, label: str) -> None:
    import torch

    if not isinstance(tensor, torch.Tensor):
        raise NFError(
            "E300_TENSOR_TYPE",
            f"{label} must be a PyTorch tensor",
            expected="torch.Tensor",
            actual=type(tensor).__name__,
            hint="Build a PyTorch tensor at the data boundary.",
        )
    if tensor.layout != torch.strided or tensor.is_nested:
        raise NFError(
            "E300_LAYOUT_MISMATCH",
            f"{label} must use a dense strided layout",
            expected="strided",
            actual="nested" if tensor.is_nested else str(tensor.layout),
            hint="Supply a dense strided tensor.",
        )


def _check_shape_dtype_limit(
    tensor: torch.Tensor,
    shape: tuple[int | None, ...],
    dtype: str,
    policy: TensorPolicy,
    label: str,
) -> None:
    import torch

    _check_dense_tensor(tensor, label)
    if (
        tensor.ndim != len(shape)
        or tensor.shape[0] <= 0
        or (shape[0] is not None and tensor.shape[0] != shape[0])
        or tuple(tensor.shape[1:]) != shape[1:]
    ):
        raise NFError(
            "E300_SHAPE_MISMATCH",
            f"{label} shape does not match the specification",
            expected=list(shape),
            actual=list(tensor.shape),
            hint="Use a nonempty batch with the declared dimensions.",
        )
    if tensor.dtype != getattr(torch, dtype):
        raise NFError(
            "E300_DTYPE_MISMATCH",
            f"{label} dtype does not match the specification",
            expected=dtype,
            actual=str(tensor.dtype).removeprefix("torch."),
            hint="Supply data with the required dtype.",
        )
    elements = tensor.numel()
    if elements > policy.max_batch_elements:
        raise NFError(
            "E300_TENSOR_LIMIT",
            f"{label} exceeds the batch element limit",
            expected=policy.max_batch_elements,
            actual=elements,
            hint="Reduce the batch or sample dimensions.",
        )


def finite_summary(tensor: torch.Tensor) -> FiniteSummary:
    """Return counts of NaN, positive infinity, and negative infinity."""
    import torch

    _check_dense_tensor(tensor, "Tensor")
    if tensor.device.type not in ("cpu", "cuda"):
        raise NFError(
            "E500_DEVICE",
            "Finite checks require a materialized CPU or CUDA tensor",
            actual=str(tensor.device),
            hint="Use a tensor with real storage on CPU or CUDA.",
        )
    if tensor.is_complex() or tensor.is_quantized:
        raise NFError(
            "E300_DTYPE_MISMATCH",
            "Finite checks require real unquantized values",
            actual=str(tensor.dtype).removeprefix("torch."),
            hint="Use a real floating-point or integer tensor.",
        )
    elements = tensor.numel()
    if not tensor.is_floating_point():
        return FiniteSummary(elements, 0, 0, 0)
    return FiniteSummary(
        elements,
        torch.isnan(tensor).count_nonzero().item(),
        torch.isposinf(tensor).count_nonzero().item(),
        torch.isneginf(tensor).count_nonzero().item(),
    )


def _check_finite(tensor: torch.Tensor, label: str) -> None:
    import torch

    if not torch.isfinite(tensor).all().item():
        raise NFError(
            "E500_NON_FINITE",
            f"{label} contains non-finite values",
            actual=asdict(finite_summary(tensor)),
            hint="Check the data and upstream computations for NaN or infinity.",
        )


def validate_tensor(tensor: torch.Tensor, spec: TensorSpec, policy: TensorPolicy) -> torch.Tensor:
    """Return the original tensor if its metadata and values satisfy the policy."""
    _check_shape_dtype_limit(tensor, spec.shape, spec.dtype, policy, "Input")
    device = _resolve_device(policy.device)
    if tensor.device != device:
        raise NFError(
            "E500_DEVICE",
            "Input is on a different device from the execution policy",
            expected=str(device),
            actual=str(tensor.device),
            hint="Transfer the batch explicitly before execution.",
        )
    if policy.check_input_finite:
        _check_finite(tensor, "Input")
    return tensor


def move_batch(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    spec: TensorSpec,
    policy: TensorPolicy,
    *,
    task: Literal["multiclass", "binary", "regression"],
    output_spec: TensorSpec,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate a labeled batch and explicitly transfer it without changing dtypes."""
    import torch

    if task not in ("multiclass", "binary", "regression"):
        raise NFError(
            "E300_TASK_MISMATCH",
            "The batch task is unsupported",
            expected=["multiclass", "binary", "regression"],
            hint="Select one of the supported batch tasks.",
        )

    _check_shape_dtype_limit(inputs, spec.shape, spec.dtype, policy, "Input")
    batch_size = inputs.shape[0]
    output_batch = output_spec.shape[0]
    if output_batch is not None and output_batch != batch_size:
        raise NFError(
            "E300_SHAPE_MISMATCH",
            "The output specification batch does not match the input batch",
            expected=output_batch,
            actual=batch_size,
            hint="Use a dynamic output batch or match the input batch size.",
        )
    if task == "multiclass":
        if len(output_spec.shape) != 2 or output_spec.shape[1] < 2:
            raise NFError(
                "E300_TASK_MISMATCH",
                "Multiclass logits must have shape [batch, classes] with at least two classes",
                actual=list(output_spec.shape),
                hint="Set the output width to the number of classes.",
            )
        _check_shape_dtype_limit(targets, (batch_size,), "int64", policy, "Target")
    else:
        target_shape = (batch_size, *output_spec.shape[1:])
        _check_shape_dtype_limit(targets, target_shape, output_spec.dtype, policy, "Target")

    if inputs.device != targets.device or inputs.device.type not in ("cpu", "cuda"):
        raise NFError(
            "E500_DEVICE",
            "Input and target must be on the same CPU or CUDA device",
            expected=str(inputs.device),
            actual=str(targets.device),
            hint="Create the complete batch on CPU or one CUDA device before transfer.",
        )
    if policy.check_input_finite:
        _check_finite(inputs, "Input")
        if task != "multiclass":
            _check_finite(targets, "Target")

    if task == "multiclass" and ((targets < 0) | (targets >= output_spec.shape[1])).any().item():
        raise NFError(
            "E300_TARGET_RANGE",
            "Multiclass target indices are outside the class range",
            expected=[0, output_spec.shape[1] - 1],
            hint="Use zero-based integer class indices.",
        )
    if task == "binary" and not ((targets >= 0) & (targets <= 1)).all().item():
        raise NFError(
            "E300_TARGET_RANGE",
            "Binary targets must be in the inclusive range [0, 1]",
            expected=[0, 1],
            hint="Use labels or probabilities in the inclusive range [0, 1].",
        )

    device = _resolve_device(policy.device)
    try:
        return inputs.to(device=device), targets.to(device=device)
    except torch.OutOfMemoryError as exc:
        raise NFError(
            "E500_OOM",
            "The batch could not fit on the requested device",
            actual=str(device),
            hint="Reduce the batch size or free memory on the requested device.",
            cause_type=type(exc).__name__,
        ) from exc
    except RuntimeError as exc:
        raise NFError(
            "E500_DEVICE",
            "The batch could not be transferred to the requested device",
            actual=str(device),
            hint="Check the requested device and PyTorch device support.",
            cause_type=type(exc).__name__,
        ) from exc
