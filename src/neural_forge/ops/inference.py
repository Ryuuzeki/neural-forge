"""Infer NFIR operator shapes and parameter counts without a runtime backend."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from math import prod
from types import MappingProxyType
from typing import TYPE_CHECKING

from neural_forge.diagnostics import NFError
from neural_forge.runtime import TensorSpec

from . import OPERATOR_REGISTRY

if TYPE_CHECKING:
    from neural_forge.graph.model import NodeSpec


@dataclass(frozen=True, slots=True)
class NodeInference:
    outputs: Mapping[str, TensorSpec]
    parameter_count: int = 0
    macs_per_sample: int | None = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "outputs", MappingProxyType(dict(self.outputs)))


def _tensor(node: NodeSpec, port: str, shape: tuple, dtype: str, layout: str = "strided") -> TensorSpec:
    try:
        return TensorSpec(shape, dtype=dtype, layout=layout)
    except NFError as error:
        error.node_id = node.id
        error.port = port
        raise


def _single(
    node: NodeSpec,
    source: TensorSpec,
    shape: tuple | None = None,
    *,
    parameters: int = 0,
    macs: int | None = 0,
) -> NodeInference:
    output = source if shape is None else _tensor(node, "out", shape, source.dtype, source.layout)
    return NodeInference({"out": output}, parameters, macs)


def _axis(node: NodeSpec, source: TensorSpec, attr: str, port: str = "in") -> int:
    axis = node.attrs[attr]
    rank = len(source.shape)
    axis = rank + axis if axis < 0 else axis
    if not 1 <= axis < rank:
        raise NFError(
            "E300_SHAPE_MISMATCH", f"{node.type} {attr} must refer to a non-batch axis",
            node_id=node.id, port=port, actual=node.attrs[attr],
            expected={"min_axis": 1, "max_axis": rank - 1},
            hint="Choose an existing sample dimension. Axis 0 is the batch dimension.",
        )
    return axis


def _input(node: NodeSpec, _inputs: Mapping[str, TensorSpec]) -> NodeInference:
    return NodeInference({"out": _tensor(node, "out", node.attrs["shape"], node.attrs["dtype"])})


def _output(_node: NodeSpec, _inputs: Mapping[str, TensorSpec]) -> NodeInference:
    return NodeInference({})


def _passthrough(node: NodeSpec, inputs: Mapping[str, TensorSpec]) -> NodeInference:
    return _single(node, inputs["in"])


def _softmax(node: NodeSpec, inputs: Mapping[str, TensorSpec]) -> NodeInference:
    _axis(node, inputs["in"], "dim")
    return _passthrough(node, inputs)


def _linear(node: NodeSpec, inputs: Mapping[str, TensorSpec]) -> NodeInference:
    source = inputs["in"]
    input_width = source.shape[-1]
    output_width = node.attrs["out_features"]
    _check_backend_ints(node, "out_features", (output_width,), _INT64_MAX)
    weights = input_width * output_width
    return _single(
        node, source, (*source.shape[:-1], output_width),
        parameters=weights + (output_width if node.attrs["bias"] else 0),
        macs=prod(source.shape[1:-1]) * weights,
    )


_INT32_MAX = (1 << 31) - 1
_INT64_MAX = (1 << 63) - 1


def _check_backend_ints(node: NodeSpec, attr: str, values: tuple, maximum: int) -> None:
    if any(value > maximum for value in values):
        raise NFError(
            "E300_INVALID_ATTRIBUTE", f"{node.type} {attr} exceeds the backend integer range",
            node_id=node.id, port="in", expected={"maximum": maximum},
            hint=f"Reduce {attr} to a value supported by PyTorch.",
        )


def _spatial_source(node: NodeSpec, inputs: Mapping[str, TensorSpec]) -> TensorSpec:
    source = inputs["in"]
    rank = OPERATOR_REGISTRY[node.type].spatial_rank + 2
    if len(source.shape) != rank:
        raise NFError(
            "E300_SHAPE_MISMATCH", f"{node.type} requires a batched tensor of rank {rank}",
            node_id=node.id, port="in", expected=rank, actual=len(source.shape),
            hint="Supply a tensor with batch, channels, and the required spatial axes.",
        )
    return source


def _window_shape(node: NodeSpec, source: TensorSpec, *, pool: bool) -> tuple[int, ...]:
    attrs = node.attrs
    spatial = source.shape[2:]
    kernel, stride, padding = (attrs[key] for key in ("kernel_size", "stride", "padding"))
    dilation = attrs.get("dilation", (1,) * len(spatial))
    # The pinned PyTorch CPU kernels for AvgPool and MaxPool2d downcast to int32.
    maximum = _INT32_MAX if node.type.startswith("AvgPool") or node.type == "MaxPool2D" else _INT64_MAX
    for key, values in zip(("kernel_size", "stride", "padding", "dilation"), (kernel, stride, padding, dilation)):
        _check_backend_ints(node, key, values, maximum)

    output = []
    for size, window, step, pad, spacing in zip(spatial, kernel, stride, padding, dilation):
        if pool and pad > window // 2:
            raise NFError(
                "E300_INVALID_ATTRIBUTE", f"{node.type} padding exceeds half the kernel size",
                node_id=node.id, port="in", expected={"maximum": window // 2}, actual=pad,
                hint="Reduce the padding or use a larger kernel.",
            )
        padded_size = size + 2 * pad
        effective_kernel = spacing * (window - 1) + 1
        if max(padded_size, effective_kernel) > _INT64_MAX:
            raise NFError(
                "E300_INVALID_ATTRIBUTE", f"{node.type} effective spatial extent exceeds the backend range",
                node_id=node.id, port="in", hint="Reduce the kernel, dilation, or padding.",
            )
        if padded_size < effective_kernel:
            raise NFError(
                "E300_SHAPE_MISMATCH", f"{node.type} kernel cannot fit in the padded input",
                node_id=node.id, port="in", expected={"min_padded_size": effective_kernel},
                actual=padded_size, hint="Use a smaller kernel or a larger padded input.",
            )
        output.append((padded_size - effective_kernel) // step + 1)
    return tuple(output)


def _convolution(node: NodeSpec, inputs: Mapping[str, TensorSpec]) -> NodeInference:
    source = _spatial_source(node, inputs)
    groups = node.attrs["groups"]
    input_channels = source.shape[1]
    output_channels = node.attrs["out_channels"]
    _check_backend_ints(node, "out_channels", (output_channels,), _INT64_MAX)
    if input_channels % groups or output_channels % groups:
        raise NFError(
            "E300_SHAPE_MISMATCH", f"{node.type} groups must divide the input and output channels",
            node_id=node.id, port="in",
            actual={"input_channels": input_channels, "output_channels": output_channels, "groups": groups},
            hint="Choose a group count that divides both channel counts.",
        )
    spatial = _window_shape(node, source, pool=False)
    weights = output_channels * (input_channels // groups) * prod(node.attrs["kernel_size"])
    return _single(
        node, source, (source.shape[0], output_channels, *spatial),
        parameters=weights + (output_channels if node.attrs["bias"] else 0),
        macs=prod(spatial) * weights,
    )


def _pool(node: NodeSpec, inputs: Mapping[str, TensorSpec]) -> NodeInference:
    source = _spatial_source(node, inputs)
    spatial = _window_shape(node, source, pool=True)
    return _single(node, source, (*source.shape[:2], *spatial), macs=None)


def _adaptive_pool(node: NodeSpec, inputs: Mapping[str, TensorSpec]) -> NodeInference:
    source = _spatial_source(node, inputs)
    spatial = node.attrs["output_size"]
    _check_backend_ints(node, "output_size", spatial, _INT64_MAX)
    return _single(node, source, (*source.shape[:2], *spatial), macs=None)


def _batch_norm(node: NodeSpec, inputs: Mapping[str, TensorSpec]) -> NodeInference:
    source = inputs["in"]
    ranks = (2, 3) if node.type == "BatchNorm1D" else (4,)
    if len(source.shape) not in ranks:
        raise NFError(
            "E300_SHAPE_MISMATCH", f"Input rank is unsupported for {node.type}",
            node_id=node.id, port="in", expected=list(ranks), actual=len(source.shape),
            hint="Match the number of spatial dimensions to the selected BatchNorm operator.",
        )
    parameters = 2 * source.shape[1] if node.attrs["affine"] else 0
    return _single(node, source, parameters=parameters, macs=None)


def _layer_norm(node: NodeSpec, inputs: Mapping[str, TensorSpec]) -> NodeInference:
    source = inputs["in"]
    normalized = node.attrs["normalized_shape"]
    trailing = source.shape[1:][-len(normalized):]
    if trailing != normalized:
        raise NFError(
            "E300_SHAPE_MISMATCH", "LayerNorm requires matching trailing sample dimensions",
            node_id=node.id, port="in", expected=list(trailing), actual=list(normalized),
            hint="Set normalized_shape to a suffix of the input shape after its batch dimension.",
        )
    parameters = 0
    if node.attrs["elementwise_affine"]:
        parameters = prod(normalized) * (2 if node.attrs["bias"] else 1)
    return _single(node, source, parameters=parameters, macs=None)


def _flatten(node: NodeSpec, inputs: Mapping[str, TensorSpec]) -> NodeInference:
    source = inputs["in"]
    start = _axis(node, source, "start_dim")
    end = _axis(node, source, "end_dim")
    if start > end:
        raise NFError(
            "E300_SHAPE_MISMATCH", "Flatten start_dim must precede or equal end_dim",
            node_id=node.id, port="in", actual={"start_dim": start, "end_dim": end},
            hint="Select an ordered range of sample dimensions.",
        )
    shape = (*source.shape[:start], prod(source.shape[start:end + 1]), *source.shape[end + 1:])
    return _single(node, source, shape)


def _reshape(node: NodeSpec, inputs: Mapping[str, TensorSpec]) -> NodeInference:
    source = inputs["in"]
    target = node.attrs["shape"]
    count = prod(source.shape[1:])
    known = prod(size for size in target if size != -1)
    inferred, remainder = divmod(count, known)
    if remainder or (-1 not in target and inferred != 1):
        raise NFError(
            "E300_SHAPE_MISMATCH", "Reshape must preserve the number of elements in each sample",
            node_id=node.id, port="in", expected={"elements_per_sample": count}, actual=list(target),
            hint="Use matching dimensions or a single inferable -1 dimension.",
        )
    shape = (source.shape[0], *(inferred if size == -1 else size for size in target))
    return _single(node, source, shape)


def _transpose(node: NodeSpec, inputs: Mapping[str, TensorSpec]) -> NodeInference:
    source = inputs["in"]
    dim0 = _axis(node, source, "dim0")
    dim1 = _axis(node, source, "dim1")
    shape = list(source.shape)
    shape[dim0], shape[dim1] = shape[dim1], shape[dim0]
    return _single(node, source, tuple(shape))


def _check_merge_type(node: NodeSpec, port: str, reference: TensorSpec, other: TensorSpec) -> None:
    if other.dtype != reference.dtype:
        raise NFError(
            "E300_DTYPE_MISMATCH", f"{node.type} requires inputs with the same dtype",
            node_id=node.id, port=port, expected=reference.dtype, actual=other.dtype,
            hint="Connect tensors with the same dtype.",
        )


def _add(node: NodeSpec, inputs: Mapping[str, TensorSpec]) -> NodeInference:
    reference, other = inputs["a"], inputs["b"]
    _check_merge_type(node, "b", reference, other)
    if other.shape != reference.shape:
        raise NFError(
            "E300_SHAPE_MISMATCH", "Add requires identical shapes",
            node_id=node.id, port="b", expected=list(reference.shape), actual=list(other.shape),
            hint="Match the branch shapes or use Concat to merge along an axis.",
        )
    return _single(node, reference)


def _concat(node: NodeSpec, inputs: Mapping[str, TensorSpec]) -> NodeInference:
    reference = inputs["in0"]
    axis = _axis(node, reference, "axis", "in0")
    ports = OPERATOR_REGISTRY[node.type].input_ports(node.attrs)
    width = reference.shape[axis]
    for port in ports[1:]:
        other = inputs[port]
        _check_merge_type(node, port, reference, other)
        if (
            len(other.shape) != len(reference.shape)
            or other.shape[:axis] != reference.shape[:axis]
            or other.shape[axis + 1:] != reference.shape[axis + 1:]
        ):
            raise NFError(
                "E300_SHAPE_MISMATCH", "Concat inputs must match outside the concatenation axis",
                node_id=node.id, port=port, expected=list(reference.shape), actual=list(other.shape),
                hint="Match the input ranks and the dimensions outside the concatenation axis.",
            )
        width += other.shape[axis]
    shape = (*reference.shape[:axis], width, *reference.shape[axis + 1:])
    return _single(node, reference, shape)


def _split(node: NodeSpec, inputs: Mapping[str, TensorSpec]) -> NodeInference:
    source = inputs["in"]
    axis = _axis(node, source, "axis")
    sizes = node.attrs["sizes"]
    if sum(sizes) != source.shape[axis]:
        raise NFError(
            "E300_SHAPE_MISMATCH", "Split sizes must sum to the size of the split axis",
            node_id=node.id, port="in", expected=source.shape[axis], actual=list(sizes),
            hint="Adjust the split sizes or choose a matching sample axis.",
        )
    outputs = {}
    for port, size in zip(OPERATOR_REGISTRY[node.type].output_ports(node.attrs), sizes):
        shape = (*source.shape[:axis], size, *source.shape[axis + 1:])
        outputs[port] = _tensor(node, port, shape, source.dtype, source.layout)
    return NodeInference(outputs)


_Rule = Callable[["NodeSpec", Mapping[str, TensorSpec]], NodeInference]
_RULES: Mapping[str, _Rule] = MappingProxyType({
    "Input": _input,
    "Output": _output,
    "Linear": _linear,
    "ReLU": _passthrough,
    "GELU": _passthrough,
    "Sigmoid": _passthrough,
    "Tanh": _passthrough,
    "LeakyReLU": _passthrough,
    "Softmax": _softmax,
    "Conv1D": _convolution,
    "Conv2D": _convolution,
    "MaxPool1D": _pool,
    "MaxPool2D": _pool,
    "AvgPool1D": _pool,
    "AvgPool2D": _pool,
    "AdaptiveAvgPool1D": _adaptive_pool,
    "AdaptiveAvgPool2D": _adaptive_pool,
    "Dropout": _passthrough,
    "BatchNorm1D": _batch_norm,
    "BatchNorm2D": _batch_norm,
    "LayerNorm": _layer_norm,
    "Flatten": _flatten,
    "Reshape": _reshape,
    "Transpose": _transpose,
    "Add": _add,
    "Concat": _concat,
    "Split": _split,
})


def infer_operator(node: NodeSpec, inputs: Mapping[str, TensorSpec]) -> NodeInference:
    """Apply a static shape rule to a normalized node with validated input ports."""
    rule = _RULES.get(node.operator_name)
    if rule is None:
        raise NFError(
            "E300_INFERENCE_UNSUPPORTED", "The operator has no static inference rule",
            node_id=node.id, hint="Use an operator with an NFIR shape rule.",
        )
    return rule(node, inputs)
