"""Compile validated NFIR into an allowlisted PyTorch execution plan."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch
from torch import nn
from torch.nn import functional as F

from neural_forge.diagnostics import NFError
from neural_forge.graph.model import Endpoint
from neural_forge.graph.validation import ValidatedGraph
from neural_forge.ops import OPERATOR_REGISTRY, REGISTRY_REVISION

from .tensor import TensorPolicy, TensorSpec, _resolve_device, validate_tensor

if TYPE_CHECKING:
    from neural_forge.graph.model import NodeSpec


@dataclass(frozen=True, slots=True)
class ExecutionStep:
    node: NodeSpec
    operator: str
    input_slots: tuple[int, ...]
    output_slots: tuple[int, ...]
    output_specs: tuple[TensorSpec, ...]
    release_slots: tuple[int, ...]
    module_key: str | None


@dataclass(frozen=True, slots=True)
class ExecutionPlan:
    graph_digest: str
    registry_revision: str
    input_slot: int
    output_slot: int
    slot_count: int
    steps: tuple[ExecutionStep, ...]


_LAYER_TYPES = {
    "Linear": nn.Linear,
    "Conv1D": nn.Conv1d,
    "Conv2D": nn.Conv2d,
    "BatchNorm1D": nn.BatchNorm1d,
    "BatchNorm2D": nn.BatchNorm2d,
    "LayerNorm": nn.LayerNorm,
    "Dropout": nn.Dropout,
}
_WEIGHTED_LAYERS = {"Linear", "Conv1D", "Conv2D"}
_STATELESS_FUNCTIONS = {
    "ReLU": F.relu,
    "GELU": F.gelu,
    "Sigmoid": torch.sigmoid,
    "Tanh": torch.tanh,
    "LeakyReLU": F.leaky_relu,
    "Softmax": F.softmax,
    "MaxPool1D": F.max_pool1d,
    "MaxPool2D": F.max_pool2d,
    "AvgPool1D": F.avg_pool1d,
    "AvgPool2D": F.avg_pool2d,
    "AdaptiveAvgPool1D": F.adaptive_avg_pool1d,
    "AdaptiveAvgPool2D": F.adaptive_avg_pool2d,
    "Flatten": torch.flatten,
    "Transpose": torch.transpose,
    "Add": torch.add,
}
_SHAPE_FUNCTIONS = {"Concat", "Split", "Reshape"}
_INITIALIZERS = ("pytorch_default", "xavier_uniform", "kaiming_normal")


def _make_plan(validated: ValidatedGraph) -> ExecutionPlan:
    nodes = {node.id: node for node in validated.graph.nodes}
    input_node = next(node for node in nodes.values() if node.type == "Input")
    output_node = next(node for node in nodes.values() if node.type == "Output")
    slot_by_port = {Endpoint(input_node.id, "out"): 0}
    pending = []
    last_use: dict[int, int] = {}
    for node_id in validated.order:
        node = nodes[node_id]
        operator = node.operator_name
        if operator in ("Input", "Output"):
            continue
        registry = OPERATOR_REGISTRY[node.type]
        sources = validated.incoming[node_id]
        input_slots = tuple(slot_by_port[sources[port]] for port in registry.input_ports(node.attrs))
        endpoints = tuple(Endpoint(node_id, port) for port in registry.output_ports(node.attrs))
        output_slots = tuple(range(len(slot_by_port), len(slot_by_port) + len(endpoints)))
        slot_by_port.update(zip(endpoints, output_slots))
        step_index = len(pending)
        for slot in (*input_slots, *output_slots):
            last_use[slot] = step_index
        output_specs = tuple(validated.port_specs[port] for port in endpoints)
        module_key = f"node_{node_id}" if operator in _LAYER_TYPES else None
        if module_key is None and operator not in _STATELESS_FUNCTIONS and operator not in _SHAPE_FUNCTIONS:
            raise NFError(
                "E400_OPERATOR_UNSUPPORTED", "The operator has no registered runtime",
                node_id=node_id, hint="Use an operator with a PyTorch runtime adapter.",
            )
        pending.append((node, operator, input_slots, output_slots, output_specs, module_key))

    output_slot = slot_by_port[validated.incoming[output_node.id]["in"]]
    releases: list[list[int]] = [[] for _ in pending]
    for slot, last_index in last_use.items():
        if slot != output_slot:
            releases[last_index].append(slot)
    steps = tuple(
        ExecutionStep(node, operator, inputs, outputs, specs, tuple(releases[index]), module_key)
        for index, (node, operator, inputs, outputs, specs, module_key) in enumerate(pending)
    )
    return ExecutionPlan(
        validated.graph.graph_digest, validated.graph.registry_revision,
        0, output_slot, len(slot_by_port), steps,
    )


def _initialize_weights(layer: nn.Module, policy: str, generator: torch.Generator | None) -> None:
    weight = layer.weight
    bias = layer.bias
    if policy == "xavier_uniform":
        nn.init.xavier_uniform_(weight, generator=generator)
    elif policy == "kaiming_normal":
        nn.init.kaiming_normal_(weight, nonlinearity="relu", generator=generator)
    else:
        nn.init.kaiming_uniform_(weight, a=math.sqrt(5), generator=generator)
    if bias is not None:
        if policy == "pytorch_default":
            bound = 1 / math.sqrt(math.prod(weight.shape[1:]))
            nn.init.uniform_(bias, -bound, bound, generator=generator)
        else:
            nn.init.zeros_(bias)


def _make_layer(
    step: ExecutionStep, source: TensorSpec, init_policy: str, generator: torch.Generator | None,
) -> nn.Module:
    operator, node = step.operator, step.node
    factory = _LAYER_TYPES[operator]
    attrs = dict(node.attrs)
    dtype = getattr(torch, source.dtype)
    if operator == "Dropout":
        return factory(**attrs)
    if operator in _WEIGHTED_LAYERS:
        width = source.shape[-1] if operator == "Linear" else source.shape[1]
        # Meta construction performs no real initialization, so a private CPU
        # generator can initialize the final storage without changing global RNG.
        layer = factory(width, **attrs, dtype=dtype, device="meta").to_empty(device="cpu")
        _initialize_weights(layer, init_policy, generator)
        return layer
    if operator in ("BatchNorm1D", "BatchNorm2D"):
        return factory(source.shape[1], **attrs, dtype=dtype, device="cpu")
    return factory(**attrs, dtype=dtype, device="cpu")


def _call_operation(step: ExecutionStep, args: Sequence[torch.Tensor]) -> torch.Tensor | tuple[torch.Tensor, ...]:
    attrs = step.node.attrs
    if step.operator == "Concat":
        return torch.cat(tuple(args), dim=attrs["axis"])
    if step.operator == "Split":
        return args[0].split(attrs["sizes"], dim=attrs["axis"])
    if step.operator == "Reshape":
        return args[0].reshape(args[0].shape[0], *attrs["shape"])
    return _STATELESS_FUNCTIONS[step.operator](*args, **attrs)


def _check_output(
    output: torch.Tensor, spec: TensorSpec, step: ExecutionStep, index: int, model_input: torch.Tensor,
) -> None:
    expected_shape = (model_input.shape[0], *spec.shape[1:])
    if (
        not isinstance(output, torch.Tensor)
        or output.layout != torch.strided
        or output.is_nested
        or output.shape != expected_shape
        or output.dtype != getattr(torch, spec.dtype)
        or output.device != model_input.device
    ):
        ports = OPERATOR_REGISTRY[step.node.type].output_ports(step.node.attrs)
        raise NFError(
            "E400_OUTPUT_CONTRACT", "Operator returned a tensor outside its static contract",
            node_id=step.node.id, port=ports[index],
            expected={"shape": list(expected_shape), "dtype": spec.dtype, "device": str(model_input.device)},
            hint="Inspect the registered execution and inference adapters for this operator.",
        )


class ForgeModule(nn.Module):
    """An ordinary PyTorch module that runs a frozen port-slot plan."""

    def __init__(
        self,
        layers: Mapping[str, nn.Module],
        plan: ExecutionPlan,
        input_spec: TensorSpec,
        output_spec: TensorSpec,
        *,
        check_outputs: bool,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleDict(layers)
        self.plan = plan
        self.input_spec = input_spec
        self.output_spec = output_spec
        self.check_outputs = check_outputs
        self.register_buffer("_device_anchor", torch.empty(0, device="cpu"), persistent=False)

    @property
    def device(self) -> torch.device:
        return self._device_anchor.device

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        policy = TensorPolicy(device=str(self.device))
        model_input = validate_tensor(tensor, self.input_spec, policy)
        slots: list[torch.Tensor | None] = [None] * self.plan.slot_count
        slots[self.plan.input_slot] = model_input
        for step in self.plan.steps:
            args = tuple(cast(torch.Tensor, slots[slot]) for slot in step.input_slots)
            try:
                result = (
                    self.layers[step.module_key](*args) if step.module_key is not None
                    else _call_operation(step, args)
                )
            except torch.OutOfMemoryError as error:
                raise NFError(
                    "E500_OOM", "Operator exceeded available memory", node_id=step.node.id,
                    cause_type=type(error).__name__, hint="Reduce the batch size or tensor dimensions.",
                ) from error
            except (RuntimeError, TypeError, ValueError) as error:
                raise NFError(
                    "E400_FORWARD", "Registered operator failed during forward execution",
                    node_id=step.node.id, cause_type=type(error).__name__,
                    hint="Check this operator's inputs, parameters, and training mode.",
                ) from error

            values = result if isinstance(result, tuple) else (result,)
            if len(values) != len(step.output_slots):
                raise NFError(
                    "E400_OUTPUT_CONTRACT", "Operator returned an unexpected number of outputs",
                    node_id=step.node.id, expected=len(step.output_slots), actual=len(values),
                    hint="Check the registered runtime adapter against the operator's output ports.",
                )
            for index, (slot, value, spec) in enumerate(zip(step.output_slots, values, step.output_specs)):
                if self.check_outputs:
                    _check_output(value, spec, step, index, model_input)
                slots[slot] = value
            for slot in step.release_slots:
                slots[slot] = None
            del args, result, values, value
        return cast(torch.Tensor, slots[self.plan.output_slot])


@dataclass(frozen=True, slots=True)
class CompiledGraph:
    model: ForgeModule
    plan: ExecutionPlan
    validated: ValidatedGraph

    @property
    def graph_digest(self) -> str:
        return self.plan.graph_digest

    @property
    def parameter_count(self) -> int:
        return self.validated.parameter_count


def compile_graph(
    validated: ValidatedGraph,
    *,
    device: str = "cpu",
    seed: int | None = None,
    init_policy: str = "pytorch_default",
    check_outputs: bool = True,
) -> CompiledGraph:
    """Build an independent PyTorch module from a successful graph validation."""
    if not isinstance(validated, ValidatedGraph):
        raise NFError(
            "E400_UNVALIDATED_GRAPH", "Compilation requires a validated graph",
            hint="Call validate(graph).require_valid() before compilation.",
        )
    if validated.graph.registry_revision != REGISTRY_REVISION:
        raise NFError(
            "E400_REGISTRY_MISMATCH", "The validated graph uses a different operator registry revision",
            expected=REGISTRY_REVISION, actual=validated.graph.registry_revision,
            hint="Validate the graph against the installed operator registry.",
        )
    if init_policy not in _INITIALIZERS:
        raise NFError(
            "E400_INIT_POLICY", "Unsupported parameter initialization policy",
            expected=list(_INITIALIZERS), hint="Choose one of the supported initialization policies.",
        )
    if seed is not None and (type(seed) is not int or not 0 <= seed < 1 << 64):
        raise NFError(
            "E400_SEED", "Seed must be an unsigned 64-bit integer",
            hint="Supply a non-negative integer smaller than 2^64.",
        )
    if type(check_outputs) is not bool:
        raise NFError("E400_OUTPUT_CONTRACT", "check_outputs must be a boolean")
    target = _resolve_device(TensorPolicy(device=device).device)
    plan = _make_plan(validated)
    generator = None if seed is None else torch.Generator(device="cpu").manual_seed(seed)
    layers = {}
    node_id = None
    try:
        for step in plan.steps:
            node_id = step.node.id
            if step.module_key is not None:
                spec = validated.port_specs[validated.incoming[node_id]["in"]]
                layers[step.module_key] = _make_layer(step, spec, init_policy, generator)
        node_id = None
        input_node = next(node for node in validated.graph.nodes if node.type == "Input")
        input_spec = validated.port_specs[Endpoint(input_node.id, "out")]
        model = ForgeModule(layers, plan, input_spec, validated.output, check_outputs=check_outputs).to(device=target)
    except torch.OutOfMemoryError as error:
        raise NFError(
            "E500_OOM", "Building the model exceeded available memory", node_id=node_id,
            cause_type=type(error).__name__, hint="Reduce model size or free memory on the execution device.",
        ) from error
    except (RuntimeError, TypeError, ValueError) as error:
        raise NFError(
            "E400_COMPILE", "Registered PyTorch model construction failed", node_id=node_id,
            cause_type=type(error).__name__, hint="Check the model configuration and installed PyTorch runtime.",
        ) from error

    count = sum(parameter.numel() for parameter in model.parameters())
    if count != validated.parameter_count:
        raise NFError(
            "E400_PARAMETER_COUNT", "Built model has a different parameter count from the validated graph",
            expected=validated.parameter_count, actual=count,
            hint="Compare static inference with the registered module factory.",
        )
    return CompiledGraph(model, plan, validated)


def predict(model: ForgeModule, tensor: torch.Tensor) -> torch.Tensor:
    """Run inference and restore the caller's mode on every module."""
    prior_modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with torch.inference_mode():
            return model(tensor).detach()
    finally:
        for module, training in prior_modes:
            module.training = training


def backward_loss(
    model: ForgeModule, loss: torch.Tensor, *, clip_max_norm: float | None = None,
) -> dict[str, float | None]:
    """Backpropagate a finite scalar and report pre-clipping L2 norms by node ID."""
    if not isinstance(loss, torch.Tensor) or loss.ndim != 0 or not loss.requires_grad or loss.is_complex():
        raise NFError(
            "E400_BACKWARD", "Backward requires a differentiable scalar loss",
            hint="Backpropagate a real scalar loss from the current forward pass.",
        )
    if clip_max_norm is not None and (
        type(clip_max_norm) not in (int, float) or not math.isfinite(clip_max_norm) or clip_max_norm <= 0
    ):
        raise NFError("E400_GRADIENT_CLIP", "Gradient clipping requires a finite positive norm")
    if not torch.isfinite(loss.detach()).item():
        raise NFError(
            "E500_NON_FINITE_LOSS", "Loss is non-finite before backward",
            hint="Check the model outputs, targets, and training configuration.",
        )
    try:
        loss.backward()
    except RuntimeError as error:
        raise NFError(
            "E400_BACKWARD", "PyTorch failed to backpropagate the loss",
            cause_type=type(error).__name__, hint="Check the loss, forward graph, and device.",
        ) from error

    norms = {}
    for key, layer in model.layers.items():
        node_id = key.removeprefix("node_")
        magnitudes = [
            torch.linalg.vector_norm(parameter.grad.detach(), dtype=torch.float64).item()
            for parameter in layer.parameters() if parameter.grad is not None
        ]
        magnitude = math.hypot(*magnitudes) if magnitudes else None
        if magnitude is not None and not math.isfinite(magnitude):
            raise NFError(
                "E500_NON_FINITE_GRADIENT", "A parameter gradient or its L2 norm is non-finite",
                node_id=node_id, hint="Check the loss scale, learning rate, and model inputs.",
            )
        norms[node_id] = magnitude
    if clip_max_norm is not None:
        try:
            nn.utils.clip_grad_norm_(model.parameters(), clip_max_norm, error_if_nonfinite=True)
        except RuntimeError as error:
            raise NFError(
                "E500_NON_FINITE_GRADIENT", "Gradient clipping failed to compute a finite norm",
                cause_type=type(error).__name__, hint="Review the gradient magnitudes before clipping.",
            ) from error
    return norms
