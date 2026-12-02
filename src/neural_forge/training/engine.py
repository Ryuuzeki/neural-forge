"""Bounded supervised training and evaluation for compiled NFIR graphs."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
import math
from threading import Lock
from typing import Literal

import torch
from torch.nn import functional as F

from neural_forge.diagnostics import NFError
from neural_forge.runtime.compiler import CompiledGraph, backward_loss, predict
from neural_forge.runtime.tensor import TensorPolicy, move_batch

from .data import DatasetSplit, TrainingDataset, _check_seed

Task = Literal["binary", "multiclass", "regression"]
_LOSSES = {"binary": F.binary_cross_entropy_with_logits, "multiclass": F.cross_entropy, "regression": F.mse_loss}
_OPTIMIZERS = {
    "sgd": torch.optim.SGD,
    "adam": torch.optim.Adam,
    "adamw": torch.optim.AdamW,
    "rmsprop": torch.optim.RMSprop,
}
_TRAINING_LOCK = Lock()


def _number(value: object) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


@dataclass(frozen=True, slots=True)
class TrainConfig:
    task: Task
    learning_rate: float
    optimizer: Literal["sgd", "adam", "adamw", "rmsprop"] = "adam"
    epochs: int = 1
    batch_size: int = 32
    seed: int = 42
    momentum: float = 0.0
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    alpha: float = 0.99
    weight_decay: float = 0.0
    clip_max_norm: float | None = None

    def __post_init__(self) -> None:
        if self.task not in ("binary", "multiclass", "regression"):
            raise NFError("E300_TRAIN_CONFIG", "Unknown supervised training task")
        if self.optimizer not in ("sgd", "adam", "adamw", "rmsprop"):
            raise NFError("E300_TRAIN_CONFIG", "Unknown optimizer")
        if type(self.epochs) is not int or not 1 <= self.epochs <= 1000:
            raise NFError("E300_TRAIN_CONFIG", "epochs must be an integer between 1 and 1000")
        if type(self.batch_size) is not int or not 1 <= self.batch_size <= 128:
            raise NFError("E300_TRAIN_CONFIG", "batch_size must be an integer between 1 and 128")
        _check_seed(self.seed)
        if not _number(self.learning_rate) or self.learning_rate <= 0:
            raise NFError("E300_TRAIN_CONFIG", "learning_rate must be finite and positive")
        if not _number(self.weight_decay) or self.weight_decay < 0:
            raise NFError("E300_TRAIN_CONFIG", "weight_decay must be finite and nonnegative")
        if self.clip_max_norm is not None and (not _number(self.clip_max_norm) or self.clip_max_norm <= 0):
            raise NFError("E300_TRAIN_CONFIG", "clip_max_norm must be finite and positive")
        if not _number(self.momentum) or not 0 <= self.momentum < 1:
            raise NFError("E300_TRAIN_CONFIG", "SGD momentum must be in [0, 1)")
        if not _number(self.eps) or self.eps <= 0:
            raise NFError("E300_TRAIN_CONFIG", "Optimizer eps must be finite and positive")
        if not _number(self.alpha) or not 0 <= self.alpha < 1:
            raise NFError("E300_TRAIN_CONFIG", "RMSprop alpha must be in [0, 1)")
        if not isinstance(self.betas, (tuple, list)) or len(self.betas) != 2 or any(
            not _number(beta) or not 0 <= beta < 1 for beta in self.betas
        ):
            raise NFError("E300_TRAIN_CONFIG", "Adam betas must be two values in [0, 1)")
        object.__setattr__(self, "betas", tuple(self.betas))
        if (
            (self.optimizer != "sgd" and self.momentum != 0.0)
            or (self.optimizer not in ("adam", "adamw") and self.betas != (0.9, 0.999))
            or (self.optimizer == "sgd" and self.eps != 1e-8)
            or (self.optimizer != "rmsprop" and self.alpha != 0.99)
        ):
            raise NFError("E300_TRAIN_CONFIG", "Optimizer options do not match the selected optimizer")


@dataclass(frozen=True, slots=True)
class Metrics:
    loss: float
    sample_count: int
    accuracy: float | None = None
    mae: float | None = None


@dataclass(frozen=True, slots=True)
class EpochMetrics:
    epoch: int
    train: Metrics
    validation: Metrics | None


@dataclass(frozen=True, slots=True)
class TrainingResult:
    status: Literal["COMPLETED", "CANCELLED"]
    epochs: tuple[EpochMetrics, ...]
    test: Metrics | None
    batches_completed: int


class _MetricsAccumulator:
    def __init__(self, task: Task) -> None:
        self.task = task
        self.sample_count = 0
        self.loss = 0.0
        self.task_metric = 0.0

    def record(self, outputs: torch.Tensor, targets: torch.Tensor, loss: torch.Tensor) -> None:
        value = loss.detach().item()
        if not math.isfinite(value):
            raise NFError("E500_NON_FINITE_LOSS", "Encountered a non-finite loss when measuring a batch")
        if self.task == "multiclass":
            statistic = (outputs.argmax(dim=1) == targets).double().mean().item()
        elif self.task == "binary":
            statistic = ((outputs >= 0) == (targets >= 0.5)).double().mean().item()
        else:
            statistic = (outputs.detach() - targets).abs().mean(dtype=torch.float64).item()
        if not math.isfinite(statistic):
            raise NFError("E500_NON_FINITE_METRIC", "Encountered a non-finite metric when measuring a batch")
        batch_size = targets.shape[0]
        self.sample_count += batch_size
        fraction = batch_size / self.sample_count
        # Update a weighted mean without forming a potentially overflowing loss sum.
        self.loss += (value - self.loss) * fraction
        self.task_metric += (statistic - self.task_metric) * fraction

    def result(self) -> Metrics:
        if self.task == "regression":
            return Metrics(self.loss, self.sample_count, mae=self.task_metric)
        return Metrics(self.loss, self.sample_count, accuracy=self.task_metric)


def _check_task(compiled: CompiledGraph, task: Task) -> None:
    if not isinstance(compiled, CompiledGraph):
        raise NFError("E300_TASK_MISMATCH", "Training and evaluation require a compiled graph")
    output = compiled.model.output_spec
    if task == "multiclass" and (len(output.shape) != 2 or output.shape[1] < 2):
        raise NFError(
            "E300_TASK_MISMATCH", "Multiclass outputs must be [batch, classes] with at least two classes",
            hint="Set the final linear width to the number of classes.",
        )
    if task != "regression":
        validated = compiled.validated
        nodes = {node.id: node for node in validated.graph.nodes}
        output_node = next(node for node in nodes.values() if node.type == "Output")
        producer = nodes[validated.incoming[output_node.id]["in"].node]
        if producer.type in ("Sigmoid", "Softmax"):
            raise NFError(
                "E300_TASK_MISMATCH", "Classification requires logits at the model output",
                node_id=producer.id, hint="Connect logits to Output and let the loss handle normalization.",
            )


def _optimizer(compiled: CompiledGraph, config: TrainConfig) -> torch.optim.Optimizer:
    parameters = [parameter for parameter in compiled.model.parameters() if parameter.requires_grad]
    if not parameters:
        raise NFError("E300_TASK_MISMATCH", "Training requires at least one trainable parameter")
    kwargs = {"lr": config.learning_rate, "weight_decay": config.weight_decay}
    if config.optimizer == "sgd":
        kwargs.update(momentum=config.momentum)
    elif config.optimizer == "rmsprop":
        kwargs.update(alpha=config.alpha, eps=config.eps)
    else:
        kwargs.update(betas=config.betas, eps=config.eps)
    return _OPTIMIZERS[config.optimizer](parameters, **kwargs)


def _batches(
    split: DatasetSplit, batch_size: int, order: torch.Tensor | None = None,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    for start in range(0, len(split), batch_size):
        index = slice(start, start + batch_size)
        selected = index if order is None else order[index]
        yield split.inputs[selected].detach(), split.targets[selected].detach()


def _transfer(
    compiled: CompiledGraph, batch: tuple[torch.Tensor, torch.Tensor], task: Task, policy: TensorPolicy,
) -> tuple[torch.Tensor, torch.Tensor]:
    model = compiled.model
    return move_batch(*batch, model.input_spec, policy, task=task, output_spec=model.output_spec)


def _evaluate(
    compiled: CompiledGraph, split: DatasetSplit, config: TrainConfig,
    is_cancelled: Callable[[], bool] | None = None,
) -> Metrics | None:
    model = compiled.model
    loss_function = _LOSSES[config.task]
    policy = TensorPolicy(device=str(model.device))
    metrics = _MetricsAccumulator(config.task)
    with torch.inference_mode():
        for batch in _batches(split, config.batch_size):
            if is_cancelled is not None and is_cancelled():
                return None
            inputs, targets = _transfer(compiled, batch, config.task, policy)
            outputs = predict(model, inputs)
            metrics.record(outputs, targets, loss_function(outputs, targets))
    return metrics.result()


def evaluate(compiled: CompiledGraph, split: DatasetSplit, config: TrainConfig) -> Metrics:
    """Evaluate a held-out split with sample-weighted loss and a task metric."""
    _check_task(compiled, config.task)
    metrics = _evaluate(compiled, split, config)
    # No cancellation callback is supplied by this synchronous evaluation API.
    assert metrics is not None
    return metrics


def _train_epochs(
    compiled: CompiledGraph, dataset: TrainingDataset, config: TrainConfig, optimizer: torch.optim.Optimizer,
    on_epoch: Callable[[EpochMetrics], None] | None, is_cancelled: Callable[[], bool] | None,
) -> TrainingResult:
    model = compiled.model
    loss_function = _LOSSES[config.task]
    policy = TensorPolicy(device=str(model.device))
    generator = torch.Generator(device="cpu").manual_seed(config.seed)
    records: list[EpochMetrics] = []
    batches_completed = 0

    def cancelled() -> TrainingResult:
        return TrainingResult("CANCELLED", tuple(records), None, batches_completed)

    model.train()
    for epoch in range(1, config.epochs + 1):
        metrics = _MetricsAccumulator(config.task)
        order = torch.randperm(len(dataset.train), generator=generator, device="cpu")
        for batch in _batches(dataset.train, config.batch_size, order):
            if is_cancelled is not None and is_cancelled():
                return cancelled()
            inputs, targets = _transfer(compiled, batch, config.task, policy)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(inputs)
            loss = loss_function(outputs, targets)
            backward_loss(model, loss, clip_max_norm=config.clip_max_norm)
            metrics.record(outputs, targets, loss)
            try:
                optimizer.step()
            except torch.OutOfMemoryError as error:
                raise NFError("E500_OOM", "Optimizer step exceeded available device memory") from error
            except (RuntimeError, ValueError) as error:
                raise NFError("E400_OPTIMIZER_STEP", "Optimizer failed to update the model") from error
            batches_completed += 1

        validation = None
        if dataset.validation is not None:
            validation = _evaluate(compiled, dataset.validation, config, is_cancelled)
            if validation is None:
                return cancelled()
        record = EpochMetrics(epoch, metrics.result(), validation)
        records.append(record)
        if on_epoch is not None:
            on_epoch(record)

    if is_cancelled is not None and is_cancelled():
        return cancelled()
    test = None if dataset.test is None else _evaluate(compiled, dataset.test, config, is_cancelled)
    if dataset.test is not None and test is None:
        return cancelled()
    return TrainingResult("COMPLETED", tuple(records), test, batches_completed)


def train(
    compiled: CompiledGraph, dataset: TrainingDataset, config: TrainConfig, *,
    on_epoch: Callable[[EpochMetrics], None] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
) -> TrainingResult:
    """Train in place, report completed epochs, and poll for cancellation at batch boundaries."""
    _check_task(compiled, config.task)
    model = compiled.model
    device_index = model.device.index
    devices = [device_index] if model.device.type == "cuda" else []
    if not _TRAINING_LOCK.acquire(blocking=False):
        raise NFError(
            "E400_TRAIN_BUSY", "A training run is already active in this process",
            hint="Wait for the active run to complete or cancel it before starting another.",
        )
    try:
        optimizer = _optimizer(compiled, config)
        prior_modes = [(module, module.training) for module in model.modules()]
        try:
            # The run has its own shuffle generator. Preserve callers' RNG for
            # built-in stochastic Torch layers such as Dropout within a run worker.
            with torch.random.fork_rng(devices=devices):
                torch.random.default_generator.manual_seed(config.seed)
                if devices:
                    torch.cuda.default_generators[device_index].manual_seed(config.seed)
                with torch.enable_grad():
                    return _train_epochs(compiled, dataset, config, optimizer, on_epoch, is_cancelled)
        finally:
            for module, mode in prior_modes:
                module.training = mode
    finally:
        _TRAINING_LOCK.release()
