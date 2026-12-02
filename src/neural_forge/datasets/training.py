"""Bind a frozen dataset preparation to the isolated training worker."""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from neural_forge.diagnostics import NFError
from neural_forge.graph import Endpoint, ValidatedGraph

from .catalog import DatasetStore, digest
from .preparation import PreparationStore


@dataclass(frozen=True, slots=True)
class PreparedData:
    version_id: str
    split_id: str
    transform_id: str


def _resolve(root: Path, reference: PreparedData):
    store = DatasetStore(root)
    preparation = PreparationStore(store)
    version = store.get_version(reference.version_id)
    split = preparation.get_split(reference.version_id, reference.split_id)
    fitted = preparation.get_transform(reference.version_id, reference.transform_id)
    if fitted.fit_split_id != split.split_id or fitted.fit_train_ids_digest != digest(split.train_ids):
        raise NFError("E300_RUN_DATA", "The fitted transform belongs to a different training split")
    return store, version, split, fitted


def training_config(root: Path, graph: ValidatedGraph, reference: PreparedData, epochs: int | None) -> dict:
    if not isinstance(graph, ValidatedGraph):
        raise NFError("E100_RUN_REQUEST", "Training requires a validated NFIR graph")
    if epochs is not None and (type(epochs) is not int or not 1 <= epochs <= 100):
        raise NFError("E100_RUN_REQUEST", "Managed CSV training accepts 1 to 100 epochs")
    _, version, split, fitted = _resolve(root, reference)
    node = next(node for node in graph.graph.nodes if node.type == "Input")
    input_shape = graph.port_specs[Endpoint(node.id, "out")].shape
    input_width = len(version.spec.feature_columns)
    output_width = len(version.classes) if version.spec.task == "multiclass" else 1
    if input_shape != (None, input_width) or graph.output.shape != (None, output_width):
        raise NFError(
            "E300_RUN_SHAPE", "The graph shape does not match the selected dataset",
            expected={"input": [None, input_width], "output": [None, output_width]},
            actual={"input": list(input_shape), "output": list(graph.output.shape)},
            hint="Use the selected feature count on Input and the task's output width.",
        )
    return {
        **asdict(reference), "source_digest": version.source_digest, "fit_train_ids_digest": fitted.fit_train_ids_digest,
        "train_count": len(split.train_ids), "val_count": len(split.val_ids), "test_count": len(split.test_ids),
        "dataset": "managed_csv", "device": "cpu", "seed": 42, "epochs": 50 if epochs is None else epochs,
        "batch_size": 32, "optimizer": "adam", "learning_rate": 0.01, "task": version.spec.task,
    }


def load_training_data(
    root: Path, reference: PreparedData, *, dtype: str, cancelled: Callable[[], bool] = lambda: False,
):
    """Materialize train and validation only. The test partition stays out of the worker dataset."""
    import torch

    from neural_forge.training import DatasetSplit, TrainingDataset

    store, version, split, fitted = _resolve(root, reference)
    data_dtype = getattr(torch, dtype)
    maximum = torch.finfo(data_dtype).max
    width = len(version.spec.feature_columns)
    multiclass = version.spec.task == "multiclass"
    class_index = {label: index for index, label in enumerate(version.classes)}
    train = torch.empty((len(split.train_ids), width), dtype=data_dtype)
    val = torch.empty((len(split.val_ids), width), dtype=data_dtype)
    target_dtype = torch.int64 if multiclass else data_dtype
    train_targets = torch.empty((len(train),) if multiclass else (len(train), 1), dtype=target_dtype)
    val_targets = torch.empty((len(val),) if multiclass else (len(val), 1), dtype=target_dtype)
    positions = {sample_id: (train, train_targets, index) for index, sample_id in enumerate(split.train_ids)}
    positions.update((sample_id, (val, val_targets, index)) for index, sample_id in enumerate(split.val_ids))
    for sample in store.iter_samples(version.version_id):
        if cancelled():
            return None
        position = positions.pop(sample.sample_id, None)
        if position is None:
            continue
        inputs, targets, index = position
        values = fitted.transform(sample.features)
        target = class_index[sample.target] if class_index else sample.target
        if any(abs(value) > maximum for value in values) or abs(target) > maximum:
            raise NFError("E500_TRANSFORM_VALUE", "A prepared value exceeds the graph dtype range")
        inputs[index] = torch.tensor(values, dtype=data_dtype)
        if multiclass:
            targets[index] = target
        else:
            targets[index, 0] = target
    if positions:
        raise NFError("E600_DATA_INTEGRITY", "One or more training or validation members are missing")
    return TrainingDataset(DatasetSplit(train, train_targets), DatasetSplit(val, val_targets))
