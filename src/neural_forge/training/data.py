"""In-memory supervised splits and deterministic synthetic fixtures."""

from dataclasses import dataclass

import torch

from neural_forge.diagnostics import NFError


@dataclass(frozen=True, slots=True)
class DatasetSplit:
    inputs: torch.Tensor
    targets: torch.Tensor

    def __post_init__(self) -> None:
        inputs, targets = self.inputs, self.targets
        if not isinstance(inputs, torch.Tensor) or not isinstance(targets, torch.Tensor):
            raise NFError("E300_DATASET", "Dataset inputs and targets must be PyTorch tensors")
        if any(tensor.device.type != "cpu" or tensor.layout != torch.strided or tensor.is_nested
               for tensor in (inputs, targets)):
            raise NFError("E300_DATASET", "Dataset inputs and targets must use dense CPU tensors")
        if inputs.ndim < 2 or targets.ndim < 1 or inputs.shape[0] == 0 or inputs.shape[0] != targets.shape[0]:
            raise NFError(
                "E300_DATASET", "Dataset inputs and targets must share a nonempty sample axis",
                hint="Provide one target and a feature tensor for each sample.",
            )

    def __len__(self) -> int:
        return self.inputs.shape[0]


@dataclass(frozen=True, slots=True)
class TrainingDataset:
    train: DatasetSplit
    validation: DatasetSplit | None = None
    test: DatasetSplit | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.train, DatasetSplit) or any(
            split is not None and not isinstance(split, DatasetSplit) for split in (self.validation, self.test)
        ):
            raise NFError("E300_DATASET", "The dataset requires a training split and optional holdout splits")
        splits = [split for split in (self.train, self.validation, self.test) if split is not None]
        if len({id(split) for split in splits}) != len(splits):
            raise NFError("E300_DATASET", "Each dataset split must be distinct")


def _dtype(name: str) -> torch.dtype:
    if name not in ("float32", "float64"):
        raise NFError("E300_DTYPE_MISMATCH", "Synthetic datasets support float32 and float64")
    return getattr(torch, name)


def _check_seed(seed: int) -> None:
    if type(seed) is not int or not 0 <= seed < 1 << 64:
        raise NFError("E300_TRAIN_CONFIG", "Seed must be an unsigned 64-bit integer")


def xor_dataset(*, dtype: str = "float32") -> TrainingDataset:
    """The four-row XOR overfit fixture, with a single training split."""
    data_type = _dtype(dtype)
    inputs = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=data_type, device="cpu")
    targets = torch.tensor([[0], [1], [1], [0]], dtype=data_type, device="cpu")
    return TrainingDataset(DatasetSplit(inputs, targets))


def regression_dataset(*, seed: int = 42, dtype: str = "float32") -> TrainingDataset:
    """Distinct seeded train/validation/test splits for y = 3x + 2 over [-1, 1]."""
    _check_seed(seed)
    count = 192
    inputs = torch.linspace(-1, 1, steps=count, dtype=_dtype(dtype), device="cpu").reshape(count, 1)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    order = torch.randperm(count, generator=generator, device="cpu")
    reordered = inputs[order]
    train, validation, test = reordered.split([128, 32, 32])
    return TrainingDataset(
        DatasetSplit(train, 3 * train + 2),
        DatasetSplit(validation, 3 * validation + 2),
        DatasetSplit(test, 3 * test + 2),
    )
