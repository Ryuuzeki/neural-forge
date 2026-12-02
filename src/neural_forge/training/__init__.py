"""Public supervised training and synthetic dataset interfaces."""

from .data import DatasetSplit, TrainingDataset, regression_dataset, xor_dataset
from .engine import EpochMetrics, Metrics, TrainConfig, TrainingResult, evaluate, train

__all__ = [
    "DatasetSplit", "EpochMetrics", "Metrics", "TrainConfig", "TrainingDataset", "TrainingResult",
    "evaluate", "regression_dataset", "train", "xor_dataset",
]
