"""Static NFIR operator descriptors."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

REGISTRY_REVISION = "1.0"


@dataclass(frozen=True, slots=True)
class OperatorSpec:
    name: str
    canonical_name: str
    spatial_rank: int | None = None
    version: str = "1.0"

    def input_ports(self, attrs: Mapping[str, object]) -> tuple[str, ...]:
        if self.name == "Input":
            return ()
        if self.name == "Add":
            return ("a", "b")
        if self.name == "Concat":
            return tuple(f"in{index}" for index in range(int(attrs["inputs_count"])))
        return ("in",)

    def output_ports(self, attrs: Mapping[str, object]) -> tuple[str, ...]:
        if self.name == "Output":
            return ()
        if self.name == "Split":
            return tuple(f"out{index}" for index, _ in enumerate(attrs["sizes"]))
        return ("out",)


_PLAIN_OPERATORS = (
    "Input", "Output", "Linear", "ReLU", "GELU", "Sigmoid", "Tanh", "LeakyReLU",
    "Softmax", "Dropout", "BatchNorm1D", "BatchNorm2D", "LayerNorm", "Flatten",
    "Reshape", "Transpose", "Add", "Concat", "Split",
)
_SPATIAL_OPERATORS = ("Conv", "MaxPool", "AvgPool", "AdaptiveAvgPool")
OPERATOR_REGISTRY = MappingProxyType({
    **{name: OperatorSpec(name, name) for name in _PLAIN_OPERATORS},
    "LazyLinear": OperatorSpec("LazyLinear", "Linear"),
    **{
        f"{prefix}{rank}D": OperatorSpec(f"{prefix}{rank}D", f"{prefix}{rank}D", rank)
        for prefix in _SPATIAL_OPERATORS
        for rank in (1, 2)
    },
})

__all__ = ["OPERATOR_REGISTRY", "REGISTRY_REVISION", "OperatorSpec"]
