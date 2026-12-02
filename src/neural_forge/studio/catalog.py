"""Expose read-only NFIR metadata for the Studio operator palette."""

import json
from importlib.resources import files

from neural_forge.ops import OPERATOR_REGISTRY, REGISTRY_REVISION

_CATEGORIES = {
    "Input": "Graph", "Output": "Graph", "Linear": "Dense", "LazyLinear": "Dense",
    "ReLU": "Activation", "LeakyReLU": "Activation", "GELU": "Activation",
    "Sigmoid": "Activation", "Tanh": "Activation", "Softmax": "Activation",
    "Dropout": "Regularization", "LayerNorm": "Normalization",
    "BatchNorm1D": "Normalization", "BatchNorm2D": "Normalization",
    "Add": "Merge & split", "Concat": "Merge & split", "Split": "Merge & split",
    "Flatten": "Shape", "Transpose": "Shape", "Reshape": "Shape",
}


def registry_payload() -> dict[str, object]:
    schema = json.loads(files("neural_forge.graph").joinpath("nfir.schema.json").read_text("utf-8"))
    operators = []
    for name, spec in sorted(OPERATOR_REGISTRY.items()):
        operator = {
            "name": name,
            "title": name,
            "category": _CATEGORIES.get(name, "Convolution" if name.startswith("Conv") else "Pooling"),
            "canonical_name": spec.canonical_name,
            "version": spec.version,
            "attrs_schema": schema["$defs"][f"attrs_{spec.canonical_name}"],
            "input_ports": () if name == "Concat" else spec.input_ports({}),
            "output_ports": () if name == "Split" else spec.output_ports({}),
        }
        if name == "Concat":
            operator["input_ports_from"] = {"attribute": "inputs_count", "prefix": "in", "mode": "integer"}
        if name == "Split":
            operator["output_ports_from"] = {"attribute": "sizes", "prefix": "out", "mode": "length"}
        operators.append(operator)
    return {"registry_revision": REGISTRY_REVISION, "schema_version": "1.0", "schema": schema, "operators": operators}
