"""Parse bounded, declarative NFIR input."""

import json
from math import isfinite, prod
from os import PathLike
from typing import Iterable

from neural_forge.diagnostics import NFError
from neural_forge.ops import OPERATOR_REGISTRY

from ._schema import ATTRIBUTE_SCHEMAS, ATTRIBUTE_VALIDATORS, STRUCTURE_VALIDATOR
from .model import EdgeSpec, Endpoint, GraphSpec, NodeSpec

MAX_GRAPH_BYTES = 1 << 20
MAX_SAMPLE_ELEMENTS = 1_000_000
_SPATIAL_ATTRIBUTES = {"kernel_size", "stride", "padding", "dilation", "output_size"}


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise NFError(
                "E100_DUPLICATE_KEY",
                "NFIR JSON object contains a duplicate key.",
                hint="Keep a single definition for each object key.",
            )
        result[key] = value
    return result


def _reject_nonfinite(_literal: str) -> None:
    raise NFError(
        "E100_NONFINITE_NUMBER",
        "NFIR JSON numbers must be finite.",
        hint="Replace NaN or Infinity with a finite JSON number.",
    )


def _parse_float(literal: str) -> float:
    number = float(literal)
    if not isfinite(number):
        _reject_nonfinite(literal)
    return number


def _decode_json(source: str | bytes, *, max_bytes: int = MAX_GRAPH_BYTES) -> object:
    try:
        if len(source) > max_bytes:
            _raise_size_error()
        if isinstance(source, str):
            source = source.encode("utf-8")
        if len(source) > max_bytes:
            _raise_size_error()
        return json.loads(
            source.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
            parse_float=_parse_float,
            parse_constant=_reject_nonfinite,
        )
    except UnicodeError as error:
        raise NFError(
            "E100_JSON_ENCODING", "NFIR must be encoded as UTF-8.",
            hint="Save the graph as UTF-8 JSON.",
        ) from error
    except json.JSONDecodeError as error:
        raise NFError(
            "E100_INVALID_JSON", "NFIR contains invalid JSON syntax.",
            actual={"line": error.lineno, "column": error.colno},
            hint="Check the JSON near the reported line and column.",
        ) from error
    except (RecursionError, ValueError) as error:
        raise NFError(
            "E100_INVALID_JSON", "NFIR JSON nesting or number length is too large.",
            hint="Use the supported NFIR structure and bounded numeric literals.",
        ) from error


def _raise_size_error() -> None:
    raise NFError(
        "E100_GRAPH_TOO_LARGE", "NFIR exceeds the 1 MiB input limit.",
        expected=MAX_GRAPH_BYTES, hint="Use a smaller NFIR graph.",
    )


def _json_pointer(parts: Iterable[str | int]) -> str:
    return "".join("/" + str(part).replace("~", "~0").replace("/", "~1") for part in parts)


def _validation_error(validator, value: object):
    try:
        return next(validator.iter_errors(value), None)
    except RecursionError as error:
        raise NFError(
            "E100_INVALID_JSON", "NFIR JSON nesting is too deep.",
            hint="Use flat operator attributes and the documented NFIR graph structure.",
        ) from error


def _check_graph_structure(document: object) -> None:
    if isinstance(document, dict) and "schema_version" in document:
        if document["schema_version"] != "1.0":
            raise NFError(
                "E100_SCHEMA_VERSION", "Unsupported NFIR schema version.",
                json_path="/schema_version", expected="1.0",
                hint="Supply a graph with schema_version 1.0.",
            )
    error = _validation_error(STRUCTURE_VALIDATOR, document)
    if error is None:
        return
    path = list(error.absolute_path)
    if len(path) == 3 and path[0] == "nodes" and path[2] == "type":
        raise NFError(
            "E100_UNKNOWN_OPERATOR", "Node type is not in the NFIR operator registry.",
            json_path=_json_pointer(path), hint="Use a documented NFIR operator name.",
        )
    raise NFError(
        "E100_SCHEMA", "NFIR value does not match the graph schema.",
        json_path=_json_pointer(path),
        hint="Check required fields, value types, and limits in nfir.schema.json.",
    )


def _normalize_attrs(node: dict, index: int) -> dict:
    name = node["type"]
    attrs = node["attrs"].copy()
    error = _validation_error(ATTRIBUTE_VALIDATORS[name], attrs)
    if error is not None:
        raise NFError(
            "E300_INVALID_ATTRIBUTE", f"Invalid attributes for {name}.",
            node_id=node["id"],
            json_path=_json_pointer(("nodes", index, "attrs", *error.absolute_path)),
            hint=f"Check the {name} attributes defined by the NFIR schema.",
        )

    spatial_rank = OPERATOR_REGISTRY[name].spatial_rank
    for key, schema in ATTRIBUTE_SCHEMAS[name].items():
        if "default" in schema:
            attrs.setdefault(key, schema["default"])
        if key in attrs and schema.get("type") == "number":
            attrs[key] = _normalize_number(attrs[key], node["id"], index, key)
        if key in attrs and key in _SPATIAL_ATTRIBUTES and isinstance(attrs[key], int):
            attrs[key] = [attrs[key]] * spatial_rank
    if name.startswith(("MaxPool", "AvgPool")):
        attrs.setdefault("stride", attrs["kernel_size"])
    return attrs


def _normalize_number(value: int | float, node_id: str, index: int, key: str) -> float:
    try:
        result = float(value)
    except OverflowError as error:
        raise NFError(
            "E300_INVALID_ATTRIBUTE", "Operator attribute exceeds the floating-point range.",
            node_id=node_id, json_path=f"/nodes/{index}/attrs/{key}",
            hint="Use a finite floating-point attribute value.",
        ) from error
    return result or 0.0


def _parse_nodes(raw_nodes: list[dict]) -> tuple[NodeSpec, ...]:
    nodes = []
    seen = set()
    operator_counts = {"Input": 0, "Output": 0}
    for index, raw in enumerate(raw_nodes):
        node_id, name = raw["id"], raw["type"]
        if node_id in seen:
            raise NFError(
                "E100_DUPLICATE_NODE_ID", "Node IDs must be unique.",
                node_id=node_id, json_path=f"/nodes/{index}/id",
                hint="Choose a unique node ID and update references to it.",
            )
        seen.add(node_id)
        attrs = _normalize_attrs(raw, index)
        if name in operator_counts:
            operator_counts[name] += 1
        if name == "Input" and prod(attrs["shape"][1:]) > MAX_SAMPLE_ELEMENTS:
            raise NFError(
                "E300_INPUT_BUDGET", "Input exceeds the per-sample element limit.",
                node_id=node_id, json_path=f"/nodes/{index}/attrs/shape",
                expected=MAX_SAMPLE_ELEMENTS, hint="Use smaller input dimensions.",
            )
        nodes.append(NodeSpec(node_id, name, attrs))

    for name, count in operator_counts.items():
        if count != 1:
            raise NFError(
                "E100_IO_COUNT", f"NFIR requires exactly one {name} node.",
                json_path="/nodes", expected=1, actual=count,
                hint=f"Declare one {name} node.",
            )
    return tuple(nodes)


def parse_graph(source: str | bytes) -> GraphSpec:
    """Parse NFIR without allocating tensors or checking graph topology."""
    if not isinstance(source, (str, bytes)):
        raise TypeError("source must be str or bytes")
    document = _decode_json(source)
    _check_graph_structure(document)
    try:
        document["name"].encode("utf-8")
    except UnicodeError as error:
        raise NFError(
            "E100_JSON_ENCODING", "Graph name contains an invalid Unicode character.",
            json_path="/name", hint="Use Unicode scalar values in the graph name.",
        ) from error
    return GraphSpec(
        schema_version=document["schema_version"],
        name=document["name"],
        nodes=_parse_nodes(document["nodes"]),
        edges=tuple(
            EdgeSpec(Endpoint(**edge["from"]), Endpoint(**edge["to"]))
            for edge in document["edges"]
        ),
    )


def load_graph(path: str | PathLike[str]) -> GraphSpec:
    """Read one local NFIR JSON file, with a bounded read."""
    try:
        with open(path, "rb") as graph_file:
            source = graph_file.read(MAX_GRAPH_BYTES + 1)
    except (OSError, ValueError) as error:
        raise NFError(
            "E600_GRAPH_READ", "Could not read the NFIR graph file.",
            hint="Check that the file exists and is readable.",
            cause_type=type(error).__name__,
        ) from error
    return parse_graph(source)
