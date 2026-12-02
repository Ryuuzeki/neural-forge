"""Load the packaged NFIR Draft 2020-12 schema without network access."""

import json
from importlib.resources import files

from jsonschema import Draft202012Validator, validators

from neural_forge.ops import OPERATOR_REGISTRY


def _is_integer(_checker, instance: object) -> bool:
    # Draft 2020-12 accepts an integral float. NFIR integers use JSON integer literals.
    return type(instance) is int


_STRICT_VALIDATOR = validators.extend(
    Draft202012Validator,
    type_checker=Draft202012Validator.TYPE_CHECKER.redefine("integer", _is_integer),
)
_DEFINITIONS = json.loads(
    files(__package__).joinpath("nfir.schema.json").read_text(encoding="utf-8")
)["$defs"]
STRUCTURE_VALIDATOR = _STRICT_VALIDATOR(
    {"$defs": _DEFINITIONS, "$ref": "#/$defs/graph_structure"}
)
ATTRIBUTE_VALIDATORS = {
    name: _STRICT_VALIDATOR(
        {"$defs": _DEFINITIONS, "$ref": f"#/$defs/attrs_{spec.canonical_name}"}
    )
    for name, spec in OPERATOR_REGISTRY.items()
}
ATTRIBUTE_SCHEMAS = {
    name: _DEFINITIONS[f"attrs_{spec.canonical_name}"]["properties"]
    for name, spec in OPERATOR_REGISTRY.items()
}
