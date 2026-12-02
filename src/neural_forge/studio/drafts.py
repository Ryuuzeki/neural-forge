"""Persist Studio drafts as versioned sidecars in a local workspace."""

import json
import os
import stat
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from uuid import UUID, uuid4

from neural_forge.diagnostics import NFError
from neural_forge.graph._schema import ATTRIBUTE_VALIDATORS, STRUCTURE_VALIDATOR
from neural_forge.graph.parser import MAX_GRAPH_BYTES, _decode_json, _json_pointer
from neural_forge.ops import OPERATOR_REGISTRY

MAX_DRAFT_BYTES = 2 * MAX_GRAPH_BYTES
_DRAFT_FILE = "studio.draft.json"
_STUDIO_VERSION = 1
_MAX_REVISION = (1 << 53) - 1

_DEFINITIONS = STRUCTURE_VALIDATOR.schema["$defs"]
_GRAPH = _DEFINITIONS["graph_structure"]
_DRAFT_GRAPH_VALIDATOR = STRUCTURE_VALIDATOR.evolve(schema={
    "$defs": _DEFINITIONS,
    **_GRAPH,
    "properties": {
        **_GRAPH["properties"],
        "nodes": {**_GRAPH["properties"]["nodes"], "minItems": 0},
    },
})
_DRAFT_ATTR_VALIDATORS = {
    name: ATTRIBUTE_VALIDATORS[name].evolve(schema={
        "$defs": _DEFINITIONS,
        **{
            key: value
            for key, value in _DEFINITIONS[f"attrs_{spec.canonical_name}"].items()
            if key != "required"
        },
    })
    for name, spec in OPERATOR_REGISTRY.items()
}
_POINT = {
    "type": "object", "required": ["x", "y"], "additionalProperties": False,
    "properties": {"x": {"type": "number"}, "y": {"type": "number"}},
}
_VIEW_ID = {"type": "string", "minLength": 1, "maxLength": 64}
_REVISION = {"type": "integer", "minimum": 1, "maximum": _MAX_REVISION}
_DRAFT_VALIDATOR = STRUCTURE_VALIDATOR.evolve(schema={
    "$defs": _DEFINITIONS,
    "type": "object",
    "additionalProperties": False,
    "required": [
        "studio_version", "project_id", "base_revision", "draft_revision",
        "graph_candidate", "view", "training_defaults", "saved_at",
    ],
    "properties": {
        "studio_version": {"type": "integer", "const": _STUDIO_VERSION},
        "project_id": {"type": "string"},
        "base_revision": {"anyOf": [_REVISION, {"type": "null"}]},
        "draft_revision": _REVISION,
        "graph_candidate": {"type": "object"},
        "training_defaults": {"type": "object"},
        "saved_at": {"type": "string"},
        "view": {
            "type": "object", "additionalProperties": False,
            "properties": {
                "positions": {
                    "type": "object", "maxProperties": 256,
                    "propertyNames": {"$ref": "#/$defs/node_id"},
                    "additionalProperties": _POINT,
                },
                "groups": {
                    "type": "array", "maxItems": 256,
                    "items": {
                        "type": "object", "additionalProperties": False,
                        "required": ["id", "label", "member_ids", "collapsed"],
                        "properties": {
                            "id": _VIEW_ID,
                            "label": {"type": "string", "minLength": 1, "maxLength": 128},
                            "member_ids": {
                                "type": "array", "maxItems": 256, "uniqueItems": True,
                                "items": {"$ref": "#/$defs/node_id"},
                            },
                            "collapsed": {"type": "boolean"},
                        },
                    },
                },
                "viewport": {
                    **_POINT, "required": ["x", "y", "zoom"],
                    "properties": {
                        **_POINT["properties"], "zoom": {"type": "number", "exclusiveMinimum": 0},
                    },
                },
                "collapsed_ids": {
                    "type": "array", "maxItems": 256, "uniqueItems": True, "items": _VIEW_ID,
                },
            },
        },
    },
})


def _invalid(path: str, message: str = "Draft value does not match the Studio schema") -> NFError:
    return NFError("E100_DRAFT_INVALID", message, json_path=path)


def _validate_schema(validator, value: object, prefix: tuple[str | int, ...] = ()) -> None:
    error = next(validator.iter_errors(value), None)
    if error is not None:
        raise _invalid(_json_pointer((*prefix, *error.absolute_path)))


def _json_bytes(value: object, *, limit: int, path: str) -> bytes:
    pending = [(value, 0)]
    while pending:
        item, depth = pending.pop()
        if depth > 32:
            raise _invalid(path, "Draft JSON exceeds the nesting limit")
        if isinstance(item, dict):
            if any(not isinstance(key, str) for key in item):
                raise _invalid(path, "Draft JSON object keys must be strings")
            pending.extend((child, depth + 1) for child in item.values())
        elif isinstance(item, list):
            pending.extend((child, depth + 1) for child in item)
        elif item is not None and type(item) not in (str, int, float, bool):
            raise _invalid(path, "Draft fields must contain JSON values")

    try:
        encoded = json.dumps(
            value, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode("utf-8")
    except (TypeError, ValueError, RecursionError) as error:
        raise _invalid(path, "Draft fields must contain finite UTF-8 JSON") from error
    if len(encoded) > limit:
        raise NFError(
            "E100_DRAFT_TOO_LARGE", "Draft data exceeds the allowed byte limit",
            json_path=path, expected=limit, actual=len(encoded),
        )
    return encoded


def _validate_document(document: object, project_id: str) -> bytes:
    prefix = ("graph_candidate",)
    encoded = _json_bytes(document, limit=MAX_DRAFT_BYTES, path="")
    _validate_schema(_DRAFT_VALIDATOR, document)
    if document["project_id"] != project_id:
        raise _invalid("/project_id", "Draft project ID must match its workspace record")
    try:
        saved_at = datetime.fromisoformat(document["saved_at"])
    except ValueError as error:
        raise _invalid("/saved_at", "Draft timestamp must be ISO-8601 UTC") from error
    if saved_at.tzinfo is None or saved_at.utcoffset() != timezone.utc.utcoffset(None):
        raise _invalid("/saved_at", "Draft timestamp must be ISO-8601 UTC")

    candidate = document["graph_candidate"]
    _json_bytes(candidate, limit=MAX_GRAPH_BYTES, path="/graph_candidate")
    _validate_schema(_DRAFT_GRAPH_VALIDATOR, candidate, prefix)
    seen = set()
    for index, node in enumerate(candidate["nodes"]):
        node_id = node["id"]
        if node_id in seen:
            raise _invalid(f"/graph_candidate/nodes/{index}/id", "Draft node IDs must be unique")
        seen.add(node_id)
        _validate_schema(
            _DRAFT_ATTR_VALIDATORS[node["type"]], node["attrs"], (*prefix, "nodes", index, "attrs")
        )
    return encoded


def _new_document(
    project_id: str,
    revision: int,
    graph_candidate: object,
    view: object,
    training_defaults: object,
    *,
    base_revision: int | None = None,
    name: str | None = None,
) -> dict:
    if name is not None:
        if not isinstance(graph_candidate, dict):
            raise _invalid("/graph_candidate")
        graph_candidate = {**graph_candidate, "name": name}
    return {
        "studio_version": _STUDIO_VERSION,
        "project_id": project_id,
        "base_revision": base_revision,
        "draft_revision": revision,
        "graph_candidate": graph_candidate,
        "view": {} if view is None else view,
        "training_defaults": {} if training_defaults is None else training_defaults,
        "saved_at": datetime.now(timezone.utc).isoformat(),
    }


def _is_project_id(value: str) -> bool:
    if not isinstance(value, str) or len(value) != 36:
        return False
    try:
        return str(UUID(value)) == value
    except ValueError:
        return False


def _path_error() -> NFError:
    return NFError(
        "E600_DRAFT_PATH", "Drafts use regular files under a UUID workspace directory"
    )


def _safe_path(path: Path, *, directory: bool) -> bool:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    reparse = getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    expected = stat.S_ISDIR if directory else stat.S_ISREG
    if reparse or not expected(info.st_mode):
        raise _path_error()
    return True


class DraftStore:
    """Share a workspace across threads in one Studio server process."""

    def __init__(self, root: Path) -> None:
        self._root = Path(os.path.abspath(root))
        self._lock = Lock()
        try:
            self._check_root()
            self._root.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise NFError("E600_DRAFT_WRITE", "Could not initialize the draft workspace") from error

    def _check_root(self) -> None:
        for directory in reversed(self._root.parents):
            _safe_path(directory, directory=True)
        _safe_path(self._root, directory=True)

    def _draft_path(self, project_id: str) -> Path:
        if not _is_project_id(project_id):
            raise _path_error()
        return self._root / project_id / _DRAFT_FILE

    def _read(self, project_id: str) -> dict:
        path = self._draft_path(project_id)
        try:
            self._check_root()
            if not _safe_path(path.parent, directory=True) or not _safe_path(path, directory=False):
                raise NFError("E600_DRAFT_NOT_FOUND", "Studio draft was not found")
            flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
            with os.fdopen(os.open(path, flags), "rb") as stream:
                data = stream.read(MAX_DRAFT_BYTES + 1)
        except OSError as error:
            raise NFError("E600_DRAFT_READ", "Could not read the Studio draft") from error
        try:
            if len(data) > MAX_DRAFT_BYTES:
                raise _invalid("", "Stored draft exceeds the allowed byte limit")
            document = _decode_json(data, max_bytes=MAX_DRAFT_BYTES)
            _validate_document(document, project_id)
        except NFError as error:
            raise NFError("E600_DRAFT_READ", "Stored Studio draft has invalid data") from error
        return document

    def _write(self, path: Path, payload: bytes) -> None:
        temporary = None
        try:
            _safe_path(path.parent, directory=True)
            _safe_path(path, directory=False)
            with NamedTemporaryFile(dir=path.parent, prefix=".draft-", suffix=".tmp", delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        except OSError as error:
            raise NFError("E600_DRAFT_WRITE", "Could not save the Studio draft") from error
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    # A cleanup failure cannot change the save result.
                    pass

    def _create(
        self, graph_candidate: object, view: object, name: str | None, training_defaults: object
    ) -> dict:
        project_id = str(uuid4())
        document = _new_document(project_id, 1, graph_candidate, view, training_defaults, name=name)
        payload = _validate_document(document, project_id)
        path = self._draft_path(project_id)
        try:
            self._check_root()
            path.parent.mkdir()
        except OSError as error:
            raise NFError("E600_DRAFT_WRITE", "Could not create the draft project") from error
        try:
            self._write(path, payload)
        except NFError:
            try:
                path.parent.rmdir()
            except OSError:
                pass
            raise
        return json.loads(payload)

    def create(
        self,
        graph_candidate: object,
        view: object = None,
        *,
        name: str | None = None,
        training_defaults: object = None,
    ) -> dict:
        with self._lock:
            return self._create(graph_candidate, view, name, training_defaults)

    def get(self, project_id: str) -> dict:
        with self._lock:
            return self._read(project_id)

    def list(self) -> list[dict]:
        with self._lock:
            try:
                self._check_root()
                project_ids = [path.name for path in self._root.iterdir() if _is_project_id(path.name)]
            except OSError as error:
                raise NFError("E600_DRAFT_READ", "Could not list the Studio drafts") from error
            summaries = []
            for project_id in sorted(project_ids):
                try:
                    draft = self._read(project_id)
                except NFError as error:
                    if error.code != "E600_DRAFT_NOT_FOUND":
                        raise
                    continue
                summaries.append({
                    "project_id": draft["project_id"],
                    "name": draft["graph_candidate"]["name"],
                    "draft_revision": draft["draft_revision"],
                    "saved_at": draft["saved_at"],
                })
            return sorted(summaries, key=lambda draft: draft["saved_at"], reverse=True)

    def replace(
        self,
        project_id: str,
        graph_candidate: object,
        view: object,
        *,
        expected_revision: int,
        training_defaults: object = None,
    ) -> dict:
        if type(expected_revision) is not int or not 1 <= expected_revision <= _MAX_REVISION:
            raise _invalid("/draft_revision", "Expected revision must be a positive draft revision")
        with self._lock:
            existing = self._read(project_id)
            revision = existing["draft_revision"]
            if revision != expected_revision:
                raise NFError(
                    "E600_DRAFT_CONFLICT", "Studio draft has a newer saved revision",
                    expected=revision, actual=expected_revision,
                    hint="Reload the saved draft or duplicate it before replacing it.",
                )
            if training_defaults is None:
                training_defaults = existing["training_defaults"]
            document = _new_document(
                project_id, revision + 1, graph_candidate, view, training_defaults,
                base_revision=existing["base_revision"],
            )
            payload = _validate_document(document, project_id)
            self._write(self._draft_path(project_id), payload)
            return json.loads(payload)

    def duplicate(self, project_id: str, *, name: str | None = None) -> dict:
        with self._lock:
            existing = self._read(project_id)
            if name is None:
                name = f'{existing["graph_candidate"]["name"][:123]} copy'
            return self._create(
                existing["graph_candidate"], existing["view"], name, existing["training_defaults"]
            )
