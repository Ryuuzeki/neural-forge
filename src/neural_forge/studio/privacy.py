"""Local privacy preferences and explicitly approved diagnostic downloads."""

import hashlib
import hmac
import json
import os
import platform
import re
import stat
from collections import OrderedDict
from collections.abc import Callable
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock

from fastapi import FastAPI, Request, Response
from fastapi.concurrency import run_in_threadpool

from neural_forge.diagnostics import NFError
from neural_forge.graph.parser import _decode_json

from . import StudioRequestError, _read_json

_SETTINGS_API = "/api/v1/settings/privacy"
_DIAGNOSTICS_API = "/api/v1/diagnostics"
_MAX_SETTINGS_BYTES = 1024
_MAX_PREVIEWS = 32
_DEFAULTS = {"schema_version": 1, "update_check": "manual", "diagnostic_share": False, "changed_at": None}
_FIELDS = {"update_check", "diagnostic_share"}
_SHA256 = re.compile(r"[a-f0-9]{64}")
_VERSION = re.compile(r"\d{1,4}\.\d{1,4}\.\d{1,4}(?:\+(?:cpu|cu\d{2,4}))?", re.ASCII)
_READY_STATES = ("READY_CPU", "READY_CUDA", "NOT_READY", "REPAIR_REQUIRED")
_RUNTIME_PROFILES = ("development", "managed", "managed_cpu")
_CHECK_CODES = {
    "runtime_manifest": ("RUNTIME_MANIFEST_VERIFIED", "DEVELOPMENT_RUNTIME", "RUNTIME_MANIFEST_INVALID"),
    "workspace_write": ("WORKSPACE_WRITABLE", "WORKSPACE_UNAVAILABLE"),
    "disk_reserve": ("DISK_RESERVE_OK", "DISK_RESERVE_LOW"),
    "loopback": ("LOOPBACK_SESSION_READY",),
    "cpu_forward_backward": ("CPU_PROBE_OK", "CPU_PROBE_FAILED", "PROBE_TIMEOUT", "PROBE_UNAVAILABLE"),
    "cuda_forward_backward": (
        "CUDA_NOT_REQUESTED", "CUDA_PROBE_OK", "CUDA_PROBE_FAILED", "CUDA_UNAVAILABLE",
        "PROBE_TIMEOUT", "PROBE_UNAVAILABLE",
    ),
}


def _canonical_json(value: dict) -> bytes:
    return json.dumps(value, ensure_ascii=True, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("ascii")


def _safe_path(path: Path, *, directory: bool) -> bool:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    expected = stat.S_ISDIR if directory else stat.S_ISREG
    if not expected(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise OSError("Privacy preferences require a regular local state path")
    return True


def _settings_patch(value: object) -> dict:
    if (not isinstance(value, dict) or not value or set(value) - _FIELDS
            or "update_check" in value and value["update_check"] not in ("manual", "off")
            or "diagnostic_share" in value and type(value["diagnostic_share"]) is not bool):
        raise ValueError("Invalid privacy preferences")
    return value


def _utc_timestamp(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.endswith("Z"):
        raise ValueError("Invalid privacy timestamp")
    parsed = datetime.fromisoformat(value)
    return parsed.isoformat(timespec="microseconds").replace("+00:00", "Z")


class PrivacyStore:
    """Keep one preferences snapshot per Studio state directory."""

    def __init__(self, root: Path) -> None:
        self._root = Path(os.path.abspath(root))
        self._path = self._root / "privacy.json"
        self._lock = Lock()

    def _check_root(self) -> None:
        for directory in (*reversed(self._root.parents), self._root):
            _safe_path(directory, directory=True)

    def _read(self) -> dict:
        self._check_root()
        if not _safe_path(self._path, directory=False):
            return _DEFAULTS.copy()
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
        with os.fdopen(os.open(self._path, flags), "rb") as stream:
            stored = _decode_json(stream.read(_MAX_SETTINGS_BYTES + 1), max_bytes=_MAX_SETTINGS_BYTES)
        if (not isinstance(stored, dict) or set(stored) != set(_DEFAULTS)
                or type(stored["schema_version"]) is not int or stored["schema_version"] != 1):
            raise ValueError("Invalid privacy document")
        _settings_patch({key: stored[key] for key in _FIELDS})
        stored["changed_at"] = _utc_timestamp(stored["changed_at"])
        return stored

    def get(self) -> dict:
        with self._lock:
            return self._read()

    def patch(self, changes: dict) -> dict:
        with self._lock:
            current = self._read()
            if all(current[key] == value for key, value in changes.items()):
                return current
            updated = current | changes
            updated["changed_at"] = datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")
            self._root.mkdir(parents=True, exist_ok=True)
            self._check_root()
            temporary = None
            try:
                with NamedTemporaryFile(dir=self._root, prefix=".privacy-", suffix=".tmp", delete=False) as stream:
                    temporary = Path(stream.name)
                    stream.write(_canonical_json(updated))
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, self._path)
            finally:
                if temporary is not None:
                    try:
                        temporary.unlink(missing_ok=True)
                    except OSError:
                        pass
            return updated


def _safe_version(value: object) -> str | None:
    return value if isinstance(value, str) and _VERSION.fullmatch(value) else None


def _app_version() -> str | None:
    try:
        return _safe_version(version("neural-forge"))
    except PackageNotFoundError:
        return None


def safe_diagnostics(snapshot: object) -> dict:
    """Project a readiness snapshot onto a fixed, public schema."""
    report = snapshot if isinstance(snapshot, dict) else {}
    available_checks = report.get("checks")
    checks = {}
    if isinstance(available_checks, (tuple, list)):
        for row in available_checks[:32]:
            if not isinstance(row, dict):
                continue
            identifier, status, code = row.get("id"), row.get("status"), row.get("code")
            if (isinstance(identifier, str) and identifier in _CHECK_CODES
                    and status in ("PASS", "FAIL", "SKIP") and code in _CHECK_CODES[identifier]):
                checks.setdefault(identifier, {"id": identifier, "status": status, "code": code})
    profile, state = report.get("runtime_profile"), report.get("status")
    system = platform.system()
    return {
        "bundle_version": 1,
        "app_version": _app_version(),
        "os_family": system if system in ("Windows", "Linux", "Darwin") else "Other",
        "runtime": {
            "python_version": _safe_version(platform.python_version()),
            "version": _safe_version(report.get("runtime_version")),
            "profile": profile if profile in _RUNTIME_PROFILES else None,
            "readiness": state if state in _READY_STATES else "NOT_RUN",
        },
        "checks": [checks[key] for key in sorted(checks)],
        "error_codes": sorted({check["code"] for check in checks.values() if check["status"] == "FAIL"}),
        "redacted_events": [],
        "file_hashes": {},
    }


class _Previews:
    """Keep only the latest preview for each of the most recent sessions."""

    def __init__(self) -> None:
        self._entries: OrderedDict[bytes, tuple[str, bytes]] = OrderedDict()
        self._lock = Lock()

    def put(self, session: bytes, payload: bytes) -> str:
        digest = hashlib.sha256(payload).hexdigest()
        with self._lock:
            self._entries[session] = (digest, payload)
            self._entries.move_to_end(session)
            if len(self._entries) > _MAX_PREVIEWS:
                self._entries.popitem(last=False)
        return digest

    def consume(self, session: bytes, digest: str) -> bytes | None:
        with self._lock:
            entry = self._entries.get(session)
            if entry is None or not hmac.compare_digest(entry[0], digest):
                return None
            return self._entries.pop(session)[1]


def _session_key(request: Request) -> bytes:
    # The Studio authenticator already verified this token against its session cookie.
    return hashlib.sha256(request.headers["X-Session-Token"].encode("ascii")).digest()


def register_privacy_routes(
    app: FastAPI, state_root: Path, authenticate: Callable[[Request], str],
    readiness: Callable[[], dict | None],
) -> None:
    store = PrivacyStore(state_root)
    previews = _Previews()

    async def access_settings(request_id: str, operation, *args):
        try:
            return await run_in_threadpool(operation, *args)
        except (NFError, OSError, ValueError) as error:
            raise StudioRequestError(503, "E600_PRIVACY_STATE", "Studio could not access local privacy preferences",
                                     request_id) from error

    @app.get(_SETTINGS_API)
    async def privacy_settings(request: Request):
        return await access_settings(authenticate(request), store.get)

    @app.patch(_SETTINGS_API)
    async def update_privacy_settings(request: Request):
        request_id = authenticate(request)
        raw = await _read_json(request, request_id, _MAX_SETTINGS_BYTES)
        try:
            patch = _settings_patch(raw)
        except ValueError as error:
            raise StudioRequestError(422, "E100_PRIVACY_SETTINGS", "Send valid local privacy preferences",
                                     request_id) from error
        return await access_settings(request_id, store.patch, patch)

    @app.post(f"{_DIAGNOSTICS_API}/preview")
    async def preview_diagnostics(request: Request):
        request_id = authenticate(request)
        if await _read_json(request, request_id, _MAX_SETTINGS_BYTES) != {}:
            raise StudioRequestError(422, "E100_DIAGNOSTIC_BODY", "Diagnostic preview accepts an empty JSON object",
                                     request_id)
        try:
            snapshot = await run_in_threadpool(readiness)
        except (NFError, OSError) as error:
            raise StudioRequestError(503, "E500_DIAGNOSTIC_UNAVAILABLE", "Diagnostic status is unavailable",
                                     request_id) from error
        bundle = safe_diagnostics(snapshot)
        digest = previews.put(_session_key(request), _canonical_json(bundle))
        return {"digest": digest, "bundle": bundle}

    @app.post(f"{_DIAGNOSTICS_API}/export")
    async def export_diagnostics(request: Request):
        request_id = authenticate(request)
        body = await _read_json(request, request_id, _MAX_SETTINGS_BYTES)
        if (not isinstance(body, dict) or set(body) != {"digest", "consent"}
                or not isinstance(body["digest"], str) or not _SHA256.fullmatch(body["digest"])):
            raise StudioRequestError(422, "E100_DIAGNOSTIC_BODY", "Send the diagnostic preview digest and consent",
                                     request_id)
        if body["consent"] is not True:
            raise StudioRequestError(422, "E100_DIAGNOSTIC_CONSENT", "Confirm the local download explicitly", request_id)
        payload = previews.consume(_session_key(request), body["digest"])
        if payload is None:
            raise StudioRequestError(409, "E200_DIAGNOSTIC_PREVIEW_STALE", "Request a fresh diagnostic preview first",
                                     request_id)
        return Response(payload, media_type="application/json", headers={
            "Content-Disposition": 'attachment; filename="neuralforge-diagnostics.json"',
        })
