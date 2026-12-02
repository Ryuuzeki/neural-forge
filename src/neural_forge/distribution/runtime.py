"""Verify and provision the Windows x64 CPU runtime from a pinned offline pack."""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from tempfile import NamedTemporaryFile
from types import MappingProxyType
from typing import Mapping
from uuid import uuid4

_SCHEMA = 1
_ABI = "nfir-1.0"
_CHUNK = 1 << 20
_MAX_PACK_BYTES = 2 << 30
_MAX_MANIFEST_BYTES = 4 << 20
_DISK_RESERVE = 512 << 20
_HASH = re.compile(r"[a-f0-9]{64}")
_ID = re.compile(r"[a-f0-9]{32}")
_PYTHON = re.compile(r"3\.11\.[0-9]+")
_TORCH = re.compile(r"[0-9]+(?:\.[0-9]+)+\+cpu")
_VERSION = re.compile(r"[0-9]+(?:\.[A-Za-z0-9]+)+(?:[+.-][A-Za-z0-9]+)*")
_PART = re.compile(r"[A-Za-z0-9_.+() -]{1,140}")
_WHEEL = re.compile(
    r"([A-Za-z0-9_]+)-([A-Za-z0-9.+_]+)(?:-[0-9][A-Za-z0-9_]*)?"
    r"-[A-Za-z0-9_.]+-[A-Za-z0-9_.]+-[A-Za-z0-9_.]+\.whl"
)

_PYTHON_INFO = """
import json, platform, struct
print(json.dumps({'version': platform.python_version(), 'system': platform.system(),
                  'arch': platform.machine(), 'bits': struct.calcsize('P') * 8}))
"""

_SMOKE = """
import json, platform
import torch
from neural_forge import compile_graph, parse_graph, validate

torch.set_num_threads(1)
source = {
    'schema_version': '1.0', 'name': 'CPU runtime probe',
    'nodes': [
        {'id': 'x', 'type': 'Input', 'attrs': {'shape': [None, 2]}},
        {'id': 'fc', 'type': 'Linear', 'attrs': {'out_features': 1}},
        {'id': 'y', 'type': 'Output', 'attrs': {}},
    ],
    'edges': [
        {'from': {'node': 'x', 'port': 'out'}, 'to': {'node': 'fc', 'port': 'in'}},
        {'from': {'node': 'fc', 'port': 'out'}, 'to': {'node': 'y', 'port': 'in'}},
    ],
}
validated = validate(parse_graph(json.dumps(source))).require_valid()
compiled = compile_graph(validated, device='cpu', seed=42)
inputs = torch.tensor([[1.0, 2.0], [0.5, -1.0]], requires_grad=True)
output = compiled.model(inputs)
output.square().mean().backward()
assert list(output.shape) == [2, 1] and torch.isfinite(output).all().item()
assert inputs.grad is not None and torch.isfinite(inputs.grad).all().item()
assert compiled.parameter_count == 3
assert all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in compiled.model.parameters())
assert torch.version.cuda is None and str(output.device) == 'cpu'
print(json.dumps({'device': str(output.device), 'python_version': platform.python_version(),
                  'torch_version': str(torch.__version__), 'forward_shape': list(output.shape),
                  'backward': True, 'parameter_count': compiled.parameter_count}))
"""


class RuntimeErrorDetail(Exception):
    """An actionable runtime error without subprocess stdout or filesystem paths."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True, slots=True)
class RuntimePack:
    root: Path
    pack_digest: str
    app_version: str
    python_version: str
    torch_version: str
    wheel_lock_digest: str
    files: Mapping[str, str]
    bytes: int


def _strict_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    value: dict[str, object] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("duplicate key")
        value[key] = item
    return value


def _json_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False,
                      separators=(",", ":")).encode("utf-8") + b"\n"


def _reject_constant(_value: str) -> None:
    raise ValueError("nonfinite constant")


def _decode_object(raw: bytes, code: str) -> dict:
    try:
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=_strict_object, parse_constant=_reject_constant)
        if not isinstance(value, dict):
            raise ValueError("object required")
        return value
    except (ValueError, RecursionError) as error:
        raise RuntimeErrorDetail(code, "Expected a valid runtime JSON object") from error


def _read_small(path: Path, limit: int = _MAX_MANIFEST_BYTES) -> bytes:
    with path.open("rb") as stream:
        value = stream.read(limit + 1)
    if len(value) > limit:
        raise RuntimeErrorDetail("E600_PACK_FORMAT", "Runtime metadata exceeds the application limit")
    return value


def _safe_parts(relative: str) -> list[str]:
    parts = relative.split("/")
    if (len(parts) < 2 or parts[0] not in {"base", "wheelhouse"}
            or any(not _PART.fullmatch(part) or part.endswith((" ", "."))
                   or PureWindowsPath(part).is_reserved()
                   for part in parts)):
        raise RuntimeErrorDetail("E600_PACK_PATH", "Runtime pack contains an invalid file path")
    if parts[0] == "wheelhouse" and (len(parts) != 2 or _WHEEL.fullmatch(parts[1]) is None):
        raise RuntimeErrorDetail("E600_PACK_FORMAT", "The offline wheelhouse must contain wheels only")
    return parts


def _regular(path: Path, *, directory: bool = False) -> os.stat_result:
    item = path.lstat()
    kind = stat.S_ISDIR if directory else stat.S_ISREG
    if not kind(item.st_mode) or getattr(item, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise RuntimeErrorDetail("E600_PACK_PATH", "Runtime paths must use regular files and directories")
    return item


def _pack_file(root: Path, relative: str) -> tuple[Path, os.stat_result]:
    parts = _safe_parts(relative)
    location = root
    for part in parts[:-1]:
        location /= part
        _regular(location, directory=True)
    location /= parts[-1]
    return location, _regular(location)


def _checked_hash(path: Path, expected: str, size: int, target: Path | None = None) -> None:
    hashed = hashlib.sha256()
    remaining = size
    if target is None:
        with path.open("rb") as source:
            for block in iter(lambda: source.read(_CHUNK), b""):
                remaining -= len(block)
                if remaining < 0:
                    break
                hashed.update(block)
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        with path.open("rb") as source, target.open("xb") as output:
            for block in iter(lambda: source.read(_CHUNK), b""):
                remaining -= len(block)
                if remaining < 0:
                    break
                hashed.update(block)
                output.write(block)
    if remaining != 0 or not hmac.compare_digest(hashed.hexdigest(), expected):
        raise RuntimeErrorDetail("E600_PACK_INTEGRITY", "A runtime-pack file failed its SHA-256 check")


def load_pack(root: Path, expected_manifest_digest: str) -> RuntimePack:
    """Validate the caller's manifest pin and list the pack's admitted payload files."""
    if not _HASH.fullmatch(expected_manifest_digest):
        raise RuntimeErrorDetail("E600_PACK_PIN", "Supply an approved SHA-256 manifest digest")
    root = Path(root).absolute()
    try:
        _regular(root, directory=True)
        manifest = root / "manifest.json"
        _regular(manifest)
        data = _read_small(manifest)
        observed = hashlib.sha256(data).hexdigest()
        if not hmac.compare_digest(observed, expected_manifest_digest):
            raise RuntimeErrorDetail("E600_PACK_PIN", "Runtime pack manifest differs from its approved digest")
        body = _decode_object(data, "E600_PACK_FORMAT")
        keys = {"schema", "os", "arch", "device", "app_version", "engine_abi", "python_version",
                "torch_version", "wheel_lock_digest", "files"}
        if (set(body) != keys or type(body["schema"]) is not int or body["schema"] != _SCHEMA
                or tuple(body[key] for key in ("os", "arch", "device", "engine_abi")) != ("Windows", "AMD64", "cpu", _ABI)
                or not all(isinstance(body[key], str) and pattern.fullmatch(body[key]) for key, pattern in (
                    ("app_version", _VERSION), ("python_version", _PYTHON), ("torch_version", _TORCH),
                    ("wheel_lock_digest", _HASH)))
                or not isinstance(body["files"], dict) or not 1 <= len(body["files"]) <= 20_000):
            raise RuntimeErrorDetail("E600_PACK_FORMAT", "Unsupported or malformed Windows CPU runtime manifest")
        files = body["files"]
        if "base/python.exe" not in files:
            raise RuntimeErrorDetail("E600_PACK_FORMAT", "The approved base interpreter is missing from the pack")
        if len({name.casefold() for name in files}) != len(files):
            raise RuntimeErrorDetail("E600_PACK_PATH", "Runtime pack paths collide on Windows")
        size = 0
        for relative, expected in files.items():
            if not isinstance(expected, str) or not _HASH.fullmatch(expected):
                raise RuntimeErrorDetail("E600_PACK_FORMAT", "Every pack file requires a SHA-256")
            _, item = _pack_file(root, relative)
            size += item.st_size
            if size > _MAX_PACK_BYTES:
                raise RuntimeErrorDetail("E600_PACK_FORMAT", "Runtime pack exceeds the application size limit")
        pack = RuntimePack(root, observed, body["app_version"], body["python_version"], body["torch_version"],
                           body["wheel_lock_digest"], MappingProxyType(files), size)
        _wheel_requirements(pack)
        return pack
    except OSError as error:
        raise RuntimeErrorDetail("E600_PACK_READ", "Runtime pack could not be read") from error


def verify_pack(root: Path, expected_manifest_digest: str) -> RuntimePack:
    pack = load_pack(root, expected_manifest_digest)
    try:
        for relative, expected in pack.files.items():
            source, item = _pack_file(pack.root, relative)
            _checked_hash(source, expected, item.st_size)
    except OSError as error:
        raise RuntimeErrorDetail("E600_PACK_READ", "Runtime pack could not be read") from error
    return pack


def _wheel_requirements(pack: RuntimePack, runtime: Path | None = None) -> str:
    versions = {}
    lines = []
    for path, checksum in sorted(pack.files.items()):
        if path.startswith("wheelhouse/"):
            match = _WHEEL.fullmatch(path.removeprefix("wheelhouse/"))
            assert match is not None
            name, version = match.groups()
            package = name.lower().replace("_", "-")
            if package in versions:
                raise RuntimeErrorDetail("E600_PACK_FORMAT", "Use exactly one wheel per package in a runtime pack")
            versions[package] = version
            reference = f"{package}=={version}" if runtime is None else (runtime / path).as_uri()
            lines.append(f"{reference} --hash=sha256:{checksum}")
    if versions.get("torch") != pack.torch_version or versions.get("neural-forge") != pack.app_version:
        raise RuntimeErrorDetail("E600_PACK_FORMAT", "The runtime pack must pin its CPU Torch and Neural Forge wheels")
    return "\n".join(lines) + "\n"


def _windows_x64() -> bool:
    return sys.platform == "win32" and platform.machine().upper() in {"AMD64", "X86_64"}


@contextmanager
def _provision_lock(path: Path):
    import msvcrt

    if path.exists() or path.is_symlink():
        _regular(path)
    with path.open("a+b") as lock:
        if lock.tell() == 0:
            lock.write(b"\0")
            lock.flush()
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise RuntimeErrorDetail("E600_RUNTIME_BUSY", "Another runtime installation is in progress") from error
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def _atomic_json(path: Path, result: dict) -> None:
    with NamedTemporaryFile(mode="wb", dir=path.parent, prefix=".runtime-", delete=False) as staged:
        temporary = Path(staged.name)
        try:
            staged.write(_json_bytes(result))
            staged.flush()
            os.fsync(staged.fileno())
            staged.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def _isolated_env() -> dict[str, str]:
    result = {key: value for key, value in os.environ.items()
              if not key.upper().startswith(("PYTHON", "PIP", "UV_", "VIRTUAL_ENV", "CONDA"))}
    system_root = os.environ.get("SystemRoot", r"C:\Windows")
    result["PATH"] = os.pathsep.join((str(Path(system_root) / "System32"), system_root))
    result["PIP_CONFIG_FILE"] = os.devnull
    return result


def _execute(python: Path, args: list[str], cwd: Path, *, code: str, timeout: float) -> bytes:
    try:
        return subprocess.run([str(python), "-I", *args], cwd=cwd, env=_isolated_env(), check=True,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout).stdout
    except (OSError, subprocess.SubprocessError) as error:
        raise RuntimeErrorDetail(code, "The Windows CPU runtime command did not complete") from error


def _activate_pack(pack: RuntimePack, candidate: Path) -> dict:
    with NamedTemporaryFile(mode="wb", dir=candidate, prefix=".requirements-", suffix=".txt", delete=False) as frozen:
        requirements = Path(frozen.name)
        frozen.write(_wheel_requirements(pack, candidate).encode("ascii"))
    base = candidate / "base" / "python.exe"
    python_info = _decode_object(_execute(base, ["-c", _PYTHON_INFO], candidate, code="E600_RUNTIME_BASE", timeout=20),
                                 "E600_RUNTIME_BASE")
    if (python_info.get("version") != pack.python_version or python_info.get("system") != "Windows"
            or python_info.get("arch", "").upper() not in {"AMD64", "X86_64"} or python_info.get("bits") != 64):
        raise RuntimeErrorDetail("E600_RUNTIME_BASE", "The approved base does not match Windows x64 Python 3.11")
    venv = candidate / "venv"
    _execute(base, ["-m", "venv", "--copies", str(venv)], candidate, code="E600_RUNTIME_VENV", timeout=120)
    interpreter = venv / "Scripts" / "python.exe"
    _execute(interpreter,
             ["-m", "pip", "--isolated", "--disable-pip-version-check", "--no-input", "install",
              "--no-index", "--no-cache-dir", "--no-deps", "--require-hashes", "--only-binary=:all:",
              "--find-links", str(candidate / "wheelhouse"), "-r", str(requirements)],
             candidate, code="E600_RUNTIME_INSTALL", timeout=900)
    _execute(interpreter, ["-m", "pip", "--isolated", "--disable-pip-version-check", "check"],
             candidate, code="E600_RUNTIME_INSTALL", timeout=30)
    health = _decode_object(_execute(interpreter, ["-c", _SMOKE], candidate,
                                    code="E600_RUNTIME_SMOKE", timeout=90), "E600_RUNTIME_SMOKE")
    if (health.get("device") != "cpu" or health.get("backward") is not True
            or health.get("torch_version") != pack.torch_version or health.get("python_version") != pack.python_version):
        raise RuntimeErrorDetail("E600_RUNTIME_SMOKE", "CPU probe did not match the approved runtime manifest")
    return health


class RuntimeManager:
    """Create a verified venv in an unused final directory and atomically activate it."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root).absolute()

    def provision(self, pack_path: Path, *, expected_manifest_digest: str) -> dict:
        if not _windows_x64():
            raise RuntimeErrorDetail("E600_RUNTIME_PLATFORM", "This runtime profile supports Windows x64")
        pack = load_pack(pack_path, expected_manifest_digest)
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            _regular(self.root, directory=True)
            with _provision_lock(self.root / "provision.lock"):
                if shutil.disk_usage(self.root).free < pack.bytes * 5 + _DISK_RESERVE:
                    raise RuntimeErrorDetail("E600_RUNTIME_SPACE", "There is insufficient space for the staged CPU runtime")
                return self._install(pack)
        except OSError as error:
            raise RuntimeErrorDetail("E600_RUNTIME_WRITE", "Could not store the managed CPU runtime") from error

    def _install(self, pack: RuntimePack) -> dict:
        runtime_id = uuid4().hex
        candidate = self.root / "runtimes" / runtime_id
        candidate.parent.mkdir(exist_ok=True)
        _regular(candidate.parent, directory=True)
        candidate.mkdir()
        record = {
            "schema": _SCHEMA, "runtime_id": runtime_id, "app_version": pack.app_version,
            "engine_abi": _ABI, "os": "Windows", "arch": "AMD64", "pack_digest": pack.pack_digest,
            "wheel_lock_digest": pack.wheel_lock_digest, "python_version": pack.python_version,
            "supported_devices": ["cpu"],
        }
        record_path = candidate / "runtime.json"
        _atomic_json(record_path, record | {"health_status": "INSTALLING"})
        try:
            for relative, expected in sorted(pack.files.items()):
                source, item = _pack_file(pack.root, relative)
                _checked_hash(source, expected, item.st_size, candidate.joinpath(*relative.split("/")))
            _atomic_json(record_path, record | {"health_status": "VERIFYING"})
            health = _activate_pack(pack, candidate)
            ready = record | {"health_status": "READY", "health": health,
                              "installed_at": datetime.now(timezone.utc).isoformat()}
            _atomic_json(record_path, ready)
            _atomic_json(self.root / "active.json", {"runtime_id": runtime_id, "pack_digest": pack.pack_digest})
            return ready
        except (RuntimeErrorDetail, OSError) as error:
            _atomic_json(record_path, record | {"health_status": "FAILED",
                                              "error_code": getattr(error, "code", "E600_RUNTIME_WRITE")})
            raise

    def active_record(self) -> dict:
        try:
            _regular(self.root, directory=True)
            _regular(self.root / "active.json")
            pointer = _decode_object(_read_small(self.root / "active.json", 2048), "E600_RUNTIME_ACTIVE")
            runtime_id, pack_digest = pointer.get("runtime_id"), pointer.get("pack_digest")
            if (not isinstance(runtime_id, str) or not _ID.fullmatch(runtime_id)
                    or not isinstance(pack_digest, str) or not _HASH.fullmatch(pack_digest)):
                raise RuntimeErrorDetail("E600_RUNTIME_ACTIVE", "Invalid runtime activation pointer")
            candidate = self.root / "runtimes" / runtime_id
            _regular(self.root / "runtimes", directory=True)
            _regular(candidate, directory=True)
            _regular(candidate / "runtime.json")
            ready = _decode_object(_read_small(candidate / "runtime.json"), "E600_RUNTIME_ACTIVE")
            if (ready.get("runtime_id") != runtime_id or ready.get("health_status") != "READY"
                    or ready.get("pack_digest") != pack_digest or ready.get("engine_abi") != _ABI):
                raise RuntimeErrorDetail("E600_RUNTIME_ACTIVE", "The active runtime record is invalid or incompatible")
            return ready
        except OSError as error:
            raise RuntimeErrorDetail("E600_RUNTIME_ACTIVE", "No verified CPU runtime is active") from error

    def active_python(self) -> Path:
        record = self.active_record()
        venv = self.root / "runtimes" / record["runtime_id"] / "venv"
        try:
            _regular(venv, directory=True)
            _regular(venv / "Scripts", directory=True)
            interpreter = venv / "Scripts" / "python.exe"
            _regular(interpreter)
            return interpreter
        except OSError as error:
            raise RuntimeErrorDetail("E600_RUNTIME_ACTIVE", "The active CPU interpreter is missing") from error


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("verify", "provision"):
        sub = commands.add_parser(command)
        sub.add_argument("--pack", required=True, type=Path)
        sub.add_argument("--manifest-sha256", required=True)
        if command == "provision":
            sub.add_argument("--root", required=True, type=Path)
    commands.add_parser("active").add_argument("--root", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "verify":
            pack = verify_pack(args.pack, args.manifest_sha256)
            result = {"ok": True, "pack_digest": pack.pack_digest, "files": len(pack.files), "bytes": pack.bytes}
        elif args.command == "provision":
            result = RuntimeManager(args.root).provision(args.pack, expected_manifest_digest=args.manifest_sha256)
        else:
            manager = RuntimeManager(args.root)
            result = manager.active_record() | {"interpreter": str(manager.active_python())}
    except RuntimeErrorDetail as error:
        print(json.dumps({"ok": False, "code": error.code, "message": str(error)}), file=sys.stderr)
        return 2
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
