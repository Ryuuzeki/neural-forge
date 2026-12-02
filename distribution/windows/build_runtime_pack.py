"""Build an internal Windows CPU wheelhouse from uv.lock and an approved base Python."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import unquote, urlsplit
from urllib.request import urlopen

from packaging.requirements import Requirement
from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename

from neural_forge.distribution.runtime import RuntimeErrorDetail, _regular, verify_pack

_SOURCE = Path(__file__).resolve().parents[2]


def _hash_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _uv(*command: str, env: dict[str, str]) -> str:
    return subprocess.run(["uv", *command], cwd=_SOURCE, env=env, check=True, capture_output=True, text=True).stdout


def _select_wheels(env: dict[str, str]) -> list[tuple[str, str, str]]:
    """Resolve the already locked CPU closure to one compatible wheel per package."""
    requirements = _uv(
        "export", "--locked", "--no-default-groups", "--group", "cpu",
        "--no-emit-project", "--no-header", "--no-annotate", env=env,
    )
    lock = tomllib.loads((_SOURCE / "uv.lock").read_text(encoding="utf-8"))
    tags = {tag: rank for rank, tag in enumerate(sys_tags())}
    selected = []
    logical = requirements.replace("\\\n", "").splitlines()
    for text in logical:
        if not text.strip():
            continue
        text, *declared_hashes = text.strip().split("--hash=sha256:")
        requirement = Requirement(text.rstrip())
        if requirement.marker is not None and not requirement.marker.evaluate():
            continue
        pinned = {checksum.strip() for checksum in declared_hashes}
        offers: list[tuple[int, str, str, str]] = []
        for entry in lock["package"]:
            if entry["name"] != requirement.name or not requirement.specifier.contains(entry["version"]):
                continue
            for wheel in entry.get("wheels", []):
                url, checksum = wheel["url"], wheel["hash"].removeprefix("sha256:")
                parsed = urlsplit(url)
                if parsed.scheme != "https" or checksum not in pinned:
                    continue
                filename = unquote(parsed.path.rsplit("/", 1)[-1])
                _, _, _, wheel_tags = parse_wheel_filename(filename)
                ranks = [tags[tag] for tag in wheel_tags if tag in tags]
                if ranks:
                    offers.append((min(ranks), filename, url, checksum))
        if not offers:
            raise RuntimeError(f"No compatible locked wheel could be selected for {requirement.name}")
        _, filename, url, checksum = min(offers)
        selected.append((filename, url, checksum))
    if len(set(selected)) != len(selected):
        raise RuntimeError("The CPU lock exported duplicate wheel selections")
    return selected


def _download(cache: Path, item: tuple[str, str, str]) -> Path:
    filename, url, checksum = item
    destination = cache / filename
    if destination.is_file() and _hash_file(destination) == checksum:
        return destination
    with NamedTemporaryFile(mode="wb", dir=cache, prefix=".wheel-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            with urlopen(url, timeout=35) as remote:
                shutil.copyfileobj(remote, stream, 1 << 20)
            stream.close()
            if _hash_file(temporary) != checksum:
                raise RuntimeError(f"Wheel download checksum failed for {filename}")
            os.replace(temporary, destination)
            return destination
        finally:
            temporary.unlink(missing_ok=True)


def _base_files(base: Path):
    _regular(base, directory=True)
    for directory, children, files in os.walk(base):
        children[:] = [child for child in children if child != "__pycache__"]
        for child in children:
            _regular(Path(directory) / child, directory=True)
        for name in files:
            if not name.endswith((".pyc", ".pyo")):
                source = Path(directory) / name
                _regular(source)
                yield source


def build_pack(base: Path, target: Path, cache: Path) -> dict:
    if target.exists():
        raise RuntimeError("Choose an unused pack output directory")
    base, target, cache = base.resolve(), target.absolute(), cache.resolve()
    interpreter = base / "python.exe"
    _regular(interpreter)
    metadata = subprocess.run(
        [str(interpreter), "-I", "-c",
         "import json,platform,struct; print(json.dumps([platform.system(), platform.machine(), "
         "platform.python_version(), struct.calcsize('P')*8]))"],
        check=True, capture_output=True, text=True,
    )
    system, arch, version, bits = json.loads(metadata.stdout)
    if system != "Windows" or arch.upper() not in {"AMD64", "X86_64"} or bits != 64 or not version.startswith("3.11."):
        raise RuntimeError("Supply an approved Windows x64 CPython 3.11 base directory")
    cache.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.setdefault("UV_CACHE_DIR", str(_SOURCE / ".uv-cache"))
    wheels = _select_wheels(env)
    torch = next(parse_wheel_filename(name)[1] for name, _, _ in wheels if name.startswith("torch-"))
    with ThreadPoolExecutor(max_workers=6) as worker:
        downloaded = list(worker.map(lambda item: _download(cache, item), wheels))
    target.mkdir(parents=True)
    output_wheels = target / "wheelhouse"
    output_wheels.mkdir()
    subprocess.run(
        ["uv", "build", "--offline", "--wheel", "--python", str(interpreter), "--out-dir", str(output_wheels),
         "--no-create-gitignore"], cwd=_SOURCE, env=env, check=True,
    )
    files: dict[str, str] = {}
    for source in downloaded:
        shutil.copy2(source, output_wheels / source.name)
    for wheel in sorted(output_wheels.glob("*.whl")):
        files[f"wheelhouse/{wheel.name}"] = _hash_file(wheel)
    for source in _base_files(base):
        relative = source.relative_to(base)
        destination = target / "base" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        files[f"base/{relative.as_posix()}"] = _hash_file(destination)
    project = tomllib.loads((_SOURCE / "pyproject.toml").read_text(encoding="utf-8"))
    manifest = {
        "schema": 1, "os": "Windows", "arch": "AMD64", "device": "cpu", "engine_abi": "nfir-1.0",
        "app_version": project["project"]["version"], "python_version": version, "torch_version": str(torch),
        "wheel_lock_digest": _hash_file(_SOURCE / "uv.lock"), "files": files,
    }
    manifest_file = target / "manifest.json"
    manifest_file.write_bytes(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n")
    digest = _hash_file(manifest_file)
    pack = verify_pack(target, digest)
    return {"manifest_sha256": digest, "bytes": pack.bytes, "files": len(pack.files),
            "wheel_count": len(downloaded) + 1, "python_version": version, "device": "cpu"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="An approved installed CPython 3.11 directory")
    parser.add_argument("--out", type=Path, required=True, help="An unused target directory")
    parser.add_argument("--wheel-cache", type=Path, default=_SOURCE / ".uv-cache" / "desktop-wheels")
    args = parser.parse_args()
    try:
        result = build_pack(args.base, args.out, args.wheel_cache)
    except (OSError, RuntimeError, RuntimeErrorDetail, subprocess.SubprocessError) as error:
        parser.exit(2, f"Could not build the runtime pack ({getattr(error, 'code', type(error).__name__)}).\n")
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
