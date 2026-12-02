"""Record inventory evidence for a local, unsigned Windows CPU pack."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import tomllib
import zipfile
from email.parser import BytesHeaderParser
from pathlib import Path, PureWindowsPath
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit

from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version

from neural_forge.distribution.runtime import RuntimeErrorDetail, _regular, verify_pack

_ROOT = Path(__file__).resolve().parents[1]
_MAX_LOCK_BYTES = 8 << 20
_MAX_METADATA_BYTES = 1 << 20
_MAX_NOTICE_BYTES = 4 << 20
_MAX_WHEEL_MEMBERS = 50_000
_TEXT_LIMIT = 400
_SHA256 = re.compile(r"[a-f0-9]{64}")
_NOTICE = re.compile(r"(?:license|licence|copying|notice|copyright|authors)(?:[._-].*)?", re.I)


class InventoryError(ValueError):
    """The available evidence cannot establish the declared inventory."""


def _hash(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _limited_read(path: Path, limit: int) -> bytes:
    _regular(path)
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise InventoryError("Inventory input exceeds the inspection limit")
    return raw


def _json_object(pairs: list[tuple[str, object]]) -> dict:
    value = {}
    for key, item in pairs:
        if key in value:
            raise InventoryError("Inventory input contains a duplicate JSON key")
        value[key] = item
    return value


def _reject_constant(_: str) -> None:
    raise InventoryError("Inventory input contains a non-finite JSON number")


def _lock(repo: Path, relative: str) -> tuple[dict, dict]:
    raw = _limited_read(repo / relative, _MAX_LOCK_BYTES)
    if relative.endswith(".json"):
        value = json.loads(raw, object_pairs_hook=_json_object, parse_constant=_reject_constant)
    else:
        value = tomllib.loads(raw.decode("utf-8"))
    if not isinstance(value, dict):
        raise InventoryError("Lockfile must decode to an object")
    return value, {"path": relative, "sha256": _hash(raw)}


def _pack_members(root: Path) -> set[str]:
    members = set()

    def failed(error: OSError) -> None:
        raise InventoryError("Pack directory could not be fully inspected") from error

    for current, directories, files in os.walk(root, onerror=failed, followlinks=False):
        directory = Path(current)
        for entry in directories:
            _regular(directory / entry, directory=True)
        for entry in files:
            path = directory / entry
            _regular(path)
            members.add(path.relative_to(root).as_posix())
    return members


def _safe_member(path: str) -> bool:
    return (
        bool(path) and len(path) <= 512 and "\\" not in path and ":" not in path
        and all(part and part not in {".", ".."} and not part.endswith((" ", "."))
                and not PureWindowsPath(part).is_reserved()
                for part in path.split("/"))
        and all(character.isprintable() for character in path)
    )


def _zip_read(archive: zipfile.ZipFile, member: zipfile.ZipInfo, limit: int) -> bytes:
    if member.file_size > limit:
        raise InventoryError("Wheel metadata or notice exceeds the inspection limit")
    with archive.open(member) as stream:
        raw = stream.read(limit + 1)
    if len(raw) != member.file_size or len(raw) > limit:
        raise InventoryError("Wheel metadata or notice length differs from its archive record")
    return raw


def _short_text(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    text = " ".join(value.split())
    if len(text) > _TEXT_LIMIT or not all(character.isprintable() for character in text):
        return None
    return text or None


def _metadata(raw: bytes) -> dict:
    headers = BytesHeaderParser().parsebytes(raw)
    identity = {}
    for header in ("Name", "Version"):
        values = headers.get_all(header, [])
        if len(values) != 1 or (value := _short_text(values[0])) is None:
            raise InventoryError("Pack component has missing or ambiguous package metadata")
        identity[header.lower()] = value
    declared_files = headers.get_all("License-File", [])
    if any(not _safe_member(path) for path in declared_files):
        raise InventoryError("Pack component declares an invalid license-file path")
    legacy = headers.get("License")
    return {
        **identity,
        "metadata_version": _short_text(headers.get("Metadata-Version")),
        "license_expression": _short_text(headers.get("License-Expression")),
        "legacy_license": _short_text(legacy),
        "legacy_license_sha256": _hash(legacy.encode("utf-8", errors="replace")) if legacy else None,
        "license_classifiers": [text for raw_text in headers.get_all("Classifier", [])
                                if (text := _short_text(raw_text)) and text.startswith("License ::")],
        "declared_files": declared_files,
    }


def _declared_notices(dist_info: str, metadata: dict, members) -> tuple[set[str], list[str]]:
    modern = Version(metadata["metadata_version"] or "0") >= Version("2.4")
    found = set()
    missing = []
    for name in metadata["declared_files"]:
        current = f"{dist_info}/licenses/{name}"
        legacy = f"{dist_info}/{name}"
        if current in members:
            found.add(current)
        elif not modern and legacy in members:
            found.add(legacy)
        else:
            missing.append(name)
    return found, missing


def _license_fields(metadata: dict, notices: list[dict], missing: list[str]) -> dict:
    observed = any(metadata.get(key) for key in (
        "license_expression", "legacy_license", "legacy_license_sha256", "license_classifiers",
    )) or bool(notices)
    return {
        "review_status": "UNREVIEWED",
        "license_evidence_status": "INCOMPLETE" if missing else "OBSERVED" if observed else "UNKNOWN",
        **metadata,
        "notice_files": notices,
        "missing_declared_files": missing,
    }


def _wheel(root: Path, relative: str, sha256: str) -> dict:
    path = root / relative
    claimed_name, claimed_version, _, _ = parse_wheel_filename(path.name)
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        if len(entries) > _MAX_WHEEL_MEMBERS:
            raise InventoryError("Wheel contains too many members")
        members = {}
        seen = set()
        for entry in entries:
            # ZipInfo.filename may normalize backslashes on Windows before review.
            name = entry.orig_filename.rstrip("/")
            if (not _safe_member(name) or name.casefold() in seen
                    or stat.S_ISLNK(entry.external_attr >> 16)):
                raise InventoryError("Wheel member path is invalid or collides on Windows")
            seen.add(name.casefold())
            if not entry.is_dir():
                members[name] = entry
        candidates = [name for name in members
                      if name.count("/") == 1 and name.endswith(".dist-info/METADATA")]
        if len(candidates) != 1:
            raise InventoryError("Wheel must contain exactly one package METADATA file")
        metadata_name = candidates[0]
        core = _zip_read(archive, members[metadata_name], _MAX_METADATA_BYTES)
        value = _metadata(core)
        if (canonicalize_name(value["name"]) != claimed_name or Version(value["version"]) != claimed_version):
            raise InventoryError("Wheel metadata identity differs from the wheel filename")

        dist_info = metadata_name.rsplit("/", 1)[0]
        declared, missing = _declared_notices(dist_info, value, members)
        candidates = {name for name in members if (
            name.startswith(f"{dist_info}/licenses/") or _NOTICE.fullmatch(name.rsplit("/", 1)[-1])
        )} | declared
        notices = [
            {"path": name, "sha256": _hash(_zip_read(archive, members[name], _MAX_NOTICE_BYTES))}
            for name in sorted(candidates & members.keys())
        ]
        return {
            "path": relative,
            "sha256": sha256,
            "metadata": {"path": metadata_name, "sha256": _hash(core)},
            "native_member_count": sum(name.lower().endswith((".dll", ".pyd", ".exe")) for name in members),
            **_license_fields(value, notices, missing),
        }


def _source_host(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    url = value.removeprefix("registry+")
    parts = urlsplit(url)
    return parts.hostname if parts.scheme == "https" and parts.username is None and parts.password is None else None


def _wheel_locks(lock: dict) -> dict:
    result = {}
    for package in lock["package"]:
        for wheel in package.get("wheels", []):
            key = (canonicalize_name(package["name"]), Version(package["version"]),
                   wheel["hash"].removeprefix("sha256:"))
            result[key] = _source_host(wheel["url"])
    return result


def _base_component(root: Path, relative: str, files: dict[str, str]) -> dict:
    raw = _limited_read(root / relative, _MAX_METADATA_BYTES)
    value = _metadata(raw)
    dist_info = relative.rsplit("/", 1)[0]
    declared, missing = _declared_notices(dist_info, value, files)
    notices = [{"path": path, "sha256": sha} for path, sha in files.items() if
               path in declared or path.startswith(f"{dist_info}/licenses/") or (
                   path.rsplit("/", 1)[0] == dist_info and _NOTICE.fullmatch(path.rsplit("/", 1)[-1])
               )]
    return {
        "path": dist_info, "metadata": {"path": relative, "sha256": _hash(raw)},
        **_license_fields(value, notices, missing),
    }


def _npm(lock: dict) -> list[dict]:
    if lock.get("lockfileVersion") != 3 or not isinstance(lock.get("packages"), dict):
        raise InventoryError("Unsupported npm lockfile schema")
    return [
        {
            "path": path, "name": entry.get("name") or path.rsplit("node_modules/", 1)[-1],
            "version": entry["version"], "registry_host": _source_host(entry.get("resolved")),
            "integrity": entry.get("integrity"), "development_only": bool(entry.get("dev")),
            "declared_license": _short_text(entry.get("license")),
            "license_evidence_status": "LOCKFILE_ONLY" if _short_text(entry.get("license")) else "UNKNOWN",
            "review_status": "UNREVIEWED",
        }
        for path, entry in sorted(lock["packages"].items()) if path
    ]


def _cargo(lock: dict) -> list[dict]:
    if lock.get("version") != 4 or not isinstance(lock.get("package"), list):
        raise InventoryError("Unsupported Cargo lockfile schema")
    result = []
    for package in lock["package"]:
        if "source" not in package:
            continue
        checksum = package.get("checksum")
        if package["source"].startswith("registry+") and (
            not isinstance(checksum, str) or not _SHA256.fullmatch(checksum)
        ):
            raise InventoryError("Registry crate is missing its locked SHA-256")
        result.append({
            "name": package["name"], "version": package["version"],
            "registry_host": _source_host(package["source"]), "sha256": checksum,
            "license_evidence_status": "UNKNOWN", "review_status": "UNREVIEWED",
        })
    return result


def build_inventory(repo: Path, pack_root: Path, manifest_sha256: str) -> dict:
    pack = verify_pack(pack_root, manifest_sha256)
    files = dict(sorted(pack.files.items()))
    if _pack_members(pack.root) != set(files) | {"manifest.json"}:
        raise InventoryError("Pack contents differ from the declared file inventory")
    uv, uv_evidence = _lock(repo, "uv.lock")
    if uv_evidence["sha256"] != pack.wheel_lock_digest:
        raise InventoryError("uv.lock differs from the lockfile pinned by this pack")
    npm, npm_evidence = _lock(repo, "studio/package-lock.json")
    cargo, cargo_evidence = _lock(repo, "apps/desktop/src-tauri/Cargo.lock")
    locked = _wheel_locks(uv)
    wheels = []
    for path, sha in files.items():
        if not path.startswith("wheelhouse/"):
            continue
        item = _wheel(pack.root, path, sha)
        name, version = canonicalize_name(item["name"]), Version(item["version"])
        if name == "neural-forge":
            item["origin"] = "LOCAL_APPLICATION_WHEEL"
            item["review_status"] = "BLOCKED_APPLICATION_TERMS"
        else:
            key = (name, version, sha)
            if key not in locked:
                raise InventoryError("Runtime wheel does not match a hash in the pinned uv.lock")
            item["origin"] = "UV_LOCK"
            item["registry_host"] = locked[key]
        wheels.append(item)

    base_notices = [{"path": path, "sha256": sha} for path, sha in files.items()
                    if path.startswith("base/") and _NOTICE.fullmatch(path.rsplit("/", 1)[-1])]
    base_metadata = [_base_component(pack.root, path, files) for path in files
                     if path.startswith("base/") and path.endswith(".dist-info/METADATA")]
    base_wheels = [_wheel(pack.root, path, sha) for path, sha in files.items()
                  if path.startswith("base/") and path.endswith(".whl")]
    npm_packages = _npm(npm)
    cargo_packages = _cargo(cargo)
    return {
        "schema_version": 1,
        "scope": "INTERNAL_CANDIDATE",
        "release_status": "BLOCKED",
        "reviewed_component_count": 0,
        "blockers": [
            "APPLICATION_TERMS_UNAPPROVED", "THIRD_PARTY_REVIEW_PENDING", "SIGNED_INSTALLER_UNAVAILABLE",
            "FINAL_DISTRIBUTION_INVENTORY_PENDING",
        ],
        "inputs": [uv_evidence, npm_evidence, cargo_evidence],
        "cpu_pack": {
            "manifest_sha256": pack.pack_digest, "app_version": pack.app_version, "bytes": pack.bytes,
            "file_count": len(files), "files": files, "wheel_count": len(wheels), "wheels": wheels,
            "base": {
                "name": "CPython and bundled components", "version": pack.python_version,
                "review_status": "UNREVIEWED", "notice_files": base_notices,
                "installed_metadata": base_metadata, "bundled_wheels": base_wheels,
                "native_files": [path for path in files if path.startswith("base/")
                                 and path.lower().endswith((".dll", ".pyd", ".exe"))],
            },
        },
        "lockfile_candidates": {
            "scope": "POTENTIAL_BUILD_INPUTS",
            "npm_count": len(npm_packages), "npm": npm_packages,
            "cargo_count": len(cargo_packages), "cargo": cargo_packages,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    try:
        result = build_inventory(_ROOT, args.pack, args.manifest_sha256)
        output = args.out.resolve()
        reserved = [(_ROOT / item["path"]).resolve() for item in result["inputs"]]
        if output.suffix.lower() != ".json" or output.is_relative_to(args.pack.resolve()) or output in reserved:
            raise InventoryError("Choose a separate JSON evidence output outside the pack and lockfiles")
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=output.parent,
                                    prefix=".inventory-", delete=False) as stream:
                temporary = Path(stream.name)
                json.dump(result, stream, indent=2, ensure_ascii=True, allow_nan=False)
                stream.write("\n")
            os.replace(temporary, output)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, RuntimeErrorDetail, zipfile.BadZipFile) as error:
        detail = str(error) if isinstance(error, (InventoryError, RuntimeErrorDetail)) else "Invalid or unreadable inputs"
        parser.exit(2, f"Could not build release inventory ({getattr(error, 'code', type(error).__name__)}): {detail}\n")
    print(json.dumps({
        "status": result["release_status"], "pack_files": result["cpu_pack"]["file_count"],
        "pack_wheels": result["cpu_pack"]["wheel_count"],
        "npm_candidates": result["lockfile_candidates"]["npm_count"],
        "cargo_candidates": result["lockfile_candidates"]["cargo_count"],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
