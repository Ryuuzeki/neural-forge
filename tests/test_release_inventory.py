import hashlib
import importlib.util
import json
import zipfile
from pathlib import Path

import pytest

from neural_forge.distribution.runtime import RuntimeErrorDetail

_SOURCE = Path(__file__).resolve().parents[1] / "distribution" / "release_inventory.py"
_SPEC = importlib.util.spec_from_file_location("release_inventory", _SOURCE)
assert _SPEC is not None and _SPEC.loader is not None
inventory = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(inventory)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wheel(destination: Path, name: str, version: str, headers=(), members=None) -> Path:
    escaped_name = name.replace("-", "_")
    path = destination / f"{escaped_name}-{version}-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as archive:
        metadata = "\n".join(["Metadata-Version: 2.4", f"Name: {name}", f"Version: {version}", *headers, "", ""])
        archive.writestr(f"{escaped_name}-{version}.dist-info/METADATA", metadata)
        for member, value in (members or {}).items():
            info = zipfile.ZipInfo(member)
            info.filename = member
            archive.writestr(info, value)
    return path


def write_manifest(repository: Path, pack: Path) -> str:
    value = {
        "schema": 1, "arch": "AMD64", "os": "Windows", "device": "cpu", "engine_abi": "nfir-1.0",
        "app_version": "0.1.0", "torch_version": "2.10.0+cpu", "python_version": "3.11.18",
        "wheel_lock_digest": digest(repository / "uv.lock"),
        "files": {path.relative_to(pack).as_posix(): digest(path) for path in sorted(pack.rglob("*"))
                  if path.is_file() and path != pack / "manifest.json"},
    }
    manifest = pack / "manifest.json"
    manifest.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")
    return digest(manifest)


@pytest.fixture
def inputs(tmp_path):
    repo, pack = tmp_path / "source", tmp_path / "cpu-pack"
    (pack / "base").mkdir(parents=True)
    (pack / "wheelhouse").mkdir()
    (pack / "base" / "python.exe").write_bytes(b"fixture only")
    (pack / "base" / "LICENSE.txt").write_text("fixture notice", encoding="utf-8")
    torch = wheel(pack / "wheelhouse", "torch", "2.10.0+cpu",
                  ["License-Expression: BSD-3-Clause", "License-File: VENDOR.txt"],
                  {"torch-2.10.0+cpu.dist-info/licenses/VENDOR.txt": "fixture notice", "torch/ops.dll": b"dll"})
    wheel(pack / "wheelhouse", "neural-forge", "0.1.0")
    (repo / "studio").mkdir(parents=True)
    (repo / "apps" / "desktop" / "src-tauri").mkdir(parents=True)
    (repo / "uv.lock").write_text(
        f'[[package]]\nname="torch"\nversion="2.10.0+cpu"\n'
        f'wheels=[{{url="https://download.pytorch.org/{torch.name}",hash="sha256:{digest(torch)}"}}]\n',
        encoding="utf-8",
    )
    (repo / "studio" / "package-lock.json").write_text(json.dumps({
        "lockfileVersion": 3, "packages": {
            "": {"name": "fixture", "version": "1.0.0"},
            "node_modules/some-lib": {"version": "2.0.0", "license": "MIT", "dev": True},
        },
    }), encoding="utf-8")
    (repo / "apps" / "desktop" / "src-tauri" / "Cargo.lock").write_text(
        f'version = 4\n[[package]]\nname="tauri"\nversion="2.0.0"\n'
        f'source="registry+https://github.com/rust-lang/crates.io-index"\nchecksum="{"a" * 64}"\n',
        encoding="utf-8",
    )
    return repo, pack, write_manifest(repo, pack)


def test_inventory_keeps_pack_and_lockfile_evidence_distinct(inputs):
    report = inventory.build_inventory(*inputs)
    assert report["reviewed_component_count"] == 0
    assert report["release_status"] == "BLOCKED"
    assert {"APPLICATION_TERMS_UNAPPROVED", "SIGNED_INSTALLER_UNAVAILABLE"} <= set(report["blockers"])
    assert report["cpu_pack"]["file_count"] == len(report["cpu_pack"]["files"]) == 4
    package = {item["name"]: item for item in report["cpu_pack"]["wheels"]}
    assert package["torch"]["registry_host"] == "download.pytorch.org"
    assert package["torch"]["license_expression"] == "BSD-3-Clause"
    assert package["torch"]["native_member_count"] == 1
    assert package["torch"]["notice_files"][0]["path"].endswith("/VENDOR.txt")
    assert package["neural-forge"]["license_evidence_status"] == "UNKNOWN"
    assert package["neural-forge"]["review_status"] == "BLOCKED_APPLICATION_TERMS"
    assert report["lockfile_candidates"]["scope"] == "POTENTIAL_BUILD_INPUTS"
    assert report["lockfile_candidates"]["npm"][0]["license_evidence_status"] == "LOCKFILE_ONLY"
    assert report["lockfile_candidates"]["cargo"][0]["license_evidence_status"] == "UNKNOWN"
    assert report == inventory.build_inventory(*inputs)


def test_corrupt_pack_file_fails_integrity_checks(inputs):
    repo, pack, manifest_pin = inputs
    (pack / "base" / "python.exe").write_bytes(b"tampered file")
    with pytest.raises(RuntimeErrorDetail) as error:
        inventory.build_inventory(repo, pack, manifest_pin)
    assert error.value.code == "E600_PACK_INTEGRITY"


def test_unlisted_file_cannot_enter_evidence(inputs):
    _, pack, _ = inputs
    (pack / "base" / "extra.bin").write_bytes(b"unlisted")
    with pytest.raises(inventory.InventoryError, match="differ from the declared file inventory"):
        inventory.build_inventory(*inputs)


def test_lock_change_and_unpinned_wheel_are_distinct_failures(inputs):
    repo, pack, original_pin = inputs
    lockfile = repo / "uv.lock"
    lockfile.write_text('[[package]]\nname="unrelated"\n', encoding="utf-8")
    with pytest.raises(inventory.InventoryError, match="lockfile pinned"):
        inventory.build_inventory(repo, pack, original_pin)
    new_pin = write_manifest(repo, pack)
    with pytest.raises(inventory.InventoryError, match="does not match a hash"):
        inventory.build_inventory(repo, pack, new_pin)


def test_modern_declaration_with_legacy_notice_is_incomplete(tmp_path):
    subject = wheel(tmp_path, "fixture", "1.0.0", ["License-Expression: MIT", "License-File: NOTICE"],
                    {"fixture-1.0.0.dist-info/NOTICE": "legacy location only"})
    record = inventory._wheel(tmp_path, subject.name, digest(subject))
    assert record["license_evidence_status"] == "INCOMPLETE"
    assert record["missing_declared_files"] == ["NOTICE"]
    assert record["review_status"] == "UNREVIEWED"


@pytest.mark.parametrize("path", ["../outside", "fixture/CON", "fixture\\notice"])
def test_invalid_archive_members_are_rejected(tmp_path, path):
    subject = wheel(tmp_path, "fixture", "1.0.0", members={path: "fixture"})
    with pytest.raises(inventory.InventoryError, match="Wheel member path"):
        inventory._wheel(tmp_path, subject.name, digest(subject))
