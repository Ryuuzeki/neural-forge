import hashlib
import json
import sys
from pathlib import Path

import pytest

from neural_forge.distribution import runtime


def _pin(manifest: Path, data: dict) -> str:
    encoded = json.dumps(data, sort_keys=True).encode("utf-8")
    manifest.write_bytes(encoded)
    return hashlib.sha256(encoded).hexdigest()


@pytest.fixture
def pack(tmp_path):
    folder = tmp_path / "CPU pack"
    contents = {
        "base/python.exe": b"fixture interpreter",
        "base/Lib/site.py": b"fixture library",
        "wheelhouse/neural_forge-0.1.0-py3-none-any.whl": b"fixture application",
        "wheelhouse/torch-2.10.0+cpu-cp311-cp311-win_amd64.whl": b"fixture torch",
    }
    for relative, content in contents.items():
        destination = folder / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
    manifest = {
        "schema": 1, "os": "Windows", "arch": "AMD64", "device": "cpu", "engine_abi": "nfir-1.0",
        "app_version": "0.1.0", "python_version": "3.11.18", "torch_version": "2.10.0+cpu",
        "wheel_lock_digest": "1" * 64,
        "files": {name: hashlib.sha256(content).hexdigest() for name, content in contents.items()},
    }
    return folder, manifest, _pin(folder / "manifest.json", manifest)


def test_manifest_sha256_is_required_before_pack_files_are_opened(pack):
    folder, _, _ = pack
    with pytest.raises(runtime.RuntimeErrorDetail) as error:
        runtime.load_pack(folder, "0" * 64)
    assert error.value.code == "E600_PACK_PIN"


def test_verifier_detects_payload_tampering(pack):
    folder, _, pin = pack
    assert len(runtime.verify_pack(folder, pin).files) == 4
    (folder / "base" / "python.exe").write_bytes(b"tampered")
    with pytest.raises(runtime.RuntimeErrorDetail) as error:
        runtime.verify_pack(folder, pin)
    assert error.value.code == "E600_PACK_INTEGRITY"


@pytest.mark.parametrize(("path", "code"), [
    ("base/../../outside", "E600_PACK_PATH"),
    ("base/CON.txt", "E600_PACK_PATH"),
    ("base/data:alternate", "E600_PACK_PATH"),
    ("base/Windows. ", "E600_PACK_PATH"),
    ("base\\bad", "E600_PACK_PATH"),
    ("wheelhouse/options.txt", "E600_PACK_FORMAT"),
    ("base/PYTHON.EXE", "E600_PACK_PATH"),
])
def test_pack_rejects_unadmitted_windows_paths(pack, path, code):
    folder, manifest, _ = pack
    manifest["files"][path] = "0" * 64
    pin = _pin(folder / "manifest.json", manifest)
    with pytest.raises(runtime.RuntimeErrorDetail) as error:
        runtime.load_pack(folder, pin)
    assert error.value.code == code


def test_duplicate_manifest_keys_are_rejected(pack):
    folder, _, _ = pack
    manifest = folder / "manifest.json"
    encoded = b'{"schema":1,"schema":2}'
    manifest.write_bytes(encoded)
    with pytest.raises(runtime.RuntimeErrorDetail) as error:
        runtime.load_pack(folder, hashlib.sha256(encoded).hexdigest())
    assert error.value.code == "E600_PACK_FORMAT"


def test_pack_rejects_cuda_torch_and_duplicate_package_wheels(pack):
    folder, manifest, _ = pack
    path = "wheelhouse/torch-2.10.0+cu128-cp311-cp311-win_amd64.whl"
    (folder / path).write_bytes(b"fixture")
    manifest["files"][path] = hashlib.sha256(b"fixture").hexdigest()
    pin = _pin(folder / "manifest.json", manifest)
    with pytest.raises(runtime.RuntimeErrorDetail) as error:
        runtime.load_pack(folder, pin)
    assert error.value.code == "E600_PACK_FORMAT"


@pytest.mark.skipif(sys.platform != "win32", reason="runtime lock and provision are Windows specific")
def test_failed_replacement_leaves_activated_runtime_usable(pack, tmp_path, monkeypatch):
    folder, _, pin = pack
    manager = runtime.RuntimeManager(tmp_path / "runtime state")

    def finish(_pack, directory):
        child = directory / "venv/Scripts/python.exe"
        child.parent.mkdir(parents=True)
        child.write_bytes(b"fixture executable")
        return {"device": "cpu", "backward": True}

    monkeypatch.setattr(runtime, "_activate_pack", finish)
    first = manager.provision(folder, expected_manifest_digest=pin)
    assert manager.active_python() == manager.root / "runtimes" / first["runtime_id"] / "venv/Scripts/python.exe"

    def broken(_pack, _candidate):
        raise runtime.RuntimeErrorDetail("E600_RUNTIME_SMOKE", "fixture smoke failed")

    monkeypatch.setattr(runtime, "_activate_pack", broken)
    with pytest.raises(runtime.RuntimeErrorDetail, match="smoke failed"):
        manager.provision(folder, expected_manifest_digest=pin)
    assert manager.active_record() == first
    records = [json.loads(path.read_text()) for path in (manager.root / "runtimes").glob("*/runtime.json")]
    assert {record["health_status"] for record in records} == {"READY", "FAILED"}


@pytest.mark.skipif(sys.platform != "win32", reason="runtime lock and provision are Windows specific")
def test_provision_checks_all_bytes_before_running_approved_base(pack, tmp_path, monkeypatch):
    folder, _, pin = pack
    (folder / "base/Lib/site.py").write_bytes(b"tampered")
    manager = runtime.RuntimeManager(tmp_path / "runtime state")
    monkeypatch.setattr(runtime, "_activate_pack", lambda *_: pytest.fail("Runtime was executed"))
    with pytest.raises(runtime.RuntimeErrorDetail) as error:
        manager.provision(folder, expected_manifest_digest=pin)
    assert error.value.code == "E600_PACK_INTEGRITY"
    assert not (manager.root / "active.json").exists()


def test_commands_use_absolute_interpreters_and_offline_fixed_wheel_requirements(pack, tmp_path, monkeypatch):
    folder, _, pin = pack
    pack = runtime.load_pack(folder, pin)
    commands = []

    def execute(interpreter, args, _cwd, **_options):
        commands.append((interpreter, args))
        if len(commands) == 1:
            found = {"version": "3.11.18", "system": "Windows", "arch": "AMD64", "bits": 64}
        elif len(commands) == 5:
            found = {"device": "cpu", "backward": True, "torch_version": "2.10.0+cpu", "python_version": "3.11.18"}
        else:
            found = {}
        return json.dumps(found).encode("utf-8")

    monkeypatch.setattr(runtime, "_execute", execute)
    result = runtime._activate_pack(pack, tmp_path)
    assert result["backward"] is True
    assert commands[0][0] == tmp_path / "base/python.exe"
    assert commands[2][0] == tmp_path / "venv/Scripts/python.exe"
    args = commands[2][1]
    assert {"--no-index", "--no-deps", "--require-hashes", "--only-binary=:all:"} <= set(args)
    requirements = Path(args[-1]).read_text().splitlines()
    assert len(requirements) == 2
    assert all(line.startswith("file:///") and "--hash=sha256:" in line for line in requirements)
