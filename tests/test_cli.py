import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from neural_forge.cli import main
from neural_forge.graph import load_graph

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "minimal.nfir.json"


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "neural_forge", *args],
        capture_output=True, text=True, encoding="utf-8", timeout=60,
    )


def test_validate_and_inspect_installed_entry_point():
    validated = _run("validate", str(EXAMPLE), "--json")
    assert validated.returncode == 0, validated.stderr
    assert validated.stderr == ""
    assert json.loads(validated.stdout) == {"scope": "semantic", "ok": True, "diagnostics": []}

    inspected = _run("inspect", str(EXAMPLE), "--json")
    assert inspected.returncode == 0, inspected.stderr
    assert inspected.stderr == ""
    graph = load_graph(EXAMPLE)
    payload = json.loads(inspected.stdout)
    expected_metadata = {
        "name": graph.name,
        "schema_version": "1.0",
        "registry_revision": graph.registry_revision,
        "graph_digest": graph.graph_digest,
        "node_count": 2,
        "edge_count": 1,
    }
    assert {key: payload[key] for key in expected_metadata} == expected_metadata
    assert payload["output"]["shape"] == list(graph.nodes[0].attrs["shape"])
    assert payload["parameter_count"] == 0

    legacy = _run("inspect", str(EXAMPLE), "--json", "--structure-only")
    assert legacy.returncode == 0
    assert json.loads(legacy.stdout) == expected_metadata


def test_parsing_from_python_does_not_load_torch():
    result = subprocess.run(
        [sys.executable, "-c", (
            "import sys; from neural_forge import load_graph; "
            "assert load_graph(sys.argv[1]).graph_digest; assert 'torch' not in sys.modules"
        ), str(EXAMPLE)],
        capture_output=True, text=True, encoding="utf-8", timeout=60,
    )
    assert result.returncode == 0, result.stderr


def test_compile_uses_validated_graph_and_torch(capsys):
    example = EXAMPLE.with_name("mlp.nfir.json")
    assert main(["compile", str(example), "--device", "cpu", "--seed", "42", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["parameter_count"] == 101_770 and payload["device"] == "cpu"
    assert payload["graph_digest"] == load_graph(example).graph_digest


def test_invalid_and_missing_input_are_machine_readable(tmp_path, capsys):
    invalid = tmp_path / "invalid.json"
    invalid.write_text("{", encoding="utf-8")
    assert main(["validate", str(invalid), "--json"]) == 2
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["ok"] is False
    assert payload["scope"] == "semantic"
    assert payload["diagnostics"][0]["code"].startswith("E100_")
    assert captured.err == ""

    missing = tmp_path / "private-customer-path.json"
    assert main(["inspect", str(missing), "--json"]) == 4
    captured = capsys.readouterr()
    assert json.loads(captured.out)["diagnostics"][0]["code"] == "E600_GRAPH_READ"
    assert str(missing) not in captured.out
    assert captured.err == ""


def test_human_output_and_local_debugging(tmp_path, capsys):
    assert main(["validate", str(EXAMPLE)]) == 0
    assert "NFIR graph is valid" in capsys.readouterr().out
    assert main(["inspect", str(EXAMPLE)]) == 0
    assert json.loads(capsys.readouterr().out)["node_count"] == 2
    missing = str(tmp_path / "missing.json")
    assert main(["validate", missing]) == 4
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("E600_GRAPH_READ:")
    assert missing not in captured.err
    assert main(["validate", missing, "--json", "--debug"]) == 4
    captured = capsys.readouterr()
    assert json.loads(captured.out)["ok"] is False
    assert "Traceback" in captured.err


def test_doctor_passes_cpu_smoke_and_fails_explicit_cuda_requirement(monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert main(["doctor", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["cpu"]["smoke"] == "pass"
    assert payload["cuda"]["available"] is False
    assert payload["cuda"]["smoke"] == "not_run"

    assert main(["doctor", "--json", "--require-cuda"]) == 3
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert payload["diagnostics"][0]["code"] == "E500_CUDA_UNAVAILABLE"


def test_doctor_handles_missing_torch(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "torch", None)
    assert main(["doctor", "--json"]) == 3
    payload = json.loads(capsys.readouterr().out)
    assert payload["torch"] is None
    assert payload["diagnostics"][0]["code"] == "E500_TORCH_UNAVAILABLE"


def test_doctor_reports_backend_errors_without_backend_details(monkeypatch, capsys):
    def failed_backend(*args, **kwargs):
        raise RuntimeError("private backend diagnostics")

    monkeypatch.setattr(torch, "ones", failed_backend)
    monkeypatch.setattr(torch.cuda, "is_available", failed_backend)
    assert main(["doctor", "--json"]) == 3
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["cpu"]["smoke"] == payload["cuda"]["smoke"] == "fail"
    assert [item["code"] for item in payload["diagnostics"]] == [
        "E500_DEVICE_SMOKE", "E500_CUDA_DISCOVERY"
    ]
    assert "private backend diagnostics" not in captured.out + captured.err


def test_unexpected_errors_are_redacted_and_return_nonzero(monkeypatch, capsys):
    def failed_loader(_path):
        raise RuntimeError("private value")

    monkeypatch.setattr("neural_forge.cli.load_graph", failed_loader)
    assert main(["validate", str(EXAMPLE), "--json"]) == 70
    captured = capsys.readouterr()
    assert json.loads(captured.out)["diagnostics"][0]["code"] == "E900_INTERNAL"
    assert "private value" not in captured.out + captured.err


@pytest.mark.cuda
def test_doctor_probes_real_cuda():
    if not torch.cuda.is_available():
        pytest.skip("PyTorch has no available CUDA device")
    result = _run("doctor", "--json", "--require-cuda")
    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout)
    assert payload["cuda"]["smoke"] == "pass"
    assert payload["cuda"]["device_count"] >= 1
    assert payload["cuda"]["devices"][0]["memory_bytes"] > 0
