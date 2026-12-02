"""Local runtime discovery and smoke checks for the doctor command."""

import os
import platform

from neural_forge.diagnostics import NFError, ValidationReport


def doctor(*, require_cuda: bool) -> dict[str, object]:
    cuda: dict[str, object] = {
        "build": None,
        "available": False,
        "device_count": 0,
        "devices": [],
        "smoke": "not_run",
    }
    report: dict[str, object] = {
        "python": platform.python_version(),
        "platform": {
            "system": platform.system(),
            "machine": platform.machine(),
            "logical_cpu_count": os.cpu_count(),
        },
        "torch": None,
        "cpu": {"smoke": "not_run"},
        "cuda": cuda,
    }
    try:
        import torch
    except (ImportError, OSError) as exc:
        error = NFError(
            "E500_TORCH_UNAVAILABLE",
            "PyTorch could not be loaded",
            hint="Install the locked CPU or CUDA dependency group.",
            cause_type=type(exc).__name__,
        )
        return report | ValidationReport((error,)).to_dict()

    report["torch"] = str(torch.__version__)
    diagnostics: list[NFError] = []

    def check_tensor(device: str) -> None:
        expected = 2.0
        value = torch.ones(1, dtype=torch.float32, device=device).add(1).item()
        if value != expected:
            raise RuntimeError("Unexpected smoke-test result")

    def check_device(device: str) -> str:
        try:
            check_tensor(device)
        except (RuntimeError, OSError) as exc:
            diagnostics.append(NFError(
                "E500_DEVICE_SMOKE", f"Tensor smoke test failed on {device}",
                actual=device, cause_type=type(exc).__name__,
                hint="Check the installed PyTorch build and the device driver.",
            ))
            return "fail"
        return "pass"

    report["cpu"] = {"smoke": check_device("cpu")}
    cuda["build"] = torch.version.cuda
    try:
        cuda["available"] = torch.cuda.is_available()
        if cuda["available"]:
            devices = [
                torch.cuda.get_device_properties(index)
                for index in range(torch.cuda.device_count())
            ]
            cuda["device_count"] = len(devices)
            cuda["devices"] = [
                {"index": index, "name": device.name, "memory_bytes": device.total_memory}
                for index, device in enumerate(devices)
            ]
            cuda["smoke"] = check_device("cuda:0")
        elif require_cuda:
            diagnostics.append(NFError(
                "E500_CUDA_UNAVAILABLE", "CUDA is unavailable to PyTorch",
                hint="Use the locked CUDA build on a Windows host with a compatible NVIDIA driver.",
            ))
    except (RuntimeError, OSError) as exc:
        cuda["smoke"] = "fail"
        diagnostics.append(NFError(
            "E500_CUDA_DISCOVERY", "PyTorch could not inspect CUDA devices",
            cause_type=type(exc).__name__, hint="Check the NVIDIA driver and PyTorch CUDA build.",
        ))
    return report | ValidationReport(tuple(diagnostics)).to_dict()
