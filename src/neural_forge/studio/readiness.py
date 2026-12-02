"""Local device probes and capability snapshots for Studio."""

import json
import shutil
import sys
from copy import deepcopy
from importlib.metadata import PackageNotFoundError, version
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryFile
from threading import Lock
from typing import TYPE_CHECKING

from neural_forge.diagnostics import NFError
from neural_forge.distribution.runtime import RuntimeErrorDetail, RuntimeManager

if TYPE_CHECKING:
    from .runs import RunSupervisor

_GRAPH = {
    "schema_version": "1.0", "name": "Runtime readiness",
    "nodes": [
        {"id": "x", "type": "Input", "attrs": {"shape": [None, 2]}},
        {"id": "layer", "type": "Linear", "attrs": {"out_features": 1}},
        {"id": "y", "type": "Output", "attrs": {}},
    ],
    "edges": [
        {"from": {"node": "x", "port": "out"}, "to": {"node": "layer", "port": "in"}},
        {"from": {"node": "layer", "port": "out"}, "to": {"node": "y", "port": "in"}},
    ],
}
_DISK_RESERVE = 512 << 20
_TIMEOUT = 18


def _check(device: str) -> None:
    import torch

    from neural_forge import compile_graph, parse_graph, validate

    graph = validate(parse_graph(json.dumps(_GRAPH))).require_valid()
    compiled = compile_graph(graph, device=device, seed=12)
    inputs = torch.tensor([[1.0, 2.0], [-1.0, 0.5]], dtype=torch.float32, device=device, requires_grad=True)
    output = compiled.model(inputs)
    output.square().mean().backward()
    if (tuple(output.shape) != (2, 1) or output.dtype != torch.float32
            or compiled.parameter_count != 3 or inputs.grad is None
            or not torch.isfinite(output).all().item() or not torch.isfinite(inputs.grad).all().item()
            or any(parameter.grad is None or not torch.isfinite(parameter.grad).all().item()
                   for parameter in compiled.model.parameters())):
        raise RuntimeError("The runtime probe returned unexpected tensors")


def _worker(connection, check_cuda: bool) -> None:
    cpu = "CPU_PROBE_FAILED"
    cuda = "CUDA_NOT_REQUESTED" if not check_cuda else "CUDA_PROBE_FAILED"
    try:
        import torch

        torch.set_num_threads(1)
        _check("cpu")
        cpu = "CPU_PROBE_OK"
        if check_cuda:
            if torch.cuda.is_available():
                _check("cuda:0")
                cuda = "CUDA_PROBE_OK"
            else:
                cuda = "CUDA_UNAVAILABLE"
    except Exception:
        # Never send a traceback, device identifier, or executable path.
        pass
    finally:
        try:
            connection.send((cpu, cuda))
        finally:
            connection.close()


def _probe(check_cuda: bool) -> tuple[str, str]:
    context = get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_worker, args=(sender, check_cuda), daemon=True)
    absent = "CUDA_NOT_REQUESTED" if not check_cuda else "PROBE_UNAVAILABLE"
    try:
        process.start()
        sender.close()
        if not receiver.poll(_TIMEOUT):
            return "PROBE_TIMEOUT", "PROBE_TIMEOUT" if check_cuda else absent
        return receiver.recv()
    except (OSError, EOFError, RuntimeError):
        return "PROBE_UNAVAILABLE", absent
    finally:
        receiver.close()
        sender.close()
        if process.pid is not None:
            process.join(timeout=1)
            if process.is_alive():
                process.terminate()
                process.join(timeout=2)
            if not process.is_alive():
                process.close()


def _installed_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _manifest() -> tuple[str, str | None, str, str]:
    prefix = Path(sys.prefix)
    candidate = prefix.parent
    # A normal development venv has no runtime-manager directory structure.
    if prefix.name != "venv" or candidate.parent.name != "runtimes":
        return "development", None, "SKIP", "DEVELOPMENT_RUNTIME"
    manager = RuntimeManager(candidate.parent.parent)
    try:
        record = manager.active_record()
        if record["runtime_id"] != candidate.name or manager.active_python().resolve() != Path(sys.executable).resolve():
            raise RuntimeErrorDetail("E600_RUNTIME_ACTIVE", "The running interpreter does not match the active runtime")
        return "managed_cpu", record["runtime_id"], "PASS", "RUNTIME_MANIFEST_VERIFIED"
    except (RuntimeErrorDetail, OSError):
        return "managed_cpu", None, "FAIL", "RUNTIME_MANIFEST_INVALID"


def _item(name: str, state: str, code: str) -> dict[str, str]:
    return {"id": name, "status": state, "code": code}


class Readiness:
    def __init__(self, root: Path | None, runs: "RunSupervisor | None", *, drafts: bool, datasets: bool):
        self._root = root
        self._runs = runs
        self._drafts = drafts
        self._datasets = datasets
        self._lock = Lock()
        self._latest: dict | None = None
        self._profile, self._runtime_id, self._manifest_status, self._manifest_code = _manifest()

    def last_report(self) -> dict | None:
        return deepcopy(self._latest)

    def capabilities(self) -> dict[str, object]:
        report = self.last_report()
        if self._runs is None:
            training = False, "WORKER_UNAVAILABLE", "Open Studio with the local worker enabled."
        elif self._runs.admission_busy():
            training = False, "RESOURCE_BUSY", "Wait for the current local operation to finish."
        elif report is None:
            training = None, "PROBE_REQUIRED", "Run the local runtime check to verify CPU readiness."
        elif report["status"] != "READY_CPU":
            training = False, "RUNTIME_UNAVAILABLE", "Review the failed readiness checks."
        else:
            training = True, None, None
        features = []

        def record(feature_id, available, reason=None, remediation=None):
            features.append({"feature_id": feature_id, "available": available, "reason_code": reason,
                             "remediation": remediation, "runtime_id": self._runtime_id})

        record("graph.validate", True)
        record("graph.export_python", True)
        record("projects.drafts", self._drafts, None if self._drafts else "STATE_UNAVAILABLE")
        record("datasets.csv", self._datasets, None if self._datasets else "STATE_UNAVAILABLE")
        record("training.cpu", *training)
        if self._datasets:
            record("training.csv", *training)
        else:
            record("training.csv", False, "STATE_UNAVAILABLE", "Open Studio with the local dataset catalog.")
        record("training.cuda", False, "DEVICE_NOT_SUPPORTED", "This Studio worker runs on CPU.")
        record("help.offline", True)
        record("updates.signed", False, "RELEASE_TRUST_NOT_CONFIGURED", "A trusted release channel is pending.")
        return {"runtime_profile": self._profile, "features": features, "readiness": report}

    def check(self, *, check_cuda: bool) -> dict:
        if not self._lock.acquire(blocking=False):
            raise NFError("E500_READINESS_BUSY", "A local readiness check is already running")
        leased = False
        try:
            if self._runs is not None:
                leased = self._runs.acquire_probe()
                if not leased:
                    raise NFError("E500_READINESS_BUSY", "Wait for active local training before checking the runtime")
            checks = [_item("runtime_manifest", self._manifest_status, self._manifest_code)]
            workspace, disk = self._state_checks()
            checks.extend([workspace, disk, _item("loopback", "PASS", "LOOPBACK_SESSION_READY")])
            cpu, cuda = _probe(check_cuda)
            checks.append(_item("cpu_forward_backward", "PASS" if cpu == "CPU_PROBE_OK" else "FAIL", cpu))
            checks.append(_item("cuda_forward_backward", "SKIP" if not check_cuda else
                                ("PASS" if cuda == "CUDA_PROBE_OK" else "FAIL"), cuda))
            if self._manifest_status == "FAIL" or workspace["status"] == "FAIL" or disk["status"] == "FAIL":
                state = "REPAIR_REQUIRED"
            else:
                state = "READY_CPU" if cpu == "CPU_PROBE_OK" else "NOT_READY"
            result = {
                "status": state, "app_version": _installed_version("neural-forge"),
                "runtime_version": _installed_version("torch"), "runtime_profile": self._profile,
                "checks": checks, "recommended_device": "cpu" if state == "READY_CPU" else None,
            }
            self._latest = result
            return deepcopy(result)
        finally:
            if leased:
                self._runs.release_probe()
            self._lock.release()

    def _state_checks(self):
        if self._root is None:
            return (_item("workspace_write", "SKIP", "WORKSPACE_UNAVAILABLE"),
                    _item("disk_reserve", "SKIP", "WORKSPACE_UNAVAILABLE"))
        try:
            self._root.mkdir(parents=True, exist_ok=True)
            with TemporaryFile(dir=self._root) as scratch:
                scratch.write(b"ready")
                scratch.flush()
            writable = _item("workspace_write", "PASS", "WORKSPACE_WRITABLE")
        except OSError:
            writable = _item("workspace_write", "FAIL", "WORKSPACE_UNAVAILABLE")
        try:
            free = shutil.disk_usage(self._root).free
            reserve = (_item("disk_reserve", "PASS", "DISK_RESERVE_OK") if free >= _DISK_RESERVE
                       else _item("disk_reserve", "FAIL", "DISK_RESERVE_LOW"))
        except OSError:
            reserve = _item("disk_reserve", "SKIP", "WORKSPACE_UNAVAILABLE")
        return writable, reserve
