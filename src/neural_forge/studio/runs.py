"""Supervise a single isolated local training run for Studio."""

from collections import deque
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
from multiprocessing import get_context
from multiprocessing.connection import Connection, wait
from multiprocessing.process import BaseProcess
from multiprocessing.synchronize import Event as ProcessEvent
import re
from pathlib import Path
from threading import Lock, Thread
from uuid import uuid4

from neural_forge.diagnostics import NFError
from neural_forge.datasets.catalog import canonical
from neural_forge.datasets.training import PreparedData, load_training_data, training_config
from neural_forge.graph import ValidatedGraph, parse_graph, validate
from neural_forge.graph.model import Endpoint

_IDEMPOTENCY_KEY = re.compile(r"[A-Za-z0-9_-]{1,128}")
_FIXTURES = {
    "xor": (2, {"task": "binary", "optimizer": "adam", "learning_rate": 0.05, "epochs": 500, "batch_size": 4}),
    "regression": (1, {"task": "regression", "optimizer": "sgd", "learning_rate": 0.05, "epochs": 200, "batch_size": 32}),
}
_TERMINAL = {"COMPLETED", "FAILED", "CANCELLED"}


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _worker(
    graph_text: str, config: dict, cancelled: ProcessEvent, channel: Connection,
    dataset_root: Path | None = None,
) -> None:
    """Train on a frozen synthetic or locally managed dataset in a child interpreter."""
    try:
        if cancelled.is_set():
            channel.send(("CANCELLED", {
                "epochs_completed": 0, "batches_completed": 0, "metrics": None, "metric_split": None,
            }))
            return

        import torch

        from neural_forge.runtime.compiler import compile_graph
        from neural_forge.training import TrainConfig, evaluate, regression_dataset, train, xor_dataset

        torch.set_num_threads(1)
        validated = validate(parse_graph(graph_text)).require_valid()
        compiled = compile_graph(validated, device="cpu", seed=config["seed"])
        dtype = compiled.model.input_spec.dtype
        training = TrainConfig(**{key: config[key] for key in (
            "task", "optimizer", "learning_rate", "epochs", "batch_size", "seed",
        )})
        if config["dataset"] == "xor":
            dataset = xor_dataset(dtype=dtype)
        elif config["dataset"] == "regression":
            dataset = regression_dataset(seed=training.seed, dtype=dtype)
        else:
            reference = PreparedData(config["version_id"], config["split_id"], config["transform_id"])
            dataset = load_training_data(dataset_root, reference, dtype=dtype, cancelled=cancelled.is_set)
            if dataset is None:
                channel.send(("CANCELLED", {
                    "epochs_completed": 0, "batches_completed": 0, "metrics": None, "metric_split": None,
                }))
                return

        channel.send(("run.started", {}))

        def on_epoch(record):
            channel.send(("epoch.completed", asdict(record)))

        trained = train(compiled, dataset, training, on_epoch=on_epoch, is_cancelled=cancelled.is_set)
        metrics = None
        metric_split = None
        status = "CANCELLED" if cancelled.is_set() else trained.status
        if status == "COMPLETED":
            if config["dataset"] == "xor":
                metrics = asdict(evaluate(compiled, dataset.train, training))
                metric_split = "training_fixture"
            elif trained.test is not None:
                metrics = asdict(trained.test)
                metric_split = "test"
        channel.send((status, {
            "epochs_completed": len(trained.epochs), "batches_completed": trained.batches_completed,
            "metrics": metrics, "metric_split": metric_split,
        }))
    except (EOFError, BrokenPipeError):
        return
    except NFError as error:
        channel.send(("FAILED", error.to_dict()))
    except Exception:
        channel.send(("FAILED", {
            "code": "E900_RUN_WORKER", "message": "Training failed in the isolated worker",
        }))
    finally:
        channel.close()


@dataclass(slots=True)
class _Run:
    run_id: str
    graph_digest: str
    config: dict
    created_at: str
    events: deque
    process: BaseProcess | None
    cancel_requested: ProcessEvent | None
    observer: Thread | None = None
    status: str = "QUEUED"
    sequence: int = 0
    latest_epoch: dict | None = None
    result: dict | None = None
    error: dict | None = None
    forced: bool = False

    def record(self, kind: str, payload: dict) -> None:
        self.sequence += 1
        self.events.append({
            "run_id": self.run_id, "seq": self.sequence, "ts": _timestamp(),
            "type": kind, "payload": payload,
        })

    def snapshot(self) -> dict:
        return deepcopy({
            "run_id": self.run_id, "status": self.status, "graph_digest": self.graph_digest,
            "dataset": self.config["dataset"], "config": self.config, "created_at": self.created_at,
            "first_event_seq": self.events[0]["seq"], "last_event_seq": self.sequence,
            "events": list(self.events), "latest_epoch": self.latest_epoch,
            "result": self.result, "error": self.error,
        })


def _config(graph: ValidatedGraph, dataset: str, epochs: int | None) -> dict:
    if not isinstance(graph, ValidatedGraph):
        raise NFError("E100_RUN_REQUEST", "Training requires a validated NFIR graph")
    if not isinstance(dataset, str) or dataset not in _FIXTURES:
        raise NFError("E100_RUN_REQUEST", "Choose the XOR or synthetic regression fixture")
    if epochs is not None and (type(epochs) is not int or not 1 <= epochs <= 1000):
        raise NFError("E100_RUN_REQUEST", "Epochs must be an integer between 1 and 1000")
    width, defaults = _FIXTURES[dataset]
    node = next(node for node in graph.graph.nodes if node.type == "Input")
    input_shape = graph.port_specs[Endpoint(node.id, "out")].shape
    if input_shape != (None, width) or graph.output.shape != (None, 1):
        raise NFError(
            "E300_RUN_SHAPE", "Input and output shapes must match the selected training fixture",
            expected={"input": [None, width], "output": [None, 1]},
            actual={"input": list(input_shape), "output": list(graph.output.shape)},
            hint="Select a model with the required input features and one output.",
        )
    config = {**defaults, "dataset": dataset, "device": "cpu", "seed": 42}
    if epochs is not None:
        config["epochs"] = epochs
    return config


class RunSupervisor:
    """Track process-local runs and retain a bounded event replay window per run."""

    def __init__(self, *, event_limit: int = 128, dataset_root: Path | None = None) -> None:
        if type(event_limit) is not int or not 1 <= event_limit <= 256:
            raise ValueError("event_limit must be an integer between 1 and 256")
        self._event_limit = event_limit
        self._dataset_root = dataset_root
        self._context = get_context("spawn")
        self._lock = Lock()
        self._runs: dict[str, _Run] = {}
        self._keys: dict[str, tuple[str, str]] = {}
        self._active: _Run | None = None
        self._probe_active = False
        self._closed = False

    def start(
        self, graph: ValidatedGraph, dataset: str, *, idempotency_key: str, epochs: int | None = None,
        prepared: PreparedData | None = None,
    ) -> dict:
        if not isinstance(idempotency_key, str) or not _IDEMPOTENCY_KEY.fullmatch(idempotency_key):
            raise NFError("E100_RUN_REQUEST", "A valid idempotency key is required")
        if dataset == "managed_csv":
            if self._dataset_root is None or prepared is None:
                raise NFError("E100_RUN_REQUEST", "Managed CSV training requires a stored preparation")
            config = training_config(self._dataset_root, graph, prepared, epochs)
        else:
            if prepared is not None:
                raise NFError("E100_RUN_REQUEST", "Synthetic runs do not take a managed dataset preparation")
            config = _config(graph, dataset, epochs)
        graph_text = graph.graph.to_json()
        fingerprint = sha256(canonical([graph_text, config])).hexdigest()
        with self._lock:
            if self._closed:
                raise NFError("E500_RUN_CLOSED", "The training supervisor is closed")
            if idempotency_key in self._keys:
                previous, run_id = self._keys[idempotency_key]
                if fingerprint != previous:
                    raise NFError("E200_RUN_IDEMPOTENCY_CONFLICT", "This idempotency key identifies another request")
                return self._runs[run_id].snapshot()
            if self._active is not None:
                raise NFError("E500_RUN_BUSY", "Another training run is active", run_id=self._active.run_id)
            if self._probe_active:
                raise NFError("E500_RUN_BUSY", "A local runtime check is active")

            run = self._launch(graph.graph.graph_digest, graph_text, config)
            self._runs[run.run_id] = run
            self._keys[idempotency_key] = (fingerprint, run.run_id)
            self._active = run
            return run.snapshot()

    def _launch(self, graph_digest: str, graph_text: str, config: dict) -> _Run:
        receiver, sender = self._context.Pipe(duplex=False)
        cancel_requested = self._context.Event()
        args = (graph_text, config, cancel_requested, sender)
        if config["dataset"] == "managed_csv":
            args = (*args, self._dataset_root)
        process = self._context.Process(target=_worker, args=args, daemon=True)
        run = _Run(str(uuid4()), graph_digest, config, _timestamp(), deque(maxlen=self._event_limit), process, cancel_requested)
        run.record("run.queued", {})
        observer = Thread(target=self._observe, args=(run, process, receiver), daemon=True)
        try:
            process.start()
            run.observer = observer
            observer.start()
        except (OSError, RuntimeError) as error:
            cancel_requested.set()
            receiver.close()
            if process.pid is not None:
                process.join(timeout=5)
                if process.is_alive():
                    process.terminate()
                    process.join()
            process.close()
            raise NFError("E500_RUN_START", "Could not start the isolated training worker") from error
        finally:
            sender.close()
        return run

    def _observe(self, run: _Run, process: BaseProcess, receiver: Connection) -> None:
        completed = None
        try:
            while True:
                # A Windows child can exit during spawn before detaching its pipe handle.
                # Wait for process exit as well as pipe readiness so the slot is reaped.
                ready = wait([receiver, process.sentinel])
                if receiver not in ready and not receiver.poll():
                    break
                kind, payload = receiver.recv()
                if kind in _TERMINAL:
                    completed = (kind, payload)
                    break
                with self._lock:
                    if kind == "run.started" and run.status == "QUEUED":
                        run.status = "RUNNING"
                    if kind == "epoch.completed":
                        run.latest_epoch = payload
                    run.record(kind, payload)
        except (EOFError, OSError):
            pass
        finally:
            receiver.close()
            process.join()
            with self._lock:
                if run.forced:
                    completed = ("CANCELLED", {
                        "epochs_completed": run.latest_epoch["epoch"] if run.latest_epoch else 0,
                        "batches_completed": None, "metrics": None, "metric_split": None, "forced": True,
                    })
                elif completed is None or process.exitcode != 0:
                    completed = ("FAILED", {"code": "E500_RUN_WORKER_EXIT", "message": "Training worker exited before completion"})
                status, payload = completed
                if run.status == "CANCELLING" and status == "COMPLETED":
                    status = "CANCELLED"
                    payload = {**payload, "metrics": None, "metric_split": None}
                run.status = status
                if status == "FAILED":
                    run.error = payload
                else:
                    run.result = payload
                run.record(f"run.{status.lower()}", payload)
                run.process = None
                run.cancel_requested = None
                run.observer = None
                process.close()
                self._active = None

    def _get_run(self, run_id: str) -> _Run:
        run = self._runs.get(run_id)
        if run is None:
            raise NFError("E600_RUN_NOT_FOUND", "Training run was not found")
        return run

    def get(self, run_id: str) -> dict:
        with self._lock:
            return self._get_run(run_id).snapshot()

    @staticmethod
    def _cancel(run: _Run) -> None:
        if run.status in ("QUEUED", "RUNNING"):
            run.status = "CANCELLING"
            run.cancel_requested.set()
            run.record("run.cancelling", {})

    def cancel(self, run_id: str) -> dict:
        with self._lock:
            run = self._get_run(run_id)
            self._cancel(run)
            return run.snapshot()

    def request_shutdown(self, *, cancel_active: bool) -> bool:
        """Atomically stop accepting jobs, leaving active work alone unless permitted."""
        with self._lock:
            if self._probe_active or self._active is not None and not cancel_active:
                return False
            self._closed = True
            if self._active is not None:
                self._cancel(self._active)
            return True

    def admission_busy(self) -> bool:
        with self._lock:
            return self._closed or self._active is not None or self._probe_active

    def acquire_probe(self) -> bool:
        with self._lock:
            if self._closed or self._active is not None or self._probe_active:
                return False
            self._probe_active = True
            return True

    def release_probe(self) -> None:
        with self._lock:
            self._probe_active = False

    def close(self) -> None:
        with self._lock:
            self._closed = True
            run = self._active
            if run is None:
                return
            self._cancel(run)
            observer = run.observer
        observer.join(timeout=15)
        with self._lock:
            if run.process is not None and run.process.is_alive():
                run.forced = True
                run.process.terminate()
        observer.join(timeout=5)
