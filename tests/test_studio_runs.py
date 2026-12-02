import json
import time
from uuid import UUID

import pytest

from neural_forge import parse_graph, validate
from neural_forge.diagnostics import NFError
from neural_forge.studio.runs import RunSupervisor


def candidate(dataset: str, *, name: str = "Synthetic model"):
    input_width = 2 if dataset == "xor" else 1
    layers = [
        ("input", "Input", {"shape": [None, input_width]}),
        *([("hidden", "Linear", {"out_features": 8}), ("activation", "Tanh", {})] if dataset == "xor" else []),
        ("dense", "Linear", {"out_features": 1}),
        ("output", "Output", {}),
    ]
    graph = parse_graph(json.dumps({
        "schema_version": "1.0", "name": name,
        "nodes": [{"id": node_id, "type": kind, "attrs": attrs} for node_id, kind, attrs in layers],
        "edges": [
            {"from": {"node": left[0], "port": "out"}, "to": {"node": right[0], "port": "in"}}
            for left, right in zip(layers, layers[1:])
        ],
    }))
    return validate(graph).require_valid()


@pytest.fixture
def supervisor():
    manager = RunSupervisor(event_limit=16)
    try:
        yield manager
    finally:
        manager.close()


def await_run(supervisor, run_id, predicate, *, timeout=60):
    deadline = time.monotonic() + timeout
    state = supervisor.get(run_id)
    while not predicate(state) and time.monotonic() < deadline:
        time.sleep(0.02)
        state = supervisor.get(run_id)
    assert predicate(state), (state["status"], state["error"], state["latest_epoch"])
    return state


def terminal(state):
    return state["status"] in ("COMPLETED", "FAILED", "CANCELLED")


def test_real_xor_run_retains_metrics_and_bounded_monotonic_replay(supervisor):
    graph = candidate("xor")
    started = supervisor.start(graph, "xor", idempotency_key="xor-first")
    run_id = started["run_id"]
    assert str(UUID(run_id)) == run_id
    assert started["status"] == "QUEUED"
    assert started["graph_digest"] == graph.graph.graph_digest
    assert started["config"]["device"] == "cpu"
    assert started["config"]["epochs"] == 500

    started["config"]["epochs"] = 900
    started["events"][0]["payload"]["external"] = True
    replay = supervisor.start(graph, "xor", idempotency_key="xor-first", epochs=500)
    assert replay["run_id"] == run_id
    assert replay["config"]["epochs"] == 500
    assert replay["events"][0]["payload"] == {}
    with pytest.raises(NFError) as caught:
        supervisor.start(graph, "xor", idempotency_key="xor-first", epochs=1)
    assert caught.value.code == "E200_RUN_IDEMPOTENCY_CONFLICT"
    with pytest.raises(NFError) as caught:
        supervisor.start(candidate("xor", name="Renamed"), "xor", idempotency_key="xor-first")
    assert caught.value.code == "E200_RUN_IDEMPOTENCY_CONFLICT"

    completed = await_run(supervisor, run_id, terminal)
    assert completed["status"] == "COMPLETED", completed["error"]
    assert completed["result"]["metric_split"] == "training_fixture"
    assert completed["result"]["epochs_completed"] == 500
    assert completed["result"]["metrics"]["accuracy"] == 1.0
    assert completed["result"]["metrics"]["sample_count"] == 4
    assert completed["latest_epoch"]["epoch"] == 500
    assert completed["latest_epoch"]["train"]["loss"] < 0.01
    assert len(completed["events"]) == 16
    assert completed["first_event_seq"] > 1
    assert [event["seq"] for event in completed["events"]] == list(
        range(completed["first_event_seq"], completed["last_event_seq"] + 1)
    )
    assert completed["events"][-1]["type"] == "run.completed"
    assert supervisor.cancel(run_id) == completed
    assert supervisor.start(graph, "xor", idempotency_key="xor-first") == completed


def test_real_regression_run_reports_held_out_metrics(supervisor):
    started = supervisor.start(candidate("regression"), "regression", idempotency_key="regression-first")
    completed = await_run(supervisor, started["run_id"], terminal)
    assert completed["status"] == "COMPLETED", completed["error"]
    assert completed["result"]["metric_split"] == "test"
    assert completed["result"]["metrics"]["loss"] < 0.01
    assert completed["latest_epoch"]["validation"]["loss"] < 0.01


def test_active_run_can_cancel_then_release_exclusive_worker(supervisor):
    graph = candidate("xor")
    started = supervisor.start(graph, "xor", idempotency_key="cancelled-first", epochs=1000)
    with pytest.raises(NFError) as caught:
        supervisor.start(graph, "xor", idempotency_key="other", epochs=2)
    assert caught.value.code == "E500_RUN_BUSY"
    assert caught.value.run_id == started["run_id"]

    run_id = started["run_id"]
    progressing = await_run(supervisor, run_id, lambda run: run["latest_epoch"] is not None or terminal(run))
    assert progressing["status"] == "RUNNING"
    cancelled = supervisor.cancel(run_id)
    assert cancelled["status"] in ("CANCELLING", "CANCELLED")
    end = await_run(supervisor, run_id, terminal)
    assert end["status"] == "CANCELLED", end["error"]
    assert end["result"]["epochs_completed"] < 1000
    assert end["result"]["metrics"] is None
    assert end["events"][-1]["type"] == "run.cancelled"
    assert supervisor.cancel(run_id) == end

    next_run = supervisor.start(graph, "xor", idempotency_key="other", epochs=2)
    next_end = await_run(supervisor, next_run["run_id"], terminal)
    assert next_end["status"] == "COMPLETED", next_end["error"]
    assert next_end["result"]["epochs_completed"] == 2


def test_unexpected_spawned_worker_exit_becomes_a_failed_run(supervisor):
    started = supervisor.start(candidate("xor"), "xor", idempotency_key="exited")
    with supervisor._lock:
        process = supervisor._active.process
        process.terminate()
    failed = await_run(supervisor, started["run_id"], terminal)
    assert failed["status"] == "FAILED"
    assert failed["error"]["code"] == "E500_RUN_WORKER_EXIT"
    assert failed["events"][-1]["type"] == "run.failed"


@pytest.mark.parametrize(("dataset", "epochs", "key", "code"), [
    ("mnist", 1, "valid", "E100_RUN_REQUEST"),
    ("xor", True, "valid", "E100_RUN_REQUEST"),
    ("xor", 1001, "valid", "E100_RUN_REQUEST"),
    ("xor", 1, "invalid.key", "E100_RUN_REQUEST"),
    ("regression", 1, "valid", "E300_RUN_SHAPE"),
])
def test_run_request_fails_before_spawning(supervisor, dataset, epochs, key, code):
    with pytest.raises(NFError) as caught:
        supervisor.start(candidate("xor"), dataset, epochs=epochs, idempotency_key=key)
    assert caught.value.code == code


def test_missing_runs_and_closed_supervisor_return_diagnostics(supervisor):
    for operation in (supervisor.get, supervisor.cancel):
        with pytest.raises(NFError) as caught:
            operation("unknown-run")
        assert caught.value.code == "E600_RUN_NOT_FOUND"
    with pytest.raises(NFError) as caught:
        supervisor.start(None, "xor", idempotency_key="invalid-graph")
    assert caught.value.code == "E100_RUN_REQUEST"
    supervisor.close()
    with pytest.raises(NFError) as caught:
        supervisor.start(candidate("xor"), "xor", idempotency_key="too-late")
    assert caught.value.code == "E500_RUN_CLOSED"
