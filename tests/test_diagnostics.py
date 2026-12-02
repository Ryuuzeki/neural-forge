import io
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import pytest

from neural_forge.diagnostics import NFError, RunEventWriter, ValidationReport


def test_diagnostic_preserves_context_with_a_stable_wire_format():
    diagnostic = NFError(
        "E300_SHAPE_MISMATCH",
        "Add requires identical shapes",
        node_id="merge",
        port="b",
        json_path="/edges/3",
        expected=[None, 128],
        actual=[None, 64],
        hint="Change the branch output width or use Concat",
        cause_type="ValueError",
        run_id="example-run",
    )
    diagnostic.add_note("Unrelated local context")
    assert ValidationReport((diagnostic,)).to_dict() == {
        "ok": False,
        "diagnostics": [{
            "code": "E300_SHAPE_MISMATCH",
            "severity": "error",
            "node_id": "merge",
            "port": "b",
            "json_path": "/edges/3",
            "expected": [None, 128],
            "actual": [None, 64],
            "message": "Add requires identical shapes",
            "hint": "Change the branch output width or use Concat",
            "cause_type": "ValueError",
            "run_id": "example-run",
        }],
    }


def test_warning_is_reported_without_failing_validation():
    warning = NFError("W100_EXAMPLE", "Example warning", severity="warning")
    assert ValidationReport((warning,)).to_dict() == {
        "ok": True,
        "diagnostics": [{
            "code": "W100_EXAMPLE", "severity": "warning", "message": "Example warning"
        }],
    }


def test_jsonl_sequence_is_monotonic_and_a_rejected_payload_does_not_advance_it():
    stream = io.StringIO()
    writer = RunEventWriter(stream, "test-run")
    assert writer.write("run.started", phase="training") == 1
    with pytest.raises(ValueError):
        writer.write("batch.completed", phase="training", payload={"loss": float("nan")})

    with ThreadPoolExecutor(max_workers=4) as pool:
        sequences = list(pool.map(
            lambda step: writer.write("batch.completed", phase="training", payload={"step": step}),
            range(12),
        ))

    events = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert sorted(sequences) == list(range(2, 14))
    assert [event["seq"] for event in events] == list(range(1, 14))
    assert {event["run_id"] for event in events} == {"test-run"}
    assert all(datetime.fromisoformat(event["timestamp"]).utcoffset() == timedelta(0) for event in events)
    assert events[0]["payload"] == {}
    assert sorted(event["payload"]["step"] for event in events[1:]) == list(range(12))


def test_partial_event_write_requires_a_new_stream():
    class ShortStream(io.StringIO):
        def write(self, record: str) -> int:
            return super().write(record[:5])

    writer = RunEventWriter(ShortStream(), "test-run")
    with pytest.raises(OSError, match="Incomplete run event write"):
        writer.write("run.started", phase="training")
    with pytest.raises(RuntimeError, match="previously failed"):
        writer.write("run.started", phase="training")
