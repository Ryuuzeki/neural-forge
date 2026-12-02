"""JSONL event emission for a run's single writer."""

import json
from collections.abc import Mapping
from datetime import datetime, timezone
from threading import Lock
from typing import TextIO


class RunEventWriter:
    """Write events to a fresh caller-owned text stream, starting at sequence 1.

    Callers supply public metrics and identifiers suitable for a shared log.
    One writer owns a run stream while it is active.
    """

    def __init__(self, stream: TextIO, run_id: str) -> None:
        self._stream = stream
        self._run_id = run_id
        self._sequence = 0
        self._failed = False
        self._lock = Lock()

    def write(
        self, event: str, *, phase: str, payload: Mapping[str, object] | None = None
    ) -> int:
        with self._lock:
            if self._failed:
                raise RuntimeError("The run event stream previously failed")
            sequence = self._sequence + 1
            record = {
                "event": event,
                "run_id": self._run_id,
                "seq": sequence,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "phase": phase,
                "payload": dict(payload) if payload is not None else {},
            }
            line = json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n"
            try:
                if self._stream.write(line) != len(line):
                    raise OSError("Incomplete run event write")
                self._stream.flush()
            except (OSError, ValueError):
                self._failed = True
                raise
            self._sequence = sequence
            return sequence
