"""Structured errors and reports shared by core modules and client adapters."""

from dataclasses import dataclass
from typing import Literal

from .events import RunEventWriter

__all__ = ["NFError", "RunEventWriter", "ValidationReport"]

Severity = Literal["error", "warning", "info"]


class NFError(Exception):
    """A domain diagnostic with stable codes and optional context."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        severity: Severity = "error",
        node_id: str | None = None,
        port: str | None = None,
        json_path: str | None = None,
        expected: object = None,
        actual: object = None,
        hint: str | None = None,
        cause_type: str | None = None,
        run_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.severity = severity
        self.message = message
        self.node_id = node_id
        self.port = port
        self.json_path = json_path
        self.expected = expected
        self.actual = actual
        self.hint = hint
        self.cause_type = cause_type
        self.run_id = run_id

    def to_dict(self) -> dict[str, object]:
        fields = {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "node_id": self.node_id,
            "port": self.port,
            "json_path": self.json_path,
            "expected": self.expected,
            "actual": self.actual,
            "hint": self.hint,
            "cause_type": self.cause_type,
            "run_id": self.run_id,
        }
        return {key: value for key, value in fields.items() if value is not None}


@dataclass(frozen=True, slots=True)
class ValidationReport:
    """The diagnostics from a completed validation pass."""

    diagnostics: tuple[NFError, ...] = ()

    @property
    def ok(self) -> bool:
        return all(diagnostic.severity != "error" for diagnostic in self.diagnostics)

    def to_dict(self) -> dict[str, object]:
        return {
            "ok": self.ok,
            "diagnostics": [diagnostic.to_dict() for diagnostic in self.diagnostics],
        }
