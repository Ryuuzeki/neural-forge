"""Narrow bindings for Windows desktop-preview process containment."""

import ctypes as C
from ctypes import wintypes as W
from hashlib import sha256
from os.path import normcase
from pathlib import Path

from neural_forge.diagnostics import NFError

_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
_KILL_ON_JOB_CLOSE = 0x2000
_PROCESS_RIGHTS = 0x0001 | 0x0100 | 0x1000  # terminate, set quota, query limited information
_ALREADY_EXISTS = 183


class _BasicLimits(C.Structure):
    _fields_ = [
        ("process_time", C.c_longlong), ("job_time", C.c_longlong), ("flags", W.DWORD),
        ("min_working_set", C.c_size_t), ("max_working_set", C.c_size_t),
        ("active_process_limit", W.DWORD), ("affinity", C.c_size_t),
        ("priority_class", W.DWORD), ("scheduling_class", W.DWORD),
    ]


class _IOCounters(C.Structure):
    _fields_ = [(name, C.c_ulonglong) for name in (
        "read_operations", "write_operations", "other_operations", "read_bytes", "write_bytes", "other_bytes",
    )]


class _ExtendedLimits(C.Structure):
    _fields_ = [
        ("basic", _BasicLimits), ("io", _IOCounters),
        ("process_memory", C.c_size_t), ("job_memory", C.c_size_t),
        ("peak_process_memory", C.c_size_t), ("peak_job_memory", C.c_size_t),
    ]


def _signatures():
    api = C.WinDLL("kernel32", use_last_error=True)
    for name, result, arguments in (
        ("CreateJobObjectW", W.HANDLE, (W.LPVOID, W.LPCWSTR)),
        ("SetInformationJobObject", W.BOOL, (W.HANDLE, C.c_int, W.LPVOID, W.DWORD)),
        ("AssignProcessToJobObject", W.BOOL, (W.HANDLE, W.HANDLE)),
        ("IsProcessInJob", W.BOOL, (W.HANDLE, W.HANDLE, C.POINTER(W.BOOL))),
        ("OpenProcess", W.HANDLE, (W.DWORD, W.BOOL, W.DWORD)),
        ("CreateMutexW", W.HANDLE, (W.LPVOID, W.BOOL, W.LPCWSTR)),
        ("CloseHandle", W.BOOL, (W.HANDLE,)),
    ):
        function = getattr(api, name)
        function.restype = result
        function.argtypes = arguments
    return api


class DesktopMutex:
    def __init__(self, state_root: Path) -> None:
        self._api = _signatures()
        identity = sha256(normcase(str(state_root.resolve())).encode("utf-8")).hexdigest()
        C.set_last_error(0)
        handle = self._api.CreateMutexW(None, False, "Local\\NeuralForgeDesktop." + identity)
        error = C.get_last_error()
        if not handle:
            raise C.WinError(error)
        if error == _ALREADY_EXISTS:
            self._api.CloseHandle(handle)
            raise NFError("E500_DESKTOP_INSTANCE", "A desktop preview already owns this state directory")
        self._handle = handle

    def close(self) -> None:
        if self._handle:
            self._api.CloseHandle(self._handle)
            self._handle = None


class WindowsJob:
    def __init__(self) -> None:
        self._api = _signatures()
        self._handle = self._api.CreateJobObjectW(None, None)
        if not self._handle:
            raise C.WinError(C.get_last_error())
        information = _ExtendedLimits()
        information.basic.flags = _KILL_ON_JOB_CLOSE
        if not self._api.SetInformationJobObject(
            self._handle, _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION, C.byref(information), C.sizeof(information),
        ):
            error = C.get_last_error()
            self.close()
            raise C.WinError(error)

    def attach(self, handle: int) -> None:
        present = W.BOOL()
        if not self._api.IsProcessInJob(handle, self._handle, C.byref(present)):
            raise C.WinError(C.get_last_error())
        if not present.value and not self._api.AssignProcessToJobObject(self._handle, handle):
            raise C.WinError(C.get_last_error())

    def attach_pid(self, pid: int) -> None:
        handle = self._api.OpenProcess(_PROCESS_RIGHTS, False, pid)
        if not handle:
            raise C.WinError(C.get_last_error())
        try:
            self.attach(handle)
        finally:
            self._api.CloseHandle(handle)

    def close(self) -> None:
        if self._handle:
            self._api.CloseHandle(self._handle)
            self._handle = None
