"""Development launcher for the same Studio backend used by the desktop host."""

import json
import os
import secrets
import subprocess
import sys
import threading
import time
from contextlib import ExitStack
from pathlib import Path
from queue import Empty, Full, Queue
from urllib.request import ProxyHandler, build_opener

from neural_forge.diagnostics import NFError

_PROTOCOL = 1


class DesktopHost:
    def __init__(self, python: Path, assets: Path, examples: Path, state_root: Path, *, timeout: float = 15):
        self.python = python.resolve()
        self.assets = assets.resolve()
        self.examples = examples.resolve()
        self.state_root = state_root.resolve()
        self.timeout = timeout
        self._messages: Queue[str | None] = Queue(maxsize=16)

    def __enter__(self):
        if os.name != "nt":
            raise NFError("E500_DESKTOP_PLATFORM", "Desktop preview requires Windows x64")
        from ._windows import DesktopMutex, WindowsJob

        self._resources = ExitStack()
        try:
            mutex = DesktopMutex(self.state_root)
            self._resources.callback(mutex.close)
            job = WindowsJob()
            self._job = job
            self._resources.callback(job.close)
            env = {key: value for key, value in os.environ.items() if key.upper() not in {
                "PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV",
            }}
            self.child = subprocess.Popen(
                [str(self.python), "-I", "-u", "-m", "neural_forge", "desktop-backend",
                 "--assets", str(self.assets), "--examples", str(self.examples), "--state-root", str(self.state_root)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                text=True, encoding="utf-8", env=env, cwd=self.assets.parent,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            self._resources.callback(self._cleanup_child)
            job.attach(int(self.child._handle))
            self._nonce = secrets.token_hex(32)
            self._reader = threading.Thread(target=self._read_replies, name="preview-replies", daemon=True)
            self._reader.start()
            self._send("start", protocol=_PROTOCOL)
            ready = self._receive(self.timeout)
            pid, port = ready.get("pid"), ready.get("port")
            if (ready.get("type") != "ready" or ready.get("protocol") != _PROTOCOL
                    or type(pid) is not int or pid <= 0 or type(port) is not int or not 1 <= port <= 65535):
                raise NFError("E500_DESKTOP_HANDSHAKE", "Desktop runtime returned an incompatible readiness reply")
            # Windows venv launchers may spawn real Python before the redirector
            # is assigned. Contain the verified backend PID before exposing UI.
            job.attach_pid(pid)
            self.port = port
            self.pid = pid
            self.url = f"http://127.0.0.1:{port}"
            opener = build_opener(ProxyHandler({}))
            with opener.open(self.url + "/api/v1/health", timeout=4) as response:
                self.health = json.loads(response.read(4096))
            if self.health.get("ok") is not True or not isinstance(self.health.get("registry_revision"), str):
                raise NFError("E500_DESKTOP_HANDSHAKE", "Desktop runtime could not prove service readiness")
        except NFError:
            self._resources.close()
            raise
        except (OSError, ValueError) as error:
            self._resources.close()
            raise NFError("E500_DESKTOP_START", "Desktop runtime could not be started or contained",
                          cause_type=type(error).__name__) from error
        except BaseException:
            self._resources.close()
            raise
        return self

    def _read_replies(self) -> None:
        try:
            while line := self.child.stdout.readline(2049):
                self._messages.put_nowait(line)
        except (OSError, ValueError, Full):
            return
        finally:
            try:
                self._messages.put_nowait(None)
            except Full:
                pass

    def _send(self, kind: str, **fields) -> None:
        try:
            self.child.stdin.write(json.dumps({"type": kind, "nonce": self._nonce, **fields}) + "\n")
            self.child.stdin.flush()
        except (OSError, ValueError) as error:
            raise NFError("E500_DESKTOP_EXIT", "Desktop runtime closed its control pipe") from error

    def _receive(self, timeout: float) -> dict:
        try:
            message = self._messages.get(timeout=timeout)
        except Empty as error:
            raise NFError("E500_DESKTOP_TIMEOUT", "Desktop runtime readiness or shutdown reply timed out") from error
        if message is None:
            raise NFError("E500_DESKTOP_EXIT", "Desktop runtime exited before completing its reply")
        try:
            data = json.loads(message)
        except ValueError as error:
            raise NFError("E500_DESKTOP_HANDSHAKE", "Desktop runtime returned invalid control data") from error
        if not isinstance(data, dict) or data.get("nonce") != self._nonce:
            raise NFError("E500_DESKTOP_HANDSHAKE", "Desktop runtime reply did not match the owner nonce")
        return data

    def stop(self, *, cancel_active: bool = False) -> bool:
        if self.child.poll() is not None:
            return True
        self._send("stop", cancel_active=cancel_active)
        kind = self._receive(5).get("type")
        if kind == "busy":
            return False
        if kind != "stopping":
            raise NFError("E500_DESKTOP_EXIT", "Desktop runtime rejected the shutdown message")
        try:
            if self.child.wait(timeout=30):
                raise NFError("E500_DESKTOP_EXIT", "Desktop runtime exited with a failure")
        except subprocess.TimeoutExpired as error:
            raise NFError("E500_DESKTOP_TIMEOUT", "Desktop runtime did not exit after shutdown") from error
        return True

    def _cleanup_child(self) -> None:
        self.child.stdin.close()
        try:
            self.child.wait(timeout=6)
        except subprocess.TimeoutExpired:
            self._job.close()
            if self.child.poll() is None:
                self.child.kill()
            self.child.wait(timeout=5)
        reader = getattr(self, "_reader", None)
        if reader is not None:
            reader.join(timeout=1)
        if reader is None or not reader.is_alive():
            self.child.stdout.close()

    def __exit__(self, *_exception) -> None:
        self._resources.close()


def _edge_path() -> Path:
    for name in ("ProgramFiles(x86)", "ProgramFiles"):
        root = os.environ.get(name)
        if root:
            candidate = Path(root) / "Microsoft" / "Edge" / "Application" / "msedge.exe"
            if candidate.is_file():
                return candidate
    raise NFError("E600_DESKTOP_EDGE", "Microsoft Edge is needed for the development preview window")


def preview(*, state_root: Path | None, python: Path | None, smoke: bool) -> dict[str, object]:
    if os.name != "nt":
        raise NFError("E500_DESKTOP_PLATFORM", "Desktop preview requires Windows x64")
    root = Path.cwd()
    if state_root is None:
        local = os.environ.get("LOCALAPPDATA")
        if not local:
            raise NFError("E600_DESKTOP_FILES", "Windows LocalAppData is unavailable")
        state_root = Path(local) / "NeuralForge" / "preview" / "state"
    edge = None if smoke else _edge_path()
    with DesktopHost(python or Path(sys.executable), root / "studio" / "dist", root / "examples", state_root) as host:
        result = {"ok": True, "port": host.port, "health": host.health, "preview": "windows"}
        if edge is not None:
            profile = state_root.resolve().parent / "edge-profile"
            window = subprocess.Popen([
                str(edge), f"--app={host.url}", f"--user-data-dir={profile}", "--no-first-run", "--disable-background-mode",
            ])
            window.wait()
        if not host.stop():
            print("A training run is still active. The preview will exit when it completes.", file=sys.stderr)
            while not host.stop():
                time.sleep(1)
        result["shutdown"] = "graceful"
        return result
