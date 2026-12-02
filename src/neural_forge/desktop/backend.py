"""Run Studio on a reserved loopback socket under a private parent pipe."""

import hmac
import json
import os
import re
import socket
import threading
from pathlib import Path
from typing import TextIO

from uvicorn import Config, Server

from neural_forge.diagnostics import NFError
from neural_forge.studio import create_app
from neural_forge.studio.runs import RunSupervisor

PROTOCOL = 1
_NONCE = re.compile(r"[a-f0-9]{64}")
_MAX_LINE = 1024


def _read_message(stream: TextIO) -> dict | None:
    line = stream.readline(_MAX_LINE + 1)
    if not line or len(line) > _MAX_LINE or not line.endswith("\n"):
        return None
    try:
        message = json.loads(line)
    except ValueError:
        return {}
    return message if isinstance(message, dict) else {}


def serve_desktop(assets: Path, examples: Path, state_root: Path, control: TextIO, reply: TextIO) -> int:
    start = _read_message(control) or {}
    nonce = start.get("nonce")
    if (set(start) != {"type", "protocol", "nonce"} or start.get("type") != "start"
            or type(start.get("protocol")) is not int or start["protocol"] != PROTOCOL
            or not isinstance(nonce, str) or not _NONCE.fullmatch(nonce)):
        raise NFError("E500_DESKTOP_HANDSHAKE", "Desktop runtime did not receive a valid startup handshake")
    if (not all(path.is_absolute() for path in (assets, examples, state_root))
            or not (assets / "index.html").is_file() or not examples.is_dir()):
        raise NFError("E600_DESKTOP_FILES", "Desktop runtime requires an assembled Studio bundle and examples")

    send_lock = threading.Lock()

    def send(kind: str, **data) -> None:
        with send_lock:
            reply.write(json.dumps({"type": kind, "nonce": nonce, **data}, separators=(",", ":")) + "\n")
            reply.flush()

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        # Exclusive binding on Windows prevents another same-host socket from taking over this port.
        if os.name == "nt":
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        listener.bind(("127.0.0.1", 0))
        listener.listen(socket.SOMAXCONN)
        port = listener.getsockname()[1]
        research = state_root / "research"
        runs = RunSupervisor(dataset_root=research)
        app = create_app(port=port, web_root=assets, examples_root=examples, draft_root=state_root / "drafts",
                         research_root=research, runs=runs, product_root=state_root / "product")

        class DesktopServer(Server):
            async def startup(self, sockets=None):
                await super().startup(sockets=sockets)
                if self.started and not self.should_exit:
                    send("ready", protocol=PROTOCOL, port=port, pid=os.getpid())

        server = DesktopServer(Config(app, host="127.0.0.1", port=port, proxy_headers=False,
                                      access_log=False, log_config=None, limit_concurrency=32,
                                      timeout_graceful_shutdown=20))

        def listen() -> None:
            try:
                while (request := _read_message(control)) is not None:
                    key = request.get("nonce")
                    if not isinstance(key, str) or not _NONCE.fullmatch(key) or not hmac.compare_digest(key, nonce):
                        send("invalid")
                        continue
                    cancel = request.get("cancel_active")
                    if (set(request) != {"type", "nonce", "cancel_active"}
                            or request.get("type") != "stop" or type(cancel) is not bool):
                        send("invalid")
                        continue
                    if not runs.request_shutdown(cancel_active=cancel):
                        send("busy")
                        continue
                    send("stopping")
                    return
            except (OSError, UnicodeError):
                pass
            finally:
                # A disappearing owner must not leave its backend or worker live.
                runs.request_shutdown(cancel_active=True)
                server.should_exit = True

        threading.Thread(target=listen, name="desktop-control", daemon=True).start()
        server.run(sockets=[listener])
    return 0 if server.started else 3
