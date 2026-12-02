import json
import os
import signal
import subprocess
import sys
from io import StringIO
from pathlib import Path
from queue import Queue
from threading import Thread

import httpx
import pytest

from neural_forge.desktop.backend import serve_desktop
from neural_forge.desktop.preview import DesktopHost
from neural_forge.diagnostics import NFError

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
WINDOWS = pytest.mark.skipif(os.name != "nt", reason="Windows process-containment fixture")


@pytest.fixture
def web_assets(tmp_path):
    root = tmp_path / "web"
    root.mkdir()
    (root / "index.html").write_text("<title>Desktop fixture</title>", encoding="utf-8")
    return root


def test_desktop_rejects_invalid_bootstrap_before_creating_state(tmp_path):
    state = tmp_path / "state"
    control = StringIO('{"type":"start","protocol":1,"nonce":"untrusted"}\n')
    with pytest.raises(NFError) as error:
        serve_desktop(tmp_path, EXAMPLES, state, control, StringIO())
    assert error.value.code == "E500_DESKTOP_HANDSHAKE"
    assert not state.exists()


@WINDOWS
def test_desktop_binds_distinct_loopback_and_blocks_second_instance(tmp_path, web_assets):
    state = tmp_path / "Data with Unicode α" / "state"
    with DesktopHost(Path(sys.executable), web_assets, EXAMPLES, state) as host:
        assert host.health["ok"]
        with httpx.Client(base_url=host.url, trust_env=False, timeout=3) as client:
            assert client.get("/").text == "<title>Desktop fixture</title>"
            assert client.get("/api/v1/health", headers={"Host": "other.example"}).status_code == 403
            assert client.get("/api/v1/health", headers={"Origin": "https://other.example"}).status_code == 403
        with pytest.raises(NFError) as error:
            with DesktopHost(Path(sys.executable), web_assets, EXAMPLES, state):
                pytest.fail("a second host opened the same state")
        assert error.value.code == "E500_DESKTOP_INSTANCE"
        with DesktopHost(Path(sys.executable), web_assets, EXAMPLES, tmp_path / "independent") as other:
            assert other.port != host.port
            assert other.stop()
        assert host.stop()
        assert host.child.returncode == 0


@WINDOWS
def test_desktop_leaves_training_running_until_explicit_cancel(tmp_path, web_assets):
    with DesktopHost(Path(sys.executable), web_assets, EXAMPLES, tmp_path / "state") as host:
        with httpx.Client(base_url=host.url, trust_env=False, timeout=5) as client:
            session = client.get("/api/v1/session").json()
            headers = {
                "Origin": host.url, "X-Session-Token": session["token"], "X-Request-ID": "desktop-test",
                "Idempotency-Key": "desktop-test",
            }
            candidate = {"graph": json.loads((EXAMPLES / "xor.nfir.json").read_text()),
                         "revision": 0, "registry_revision": session["registry_revision"]}
            checked = client.post("/api/v1/graphs/validate", json=candidate, headers=headers).json()
            run = client.post("/api/v1/runs", json=candidate | {
                "graph_digest": checked["graph_digest"], "dataset": "xor", "epochs": 1000,
            }, headers=headers)
            assert run.status_code == 202
            assert host.stop() is False
            assert client.get("/api/v1/health").json()["ok"]
            assert host.stop(cancel_active=True)


@WINDOWS
def test_windows_job_closes_backend_after_owner_termination(tmp_path, web_assets):
    script = """
from pathlib import Path
import json, os, sys, time
from neural_forge.desktop.preview import DesktopHost
with DesktopHost(Path(sys.executable), *(Path(value) for value in sys.argv[1:])) as host:
    print(json.dumps({"owner": os.getpid(), "backend": host.pid, "url": host.url}), flush=True)
    time.sleep(45)
"""
    process = subprocess.Popen(
        [sys.executable, "-I", "-u", "-c", script, str(web_assets), str(EXAMPLES), str(tmp_path / "state")],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, creationflags=subprocess.CREATE_NO_WINDOW,
    )
    messages = Queue()
    Thread(target=lambda: messages.put(process.stdout.readline()), daemon=True).start()
    owner = None
    try:
        reply = messages.get(timeout=25)
        assert reply, process.stderr.readline()
        description = json.loads(reply)
        owner = description["owner"]
        with httpx.Client(base_url=description["url"], trust_env=False, timeout=3) as client:
            assert client.get("/api/v1/health").status_code == 200
            os.kill(owner, signal.SIGTERM)
            owner = None
            process.wait(timeout=10)
            with pytest.raises(httpx.TransportError):
                client.get("/api/v1/health")
    finally:
        if owner is not None:
            os.kill(owner, signal.SIGTERM)
        if process.poll() is None:
            process.kill()
        process.communicate(timeout=10)
