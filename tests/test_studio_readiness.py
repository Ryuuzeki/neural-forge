from collections import namedtuple
from pathlib import Path

import httpx
import pytest

from neural_forge import load_graph, validate
from neural_forge.diagnostics import NFError
from neural_forge.studio import create_app
from neural_forge.studio.readiness import Readiness
from neural_forge.studio.runs import RunSupervisor

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
ORIGIN = "http://127.0.0.1:8765"


@pytest.fixture
def anyio_backend():
    return "asyncio"


async def authenticated(client):
    response = await client.get("/api/v1/session")
    return {"Origin": ORIGIN, "X-Session-Token": response.json()["token"], "X-Request-ID": "readiness-test"}


@pytest.mark.anyio
async def test_local_capabilities_and_actual_cpu_readiness(tmp_path):
    web_root = tmp_path / "web"
    web_root.mkdir()
    (web_root / "index.html").write_text("<title>Readiness fixture</title>")
    state = tmp_path / "private workspace"
    runs = RunSupervisor()
    app = create_app(port=8765, web_root=web_root, examples_root=EXAMPLES, draft_root=tmp_path / "drafts",
                     product_root=state, runs=runs)
    try:
        async with httpx.AsyncClient(
            base_url=ORIGIN, transport=httpx.ASGITransport(app=app), timeout=25,
        ) as client:
            assert (await client.get("/api/v1/capabilities")).status_code == 401
            headers = await authenticated(client)
            before = (await client.get("/api/v1/capabilities", headers=headers)).json()
            feature = {item["feature_id"]: item for item in before["features"]}
            assert before["readiness"] is None
            assert feature["training.cpu"]["available"] is None
            assert feature["datasets.csv"]["reason_code"] == "STATE_UNAVAILABLE"
            assert feature["updates.signed"]["reason_code"] == "RELEASE_TRUST_NOT_CONFIGURED"
            bad = await client.post("/api/v1/readiness", json={"check_cuda": "false"}, headers=headers)
            assert bad.status_code == 422
            foreign = await client.post("/api/v1/readiness", json={"check_cuda": False},
                                        headers=headers | {"Origin": "https://other.example"})
            assert foreign.status_code == 403
            ran = await client.post("/api/v1/readiness", json={"check_cuda": False}, headers=headers)
            assert ran.status_code == 200
            report = ran.json()
            checks = {item["id"]: item for item in report["checks"]}
            assert report["status"] == "READY_CPU"
            assert checks["cpu_forward_backward"]["code"] == "CPU_PROBE_OK"
            assert checks["cuda_forward_backward"]["status"] == "SKIP"
            assert "private workspace" not in ran.text
            after = (await client.get("/api/v1/capabilities", headers=headers)).json()
            assert after["readiness"] == report
            assert next(item for item in after["features"] if item["feature_id"] == "training.cpu")["available"]
    finally:
        runs.close()


def test_probe_leases_and_preserves_training_admission(tmp_path):
    runs = RunSupervisor()
    state = Readiness(tmp_path, runs, drafts=True, datasets=False)
    try:
        assert runs.acquire_probe()
        assert not runs.request_shutdown(cancel_active=False)
        assert not runs.acquire_probe()
        with pytest.raises(NFError) as error:
            state.check(check_cuda=False)
        assert error.value.code == "E500_READINESS_BUSY"
        graph = validate(load_graph(EXAMPLES / "xor.nfir.json")).require_valid()
        with pytest.raises(NFError) as error:
            runs.start(graph, "xor", epochs=1, idempotency_key="probe-busy")
        assert error.value.code == "E500_RUN_BUSY"
        runs.release_probe()
        assert not runs.admission_busy()
    finally:
        runs.close()


def test_low_disk_and_explicit_cuda_report_separate_checks(tmp_path, monkeypatch):
    usage = namedtuple("usage", "free")
    monkeypatch.setattr("neural_forge.studio.readiness.shutil.disk_usage", lambda _: usage(1))
    monkeypatch.setattr("neural_forge.studio.readiness._probe",
                        lambda check_cuda: ("CPU_PROBE_OK", "CUDA_UNAVAILABLE" if check_cuda else "CUDA_NOT_REQUESTED"))
    service = Readiness(tmp_path, None, drafts=True, datasets=True)
    report = service.check(check_cuda=True)
    checks = {item["id"]: item for item in report["checks"]}
    assert report["status"] == "REPAIR_REQUIRED" and report["recommended_device"] is None
    assert checks["disk_reserve"]["code"] == "DISK_RESERVE_LOW"
    assert checks["cpu_forward_backward"]["status"] == "PASS"
    assert checks["cuda_forward_backward"]["code"] == "CUDA_UNAVAILABLE"
