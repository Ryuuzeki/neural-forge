import asyncio
import io
import json
import threading
from pathlib import Path
from urllib.parse import quote
from zipfile import ZipFile

import httpx
import pytest

from neural_forge.ops import OPERATOR_REGISTRY, REGISTRY_REVISION
from neural_forge.studio import create_app
from neural_forge.studio import _validate_candidate as engine_validation

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
ORIGIN = "http://127.0.0.1:8765"
VALIDATION = "/api/v1/graphs/validate"
pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def studio(tmp_path):
    web_root = tmp_path / "dist"
    web_root.mkdir()
    (web_root / "index.html").write_text("<title>Neural Forge Studio</title>", encoding="utf-8")
    app = create_app(port=8765, web_root=web_root, examples_root=EXAMPLES, draft_root=tmp_path / "drafts",
                     research_root=tmp_path / "research")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=ORIGIN) as client:
        yield client


async def session_headers(client):
    response = await client.get("/api/v1/session")
    cookie = response.headers["set-cookie"]
    assert "HttpOnly" in cookie and "SameSite=strict" in cookie
    assert response.headers["cache-control"] == "no-store"
    return {"Origin": ORIGIN, "X-Session-Token": response.json()["token"], "X-Request-ID": "request-1"}


def candidate(name="mlp"):
    return {"revision": 9, "graph": json.loads((EXAMPLES / f"{name}.nfir.json").read_text()),
            "registry_revision": REGISTRY_REVISION}


async def test_same_origin_shell_registry_and_examples(studio):
    shell = await studio.get("/")
    assert shell.status_code == 200 and "Neural Forge Studio" in shell.text
    assert "frame-ancestors 'none'" in shell.headers["content-security-policy"]
    registry = (await studio.get("/api/v1/registry")).json()
    assert registry["registry_revision"] == REGISTRY_REVISION
    operators = {operator["name"]: operator for operator in registry["operators"]}
    assert set(operators) == set(OPERATOR_REGISTRY)
    assert operators["Concat"]["input_ports_from"]["mode"] == "integer"
    assert operators["Split"]["output_ports_from"]["mode"] == "length"
    assert operators["Add"]["input_ports"] == ["a", "b"]
    assert operators["LazyLinear"]["canonical_name"] == "Linear"
    examples = (await studio.get("/api/v1/examples")).json()["examples"]
    assert {example["id"] for example in examples} == {"minimal", "mlp", "cnn", "residual", "xor", "regression"}
    assert VALIDATION in (await studio.get("/api/v1/openapi.json")).json()["paths"]


async def test_validation_returns_real_shape_and_diagnostics(studio):
    headers = await session_headers(studio)
    result = await studio.post(VALIDATION, json=candidate(), headers=headers)
    assert result.status_code == 200
    report = result.json()
    assert report["ok"] and report["request_id"] == "request-1" and report["revision"] == 9
    assert report["inspection"]["parameter_count"] == 101_770
    assert report["inspection"]["output"]["shape"] == [None, 10]
    assert report["graph_digest"] == report["inspection"]["graph_digest"]

    invalid = candidate("residual")
    invalid["revision"] += 1
    next(node for node in invalid["graph"]["nodes"] if node["id"] == "dense")["attrs"]["out_features"] = 4
    result = await studio.post(VALIDATION, json=invalid, headers=headers)
    assert result.status_code == 200
    report = result.json()
    assert report["revision"] == 10 and not report["ok"] and report["graph_digest"] is None
    assert report["diagnostics"][0]["code"] == "E300_SHAPE_MISMATCH"
    assert report["diagnostics"][0]["node_id"] == "merge"
    assert "inspection" not in report


async def test_host_origin_and_session_rejections(studio):
    assert (await studio.get("/api/v1/session", headers={"Host": "other.example"})).status_code == 403
    assert (await studio.get("/api/v1/session", headers={"Origin": "https://other.example"})).status_code == 403
    assert (await studio.post(VALIDATION, json=candidate())).status_code == 403
    assert (await studio.post(VALIDATION, json=candidate(), headers={"Origin": ORIGIN})).status_code == 401
    headers = await session_headers(studio)
    headers["X-Session-Token"] = "invalid"
    assert (await studio.post(VALIDATION, json=candidate(), headers=headers)).status_code == 401


async def test_strict_envelope_and_registry_revision(studio):
    headers = (await session_headers(studio)) | {"Content-Type": "application/json"}
    duplicate = await studio.post(VALIDATION, content=b'{"revision":1,"revision":2,"graph":{}}', headers=headers)
    assert duplicate.status_code == 422
    assert duplicate.json()["code"] == "E100_DUPLICATE_KEY"
    bad_revision = await studio.post(VALIDATION, json=candidate() | {"revision": True}, headers=headers)
    assert bad_revision.status_code == 422
    stale = await studio.post(VALIDATION, json=candidate() | {"registry_revision": "old"}, headers=headers)
    assert stale.status_code == 409
    assert stale.json()["code"] == "E100_REGISTRY_REVISION"
    wrong_media = await studio.post(VALIDATION, content=b"{}", headers=headers | {"Content-Type": "text/plain"})
    assert wrong_media.status_code == 415


async def test_request_size_uses_actual_stream_length_as_well_as_content_length(studio):
    headers = (await session_headers(studio)) | {"Content-Type": "application/json"}
    big = b" " * (2 << 20)
    declared = await studio.post(VALIDATION, content=big, headers=headers)
    assert declared.status_code == 413

    async def chunks():
        for offset in range(0, len(big), 65536):
            yield big[offset:offset + 65536]

    streamed = await studio.post(VALIDATION, content=chunks(), headers=headers)
    assert streamed.status_code == 413
    assert streamed.json()["code"] == "E100_BODY_TOO_LARGE"


async def test_validation_work_is_bounded(studio, monkeypatch):
    headers = await session_headers(studio)
    barrier = threading.Barrier(3)
    release = threading.Event()

    def wait_for_release(payload, request_id):
        barrier.wait(timeout=5)
        assert release.wait(timeout=5)
        return engine_validation(payload, request_id)

    monkeypatch.setattr("neural_forge.studio._validate_candidate", wait_for_release)
    in_flight = [asyncio.create_task(studio.post(VALIDATION, json=candidate(), headers=headers)) for _ in range(2)]
    try:
        await asyncio.to_thread(barrier.wait, 5)
        busy = await studio.post(VALIDATION, json=candidate(), headers=headers)
        assert busy.status_code == 429
        assert busy.json()["retryable"] is True
    finally:
        release.set()
        responses = await asyncio.gather(*in_flight)
    assert all(response.status_code == 200 for response in responses)


async def test_drafts_round_trip_with_revision_and_fork(studio):
    headers = await session_headers(studio)
    graph = candidate("minimal")["graph"]
    graph["edges"] = []
    payload = {"graph_candidate": graph, "view": {"positions": {"x": {"x": 40, "y": 50}}}}
    created = await studio.post("/api/v1/projects", json=payload, headers=headers)
    assert created.status_code == 201 and created.headers["etag"] == '"1"'
    project_id = created.json()["project_id"]
    route = f"/api/v1/projects/{project_id}/draft"
    loaded = await studio.get(route, headers=headers)
    assert loaded.json()["graph_candidate"] == graph
    assert loaded.json()["view"] == payload["view"]

    graph["name"] = "Renamed draft"
    edited = await studio.put(route, json=payload, headers=headers | {"If-Match": '"1"'})
    assert edited.status_code == 200 and edited.headers["etag"] == '"2"'
    stale = await studio.put(route, json=payload, headers=headers | {"If-Match": '"1"'})
    assert stale.status_code == 412 and stale.json()["code"] == "E600_DRAFT_CONFLICT"
    forked = await studio.post(f"/api/v1/projects/{project_id}/duplicate", json={}, headers=headers)
    assert forked.status_code == 201 and forked.json()["project_id"] != project_id
    assert forked.json()["graph_candidate"]["name"] == "Renamed draft copy"
    projects = (await studio.get("/api/v1/projects", headers=headers)).json()["projects"]
    assert {item["name"] for item in projects} == {"Renamed draft", "Renamed draft copy"}
    assert (await studio.get(route)).status_code == 401
    assert (await studio.put(route, json=payload, headers=headers | {"Origin": "https://other.example"})).status_code == 403


async def test_export_revalidates_and_serves_a_deterministic_standalone_model(studio):
    headers = await session_headers(studio)
    body = candidate("mlp")
    report = (await studio.post(VALIDATION, json=body, headers=headers)).json()
    endpoint = "/api/v1/graphs/export"
    body["graph_digest"] = report["graph_digest"]
    result = await studio.post(endpoint, json=body, headers=headers)
    assert result.status_code == 200 and result.headers["content-type"] == "application/zip"
    assert result.headers["content-disposition"] == 'attachment; filename="neural-forge-model.zip"'
    with ZipFile(io.BytesIO(result.content)) as archive:
        assert set(archive.namelist()) == {"model.py", "manifest.json", "requirements.txt", "README.md"}
        assert b"class NeuralForgeModel" in archive.read("model.py")
    assert (await studio.post(endpoint, json=body, headers=headers)).content == result.content
    stale = await studio.post(endpoint, json=body | {"graph_digest": "0" * 64}, headers=headers)
    assert stale.status_code == 409 and stale.json()["code"] == "E300_GRAPH_STALE"
    body["graph"]["edges"] = []
    invalid = await studio.post(endpoint, json=body, headers=headers)
    assert invalid.status_code == 422 and invalid.json()["details"]


async def test_research_upload_and_preparation_use_session_and_hide_sample_ids(studio):
    route = "/api/v1/datasets/import"
    assert (await studio.get("/api/v1/datasets")).status_code == 401
    headers = await session_headers(studio)
    contents = b"x,y\n1,3\n2,5\n3,7\n4,9\n5,11\n6,13\n"
    metadata = {"name": "Regresi contoh", "task": "regression", "feature_columns": ["x"], "target_column": "y"}
    upload_headers = headers | {"Content-Type": "text/csv", "X-Dataset-Spec": quote(json.dumps(metadata))}
    imported = await studio.post(route, content=contents, headers=upload_headers)
    assert imported.status_code == 201
    dataset = imported.json()
    version = dataset["version_id"]
    assert dataset["sample_count"] == 6 and "samples" not in dataset
    created = await studio.post("/api/v1/splits", json={"version_id": version, "seed": 27}, headers=headers)
    assert created.status_code == 201
    split = created.json()
    assert split["train_count"] + split["val_count"] + split["test_count"] == 6
    assert "train_ids" not in split
    payload = {"version_id": version, "split_id": split["split_id"], "imputation": "mean"}
    fitted = await studio.post("/api/v1/transforms", json=payload, headers=headers)
    assert fitted.status_code == 201 and fitted.json()["fit_split_id"] == split["split_id"]
    saved = await studio.get(f"/api/v1/datasets/{version}/preparations", headers=headers)
    assert saved.json() == {"splits": [split], "transforms": [fitted.json()]}
    blocked = await studio.post(route, content=contents, headers=upload_headers | {"Origin": "https://other.example"})
    assert blocked.status_code == 403
