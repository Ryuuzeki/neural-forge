import hashlib
import json
from pathlib import Path

import httpx
import pytest

from neural_forge.studio import create_app
from neural_forge.studio.privacy import PrivacyStore, _Previews

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
_ORIGIN = "http://127.0.0.1:8765"
_SETTINGS = "/api/v1/settings/privacy"
_PREVIEW = "/api/v1/diagnostics/preview"
_EXPORT = "/api/v1/diagnostics/export"
pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def product(tmp_path):
    web = tmp_path / "dist"
    web.mkdir()
    (web / "index.html").write_text("<title>Neural Forge Studio</title>", encoding="utf-8")

    def new_app():
        return create_app(port=8765, web_root=web, examples_root=_EXAMPLES, product_root=tmp_path / "product")

    return new_app


def local_client(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=_ORIGIN)


async def sign_in(client):
    session = await client.get("/api/v1/session")
    return {"Origin": _ORIGIN, "X-Session-Token": session.json()["token"], "X-Request-ID": "privacy-test"}


async def test_local_preferences_default_persist_and_can_be_revoked(product, tmp_path):
    async with local_client(product()) as client:
        headers = await sign_in(client)
        current = await client.get(_SETTINGS, headers=headers)
        assert current.json() == dict(schema_version=1, update_check="manual", diagnostic_share=False,
                                      changed_at=None)
        assert not (tmp_path / "product" / "privacy.json").exists()
        settings = await client.patch(_SETTINGS, headers=headers,
                                      json={"update_check": "off", "diagnostic_share": True})
        saved = settings.json()
        assert settings.status_code == 200 and saved["changed_at"].endswith("Z")
        assert saved["update_check"] == "off" and saved["diagnostic_share"] is True
        unchanged = await client.patch(_SETTINGS, headers=headers, json={"diagnostic_share": True})
        assert unchanged.json() == saved
    async with local_client(product()) as restarted:
        headers = await sign_in(restarted)
        assert (await restarted.get(_SETTINGS, headers=headers)).json() == saved
        revoked = await restarted.patch(_SETTINGS, headers=headers, json={"diagnostic_share": False})
        assert revoked.json()["diagnostic_share"] is False
        assert revoked.json()["update_check"] == "off"


@pytest.mark.parametrize("invalid", [
    {}, {"diagnostic_share": 1}, {"diagnostic_share": None}, {"update_check": "automatic"},
    {"update_check": None}, {"send_to": "https://private.invalid"}, {"schema_version": 2},
])
async def test_privacy_patch_requires_only_known_strict_fields(product, invalid):
    async with local_client(product()) as client:
        headers = await sign_in(client)
        rejected = await client.patch(_SETTINGS, headers=headers, json=invalid)
        assert rejected.status_code == 422 and rejected.json()["code"] == "E100_PRIVACY_SETTINGS"
        assert (await client.get(_SETTINGS, headers=headers)).json()["diagnostic_share"] is False


async def test_privacy_routes_require_session_and_same_origin(product):
    async with local_client(product()) as client:
        assert (await client.get(_SETTINGS)).status_code == 401
        assert (await client.post(_PREVIEW, headers={"Origin": _ORIGIN}, json={})).status_code == 401
        assert (await client.post(_EXPORT, headers={"Origin": _ORIGIN}, json={})).status_code == 401
        headers = await sign_in(client)
        assert (await client.patch(_SETTINGS, headers=headers | {"Origin": "https://other.invalid"},
                                   json={"diagnostic_share": True})).status_code == 403
        assert (await client.post(_PREVIEW, headers=headers | {"Host": "other.invalid"},
                                  json={})).status_code == 403
        malformed = await client.patch(_SETTINGS, headers=headers | {"Content-Type": "application/json"},
                                       content=b'{"diagnostic_share":true,"diagnostic_share":false}')
        assert malformed.status_code == 422 and malformed.json()["code"] == "E100_DUPLICATE_KEY"
        large = await client.post(_PREVIEW, headers=headers | {"Content-Type": "application/json"},
                                  content=b" " * 1025)
        assert large.status_code == 413


async def test_bad_privacy_file_is_preserved(product, tmp_path):
    file = tmp_path / "product" / "privacy.json"
    file.parent.mkdir()
    contents = b'{"schema_version":2,"future_preference":"keep"}'
    file.write_bytes(contents)
    async with local_client(product()) as client:
        headers = await sign_in(client)
        error = await client.patch(_SETTINGS, headers=headers, json={"diagnostic_share": True})
        assert error.status_code == 503 and error.json()["code"] == "E600_PRIVACY_STATE"
        assert b"future_preference" not in error.content
        assert file.read_bytes() == contents


def test_failed_atomic_replace_preserves_previous_preferences(tmp_path, monkeypatch):
    store = PrivacyStore(tmp_path)
    previous = store.patch({"diagnostic_share": True})

    def fail_replace(_staged, _destination):
        raise OSError("synthetic replacement failure")

    monkeypatch.setattr("neural_forge.studio.privacy.os.replace", fail_replace)
    with pytest.raises(OSError):
        store.patch({"update_check": "off"})
    assert store.get() == previous
    assert [path.name for path in tmp_path.iterdir()] == ["privacy.json"]


async def test_diagnostic_preview_excludes_private_fields_and_export_is_identical(product, monkeypatch):
    private_values = [
        "private.email@example.invalid", "C:\\Users\\PrivateName\\runs",
        "eyJhbGciOiJIUzI1NiJ9.test.signature", "sensitive-label-17", "machine-private-serial",
    ]
    snapshot = {
        "status": "READY_CPU", "app_version": private_values[0], "runtime_version": "2.10.0+cpu",
        "runtime_profile": "managed_cpu", "dataset": [private_values[3]], "session_token": private_values[2],
        "device": private_values[4], "cwd": private_values[1],
        "checks": [
            {"id": "cpu_forward_backward", "status": "PASS", "code": "CPU_PROBE_OK",
             "message": private_values[1], "debug": {"token": private_values[2]}},
            {"id": "cuda_forward_backward", "status": "FAIL", "code": "CUDA_PROBE_FAILED",
             "output": private_values[4]},
            {"id": "workspace_write", "status": "FAIL", "code": private_values[0]},
            {"id": private_values[3], "status": "PASS", "code": "LOOPBACK_SESSION_READY"},
        ],
    }
    monkeypatch.setattr("neural_forge.studio.readiness.Readiness.last_report", lambda self: snapshot)
    async with local_client(product()) as client:
        headers = await sign_in(client)
        unsafe = await client.post(_PREVIEW, headers=headers, json={"path": private_values[1]})
        assert unsafe.status_code == 422
        assert private_values[1].replace("\\", "\\\\") not in unsafe.text
        preview = await client.post(_PREVIEW, headers=headers, json={})
        assert preview.status_code == 200 and preview.headers["cache-control"] == "no-store"
        digest, bundle = (preview.json()[key] for key in ("digest", "bundle"))
        assert bundle["checks"] == [
            {"id": "cpu_forward_backward", "status": "PASS", "code": "CPU_PROBE_OK"},
            {"id": "cuda_forward_backward", "status": "FAIL", "code": "CUDA_PROBE_FAILED"},
        ]
        assert bundle["error_codes"] == ["CUDA_PROBE_FAILED"]
        assert bundle["runtime"]["version"] == "2.10.0+cpu"
        for value in private_values:
            assert value not in json.dumps(bundle)
            assert value.replace("\\", "\\\\") not in json.dumps(bundle)
        assert headers["X-Session-Token"] not in preview.text
        for denied in (False, None, 1, "true"):
            response = await client.post(_EXPORT, headers=headers, json={"digest": digest, "consent": denied})
            assert response.status_code == 422 and response.json()["code"] == "E100_DIAGNOSTIC_CONSENT"
        download = await client.post(_EXPORT, headers=headers, json={"digest": digest, "consent": True})
        assert download.status_code == 200 and download.json() == bundle
        assert hashlib.sha256(download.content).hexdigest() == digest
        assert download.headers["content-disposition"] == 'attachment; filename="neuralforge-diagnostics.json"'
        repeat = await client.post(_EXPORT, headers=headers, json={"digest": digest, "consent": True})
        assert repeat.status_code == 409


async def test_preview_digest_bound_to_latest_preview_and_session(product, monkeypatch):
    snapshot = {"status": "READY_CPU"}
    monkeypatch.setattr("neural_forge.studio.readiness.Readiness.last_report", lambda self: snapshot)
    app = product()
    async with local_client(app) as client, local_client(app) as other:
        headers = await sign_in(client)
        unauthored = await client.post(_EXPORT, headers=headers, json={"digest": "a" * 64, "consent": True})
        assert unauthored.status_code == 409
        first = (await client.post(_PREVIEW, headers=headers, json={})).json()
        snapshot["status"] = "NOT_READY"
        latest = (await client.post(_PREVIEW, headers=headers, json={})).json()
        stale = await client.post(_EXPORT, headers=headers, json={"digest": first["digest"], "consent": True})
        assert stale.status_code == 409
        denied = await other.post(_EXPORT, headers=await sign_in(other),
                                  json={"digest": latest["digest"], "consent": True})
        assert denied.status_code == 409
        success = await client.post(_EXPORT, headers=headers, json={"digest": latest["digest"], "consent": True})
        assert success.status_code == 200


def test_only_bounded_recent_session_previews_are_retained():
    cache = _Previews()
    payload = b'{"value":"local"}'
    digest = cache.put(b"oldest", payload)
    for index in range(32):
        cache.put(index.to_bytes(), payload)
    assert cache.consume(b"oldest", digest) is None
    assert cache.consume((31).to_bytes(), digest) == payload
