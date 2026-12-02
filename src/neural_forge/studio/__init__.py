"""Loopback server for the local Neural Forge Studio bundle."""

import asyncio
import hmac
import json
import re
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

from anyio import CapacityLimiter, WouldBlock
from fastapi import FastAPI, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from neural_forge.diagnostics import NFError, ValidationReport
from neural_forge.graph import ValidatedGraph, load_graph, parse_graph
from neural_forge.graph.parser import MAX_GRAPH_BYTES, _decode_json
from neural_forge.graph.validation import GraphValidationReport, validate
from neural_forge.ops import REGISTRY_REVISION

from .catalog import registry_payload
from .drafts import DraftStore

if TYPE_CHECKING:
    from .readiness import Readiness
    from .runs import RunSupervisor

_API = "/api/v1"
_MAX_BODY = MAX_GRAPH_BYTES + 4096
_MAX_DRAFT_BODY = 2 << 20
_COOKIE = "nf_studio_session"
_COOKIE_ID = re.compile(r"[A-Za-z0-9_-]{43}")
_REQUEST_ID = re.compile(r"[A-Za-z0-9_-]{1,96}")
_REVISION_TAG = re.compile(r'"([1-9][0-9]{0,14})"')
_CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; connect-src 'self'; object-src 'none'; "
    "base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
)


class ValidationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    revision: Annotated[int, Field(ge=0, le=2**53 - 1)]
    graph: dict[str, Any]
    registry_revision: str | None = None


class ExportRequest(ValidationRequest):
    graph_digest: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]


class RunRequest(ExportRequest):
    dataset: Literal["xor", "regression", "managed_csv"]
    epochs: Annotated[int, Field(ge=1, le=1000)] | None = None
    version_id: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")] | None = None
    split_id: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")] | None = None
    transform_id: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")] | None = None


class DraftUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    graph_candidate: dict[str, Any]
    view: dict[str, Any] | None = None
    training_defaults: dict[str, Any] | None = None


class DraftCreate(DraftUpdate):
    name: str | None = None


class DraftDuplicate(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    name: str | None = None


class StudioRequestError(Exception):
    def __init__(self, status: int, code: str, message: str, request_id: str | None = None, details=()):
        super().__init__(message)
        self.status = status
        self.code = code
        self.request_id = request_id
        self.details = details


def _error(status: int, code: str, message: str, *, request_id: str | None = None, details=()) -> JSONResponse:
    return JSONResponse({
        "code": code, "message": message, "details": list(details),
        "request_id": request_id, "retryable": status in (408, 429),
    }, status_code=status)


async def _read_payload(request: Request, limit: int) -> bytes:
    data = bytearray()
    async with asyncio.timeout(5):
        async for chunk in request.stream():
            if len(data) + len(chunk) > limit:
                raise NFError("E100_BODY_TOO_LARGE", "Request exceeds the size limit")
            data.extend(chunk)
    return bytes(data)


async def _read_json(request: Request, request_id: str, limit: int = _MAX_BODY) -> object:
    content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if content_type != "application/json" or request.headers.get("content-encoding", "identity").lower() != "identity":
        raise StudioRequestError(415, "E100_CONTENT_TYPE", "Send uncompressed application/json", request_id)
    content_length = request.headers.get("content-length")
    if content_length is not None and not re.fullmatch(r"[0-9]{1,16}", content_length):
        raise StudioRequestError(422, "E100_CONTENT_LENGTH", "Invalid Content-Length", request_id)
    if content_length is not None and int(content_length) > limit:
        raise StudioRequestError(413, "E100_BODY_TOO_LARGE", "Request exceeds the size limit", request_id)
    try:
        body = await _read_payload(request, limit)
        return _decode_json(body, max_bytes=limit)
    except TimeoutError as error:
        raise StudioRequestError(408, "E100_BODY_TIMEOUT", "The request body timed out", request_id) from error
    except NFError as error:
        status = 413 if error.code == "E100_BODY_TOO_LARGE" else 422
        raise StudioRequestError(status, error.code, error.message, request_id, (error.to_dict(),)) from error


def _candidate_report(payload: ValidationRequest) -> ValidationReport:
    try:
        text = json.dumps(payload.graph, separators=(",", ":"), allow_nan=False, ensure_ascii=False)
    except (RecursionError, ValueError):
        return ValidationReport((NFError("E100_INVALID_JSON", "The candidate graph exceeds JSON nesting or numeric limits"),))
    try:
        return validate(parse_graph(text))
    except NFError as error:
        return ValidationReport((error,))


def _validate_candidate(payload: ValidationRequest, request_id: str) -> dict[str, object]:
    result: dict[str, object] = {
        "revision": payload.revision, "request_id": request_id, "registry_revision": REGISTRY_REVISION,
        "graph_digest": None,
    }
    report = _candidate_report(payload)
    result.update(report.to_dict())
    if isinstance(report, GraphValidationReport) and report.validated_graph is not None:
        inspection = report.validated_graph.to_dict()
        result.update(graph_digest=inspection["graph_digest"], inspection=inspection)
    return result


def _validated_snapshot(payload: ExportRequest) -> ValidatedGraph:
    report = _candidate_report(payload)
    if not isinstance(report, GraphValidationReport) or report.validated_graph is None:
        raise StudioRequestError(422, "E300_GRAPH_INVALID", "Validate the current graph before continuing",
                                 details=(error.to_dict() for error in report.diagnostics))
    graph = report.validated_graph
    if graph.graph.graph_digest != payload.graph_digest:
        raise StudioRequestError(409, "E300_GRAPH_STALE", "Graph changed after validation")
    return graph


def _export_candidate(payload: ExportRequest) -> bytes:
    from .export import export_graph

    return export_graph(_validated_snapshot(payload))


def create_app(
    *, port: int, web_root: Path, examples_root: Path, draft_root: Path | None = None,
    runs: "RunSupervisor | None" = None, research_root: Path | None = None,
    product_root: Path | None = None,
) -> FastAPI:
    from .readiness import Readiness

    status = Readiness(product_root, runs, drafts=draft_root is not None, datasets=research_root is not None)
    authority = f"127.0.0.1:{port}"
    origin = f"http://{authority}"
    session_secret = secrets.token_bytes(32)
    limiter = CapacityLimiter(2)
    registry = registry_payload()
    registry_json = json.dumps(registry, ensure_ascii=True, separators=(",", ":"))
    examples = []
    for example_id in ("minimal", "mlp", "cnn", "residual", "xor", "regression"):
        graph = load_graph(examples_root / f"{example_id}.nfir.json")
        examples.append({"id": example_id, "name": graph.name, "graph": json.loads(graph.to_json())})

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            if runs is not None:
                await run_in_threadpool(runs.close)

    app = FastAPI(
        title="Neural Forge Studio", version="0.1.0", docs_url=None, redoc_url=None,
        openapi_url=f"{_API}/openapi.json", lifespan=lifespan,
    )

    def session_token(session_id: str) -> str:
        return hmac.digest(session_secret, session_id.encode("ascii"), "sha256").hex()

    def authenticate(request: Request) -> str:
        session_id = request.cookies.get(_COOKIE, "")
        token = request.headers.get("X-Session-Token", "").encode("utf-8")
        if not _COOKIE_ID.fullmatch(session_id) or not hmac.compare_digest(token, session_token(session_id).encode("ascii")):
            raise StudioRequestError(401, "E100_SESSION", "Start a Studio session before continuing")
        request_id = request.headers.get("X-Request-ID", "")
        if not _REQUEST_ID.fullmatch(request_id):
            raise StudioRequestError(422, "E100_REQUEST_ID", "A valid request ID is required")
        return request_id

    @app.exception_handler(StudioRequestError)
    async def request_error(_request: Request, error: StudioRequestError):
        return _error(error.status, error.code, str(error), request_id=error.request_id, details=error.details)

    @app.middleware("http")
    async def browser_boundary(request: Request, call_next):
        if request.headers.getlist("host") != [authority]:
            return _error(403, "E100_HOST", "Studio accepts its configured loopback address")
        origins = request.headers.getlist("origin")
        if origins and origins != [origin]:
            return _error(403, "E100_ORIGIN", "Request origin does not match this Studio")
        if request.method in ("POST", "PUT", "PATCH", "DELETE") and origins != [origin]:
            return _error(403, "E100_ORIGIN", "A same-origin Studio request is required")

        response = await call_next(request)
        response.headers["Content-Security-Policy"] = _CSP
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        if request.url.path.startswith(f"{_API}/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.get(f"{_API}/health")
    async def health():
        return {"ok": True, "registry_revision": REGISTRY_REVISION}

    @app.get(f"{_API}/session")
    async def session(request: Request, response: Response):
        session_id = request.cookies.get(_COOKIE, "")
        if not _COOKIE_ID.fullmatch(session_id):
            session_id = secrets.token_urlsafe(32)
            response.set_cookie(_COOKIE, session_id, httponly=True, samesite="strict", path=_API)
        return {"token": session_token(session_id), "registry_revision": REGISTRY_REVISION}

    @app.get(f"{_API}/registry")
    async def get_registry():
        return Response(registry_json, media_type="application/json")

    @app.get(f"{_API}/examples")
    async def get_examples():
        return {"examples": examples}

    @app.get(f"{_API}/capabilities")
    async def capabilities(request: Request):
        authenticate(request)
        return status.capabilities()

    @app.post(f"{_API}/readiness")
    async def readiness(request: Request):
        request_id = authenticate(request)
        payload = await _read_json(request, request_id, 1024)
        if (not isinstance(payload, dict) or set(payload) != {"check_cuda"}
                or type(payload["check_cuda"]) is not bool):
            return _error(422, "E100_READINESS_REQUEST", "Choose whether to run the optional CUDA check",
                          request_id=request_id)
        try:
            return await run_in_threadpool(status.check, check_cuda=payload["check_cuda"])
        except NFError as error:
            return _error(409, error.code, error.message, request_id=request_id)

    @app.post(f"{_API}/validate", include_in_schema=False)
    @app.post(f"{_API}/graphs/validate", openapi_extra={"requestBody": {
        "required": True, "content": {"application/json": {"schema": ValidationRequest.model_json_schema()}},
    }})
    async def validate_graph(request: Request):
        request_id = authenticate(request)
        try:
            limiter.acquire_nowait()
        except WouldBlock:
            return _error(429, "E500_VALIDATION_BUSY", "Validation is busy", request_id=request_id)
        try:
            payload = ValidationRequest.model_validate(await _read_json(request, request_id))
        except ValidationError:
            return _error(422, "E100_VALIDATION_BODY", "Send a candidate graph and integer revision", request_id=request_id)
        else:
            if payload.registry_revision is not None and payload.registry_revision != REGISTRY_REVISION:
                return _error(409, "E100_REGISTRY_REVISION", "Reload Studio to update the local registry", request_id=request_id)
            try:
                return await run_in_threadpool(_validate_candidate, payload, request_id)
            except Exception:
                return _error(500, "E900_INTERNAL", "Unexpected graph validation failure", request_id=request_id)
        finally:
            limiter.release()

    @app.post(f"{_API}/graphs/export", openapi_extra={"requestBody": {
        "required": True, "content": {"application/json": {"schema": ExportRequest.model_json_schema()}},
    }})
    async def export_model(request: Request):
        request_id = authenticate(request)
        try:
            limiter.acquire_nowait()
        except WouldBlock:
            return _error(429, "E500_VALIDATION_BUSY", "Graph processing is busy", request_id=request_id)
        try:
            payload = ExportRequest.model_validate(await _read_json(request, request_id))
            if payload.registry_revision != REGISTRY_REVISION:
                return _error(409, "E100_REGISTRY_REVISION", "Reload Studio to update the local registry", request_id=request_id)
            archive = await run_in_threadpool(_export_candidate, payload)
            return Response(archive, media_type="application/zip", headers={
                "Content-Disposition": 'attachment; filename="neural-forge-model.zip"',
            })
        except ValidationError:
            return _error(422, "E100_EXPORT_BODY", "Send the validated graph, revision and digest", request_id=request_id)
        except StudioRequestError as error:
            return _error(error.status, error.code, str(error), request_id=request_id, details=error.details)
        except NFError as error:
            return _error(422, error.code, error.message, request_id=request_id, details=(error.to_dict(),))
        finally:
            limiter.release()

    if draft_root is not None:
        _register_draft_routes(app, DraftStore(draft_root), authenticate)
    if runs is not None:
        _register_run_routes(app, runs, authenticate, limiter, status)
    if research_root is not None:
        from neural_forge.datasets import DatasetStore
        from .research import register_research_routes

        register_research_routes(app, DatasetStore(research_root), authenticate)
    if product_root is not None:
        from .privacy import register_privacy_routes

        register_privacy_routes(app, product_root, authenticate, status.last_report)
    app.mount("/", StaticFiles(directory=web_root, html=True), name="studio")
    return app


def _register_draft_routes(app: FastAPI, store: DraftStore, authenticate) -> None:
    async def draft_body(request: Request, request_id: str, schema: type[BaseModel]):
        raw = await _read_json(request, request_id, _MAX_DRAFT_BODY)
        try:
            return schema.model_validate(raw)
        except ValidationError as error:
            raise StudioRequestError(422, "E100_DRAFT_INVALID", "Invalid Studio draft request", request_id) from error

    async def access_draft(request_id, method, *args, **kwargs):
        try:
            return await run_in_threadpool(method, *args, **kwargs)
        except NFError as error:
            status = {
                "E600_DRAFT_NOT_FOUND": 404,
                "E600_DRAFT_CONFLICT": 412,
                "E600_DRAFT_PATH": 422,
                "E100_DRAFT_INVALID": 422,
                "E100_DRAFT_TOO_LARGE": 413,
            }.get(error.code, 500)
            raise StudioRequestError(status, error.code, error.message, request_id, (error.to_dict(),)) from error

    def draft_response(draft, status: int = 200):
        return JSONResponse(draft, status_code=status, headers={"ETag": f'"{draft["draft_revision"]}"'})

    @app.get(f"{_API}/projects")
    async def projects(request: Request):
        request_id = authenticate(request)
        return {"projects": await access_draft(request_id, store.list)}

    @app.post(f"{_API}/projects", status_code=201)
    async def create_project(request: Request):
        request_id = authenticate(request)
        payload = await draft_body(request, request_id, DraftCreate)
        draft = await access_draft(request_id, store.create, **payload.model_dump())
        return draft_response(draft, 201)

    @app.get(f"{_API}/projects/{{project_id}}/draft")
    async def open_project(request: Request, project_id: str):
        request_id = authenticate(request)
        return draft_response(await access_draft(request_id, store.get, project_id))

    @app.put(f"{_API}/projects/{{project_id}}/draft")
    async def save_project(request: Request, project_id: str):
        request_id = authenticate(request)
        tag = _REVISION_TAG.fullmatch(request.headers.get("If-Match", ""))
        if tag is None:
            raise StudioRequestError(412, "E600_DRAFT_CONFLICT", "An exact draft revision is required", request_id)
        payload = await draft_body(request, request_id, DraftUpdate)
        draft = await access_draft(
            request_id, store.replace, project_id, expected_revision=int(tag[1]), **payload.model_dump(),
        )
        return draft_response(draft)

    @app.post(f"{_API}/projects/{{project_id}}/duplicate", status_code=201)
    async def duplicate_project(request: Request, project_id: str):
        request_id = authenticate(request)
        payload = await draft_body(request, request_id, DraftDuplicate)
        draft = await access_draft(request_id, store.duplicate, project_id, name=payload.name)
        return draft_response(draft, 201)


def _register_run_routes(app: FastAPI, runs: "RunSupervisor", authenticate, limiter: CapacityLimiter,
                         readiness: "Readiness") -> None:
    async def access_run(request_id, method, *args, **kwargs):
        try:
            return await run_in_threadpool(method, *args, **kwargs)
        except NFError as error:
            status = {
                "E500_RUN_BUSY": 409, "E200_RUN_IDEMPOTENCY_CONFLICT": 409,
                "E600_RUN_NOT_FOUND": 404, "E100_RUN_REQUEST": 422,
                "E300_RUN_SHAPE": 422, "E500_RUN_CLOSED": 503,
                "E300_RUN_DATA": 422, "E600_DATA_NOT_FOUND": 404,
                "E600_PREPARATION_NOT_FOUND": 404, "E600_DATA_INTEGRITY": 409,
                "E500_RUNTIME_NOT_READY": 503,
            }.get(error.code, 500)
            raise StudioRequestError(status, error.code, error.message, request_id, (error.to_dict(),)) from error

    def start(payload: RunRequest, key: str):
        graph = _validated_snapshot(payload)
        latest = readiness.last_report()
        if latest is not None and latest["status"] != "READY_CPU":
            raise NFError("E500_RUNTIME_NOT_READY", "Repair the local runtime checks before starting training")
        ids = (payload.version_id, payload.split_id, payload.transform_id)
        if payload.dataset == "managed_csv" and (not all(ids) or payload.epochs is not None and payload.epochs > 100):
            raise NFError("E100_RUN_REQUEST", "Select a dataset version, split, transform, and at most 100 epochs")
        if payload.dataset != "managed_csv":
            if any(ids):
                raise NFError("E100_RUN_REQUEST", "Synthetic runs do not accept managed dataset IDs")
            return runs.start(graph, payload.dataset, epochs=payload.epochs, idempotency_key=key)
        from neural_forge.datasets.training import PreparedData

        return runs.start(graph, payload.dataset, epochs=payload.epochs, idempotency_key=key,
                          prepared=PreparedData(*ids))

    @app.post(f"{_API}/runs", status_code=202, openapi_extra={"requestBody": {
        "required": True, "content": {"application/json": {"schema": RunRequest.model_json_schema()}},
    }})
    async def start_run(request: Request):
        request_id = authenticate(request)
        key = request.headers.get("Idempotency-Key", "")
        if not _REQUEST_ID.fullmatch(key):
            return _error(422, "E100_RUN_REQUEST", "An idempotency key is required", request_id=request_id)
        try:
            limiter.acquire_nowait()
        except WouldBlock:
            return _error(429, "E500_VALIDATION_BUSY", "Graph processing is busy", request_id=request_id)
        try:
            payload = RunRequest.model_validate(await _read_json(request, request_id))
            if payload.registry_revision != REGISTRY_REVISION:
                return _error(409, "E100_REGISTRY_REVISION", "Reload Studio to update the local registry", request_id=request_id)
            return await access_run(request_id, start, payload, key)
        except ValidationError:
            return _error(422, "E100_RUN_REQUEST", "Send a validated graph and supported training settings", request_id=request_id)
        except StudioRequestError as error:
            return _error(error.status, error.code, str(error), request_id=request_id, details=error.details)
        finally:
            limiter.release()

    @app.get(f"{_API}/runs/{{run_id}}")
    async def get_run(request: Request, run_id: str):
        return await access_run(authenticate(request), runs.get, run_id)

    @app.post(f"{_API}/runs/{{run_id}}/cancel")
    async def cancel_run(request: Request, run_id: str):
        request_id = authenticate(request)
        if await _read_json(request, request_id, 4096) != {}:
            return _error(422, "E100_RUN_REQUEST", "Cancellation requires an empty JSON object", request_id=request_id)
        return await access_run(request_id, runs.cancel, run_id)


def serve(port: int) -> None:
    from uvicorn import run
    from .runs import RunSupervisor

    root = Path.cwd()
    bundle = root / "studio" / "dist"
    if not (bundle / "index.html").is_file():
        raise NFError(
            "E600_STUDIO_BUNDLE", "Studio bundle is missing",
            hint="Build studio/ with npm, then run nf studio from the repository root.",
        )
    research_root = root / ".neural-forge" / "research"
    app = create_app(
        port=port, web_root=bundle, examples_root=root / "examples", draft_root=root / ".neural-forge" / "drafts",
        runs=RunSupervisor(dataset_root=research_root), research_root=research_root,
        product_root=root / ".neural-forge" / "product",
    )
    run(app, host="127.0.0.1", port=port, proxy_headers=False, access_log=False, limit_concurrency=32)
