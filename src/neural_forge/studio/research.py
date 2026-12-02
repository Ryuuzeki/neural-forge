"""Authenticated Studio routes for versioned CSV data and preparations."""

import asyncio
import re
import sqlite3
from tempfile import SpooledTemporaryFile
from typing import Annotated, Literal
from urllib.parse import unquote_to_bytes

from anyio import CapacityLimiter, WouldBlock
from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from neural_forge.datasets import CSVSpec, DatasetStore, PreparationStore
from neural_forge.datasets.catalog import MAX_CSV_BYTES
from neural_forge.diagnostics import NFError
from neural_forge.graph.parser import _decode_json

from . import StudioRequestError, _read_json

_API = "/api/v1"
_MAX_METADATA = 8192
Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]


class _Import(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    name: str
    feature_columns: list[str]
    target_column: str
    task: Literal["regression", "binary", "multiclass"]
    license: str | None = None
    group_column: str | None = None
    time_column: str | None = None


class _Split(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    version_id: Digest
    method: Literal["random", "stratified", "group", "temporal"] = "random"
    seed: Annotated[int, Field(ge=0, le=2**53 - 1)] = 42
    fractions: list[float] = Field(default_factory=lambda: [.7, .15, .15], min_length=3, max_length=3)


class _Transform(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    version_id: Digest
    split_id: Digest
    imputation: Literal["error", "mean", "median"] = "error"
    standardize: bool = True


def _as_request_error(error: NFError, request_id: str) -> StudioRequestError:
    status = {
        "E600_DATA_QUOTA": 507, "E600_DATA_NOT_FOUND": 404, "E600_PREPARATION_NOT_FOUND": 404,
        "E600_DATA_INTEGRITY": 409, "E100_DATA_LIMIT": 413,
    }.get(error.code, 422)
    return StudioRequestError(status, error.code, error.message, request_id, (error.to_dict(),))


async def _body(request: Request, request_id: str, model: type[BaseModel]):
    try:
        return model.model_validate(await _read_json(request, request_id, _MAX_METADATA))
    except ValidationError as error:
        raise StudioRequestError(422, "E100_DATA_REQUEST", "Check the selected research data settings", request_id) from error


def _import_spec(request: Request, request_id: str) -> _Import:
    mime = request.headers.get("Content-Type", "").split(";", 1)[0].lower().strip()
    if mime != "text/csv" or request.headers.get("Content-Encoding", "identity").lower() != "identity":
        raise StudioRequestError(415, "E100_DATA_REQUEST", "Send an uncompressed UTF-8 CSV file", request_id)
    length = request.headers.get("content-length")
    if length is not None:
        if not re.fullmatch(r"[0-9]{1,12}", length):
            raise StudioRequestError(422, "E100_DATA_REQUEST", "Invalid Content-Length", request_id)
        if int(length) > MAX_CSV_BYTES:
            raise StudioRequestError(413, "E100_DATA_LIMIT", "CSV exceeds the 16 MiB import limit", request_id)
    metadata = request.headers.get("X-Dataset-Spec", "")
    if not 1 <= len(metadata) <= _MAX_METADATA:
        raise StudioRequestError(422, "E100_DATA_SCHEMA", "Specify a CSV column schema", request_id)
    try:
        return _Import.model_validate(_decode_json(unquote_to_bytes(metadata), max_bytes=_MAX_METADATA))
    except (NFError, ValidationError) as error:
        raise StudioRequestError(422, "E100_DATA_SCHEMA", "Check the dataset metadata and selected columns", request_id) from error


def register_research_routes(app: FastAPI, catalog: DatasetStore, authenticate) -> None:
    preparations = PreparationStore(catalog)
    capacity = CapacityLimiter(1)

    def take_slot(request_id: str) -> None:
        try:
            capacity.acquire_nowait()
        except WouldBlock as error:
            raise StudioRequestError(429, "E500_DATA_BUSY", "Dataset preparation is busy", request_id) from error

    async def call(request_id: str, operation, /, *args, **kwargs):
        try:
            return await run_in_threadpool(operation, *args, **kwargs)
        except NFError as error:
            raise _as_request_error(error, request_id) from error
        except sqlite3.Error as error:
            full = getattr(error, "sqlite_errorcode", None) == sqlite3.SQLITE_FULL
            raise StudioRequestError(507 if full else 500, "E600_DATA_STORAGE",
                                     "The local dataset catalog could not complete the operation", request_id) from error

    @app.get(f"{_API}/datasets")
    async def datasets(request: Request):
        request_id = authenticate(request)
        return {"versions": [version.to_dict() for version in await call(request_id, catalog.list_versions)]}

    @app.get(f"{_API}/datasets/{{version_id}}/versions")
    async def version(request: Request, version_id: str):
        return {"versions": [(await call(authenticate(request), catalog.get_version, version_id)).to_dict()]}

    @app.post(f"{_API}/datasets/import", status_code=201)
    async def import_dataset(request: Request):
        request_id = authenticate(request)
        payload = _import_spec(request, request_id)
        fields = payload.model_dump(exclude={"name", "license"})
        try:
            spec = CSVSpec(**fields)
        except NFError as error:
            raise _as_request_error(error, request_id) from error
        take_slot(request_id)
        try:
            with SpooledTemporaryFile(max_size=1 << 20, mode="w+b", dir=catalog.root) as file:
                count = 0
                async with asyncio.timeout(30):
                    async for chunk in request.stream():
                        count += len(chunk)
                        if count > MAX_CSV_BYTES:
                            raise StudioRequestError(413, "E100_DATA_LIMIT", "CSV exceeds the 16 MiB import limit", request_id)
                        await run_in_threadpool(file.write, chunk)
                file.seek(0)
                stored = await call(request_id, catalog.import_csv, file, name=payload.name,
                                    spec=spec, license=payload.license)
                return stored.to_dict()
        except TimeoutError as error:
            raise StudioRequestError(408, "E100_BODY_TIMEOUT", "The CSV upload timed out", request_id) from error
        finally:
            capacity.release()

    @app.get(f"{_API}/datasets/{{version_id}}/preparations")
    async def saved_preparations(request: Request, version_id: str):
        return await call(authenticate(request), preparations.summaries, version_id)

    @app.post(f"{_API}/splits", status_code=201)
    async def split_dataset(request: Request):
        request_id = authenticate(request)
        payload = await _body(request, request_id, _Split)
        take_slot(request_id)
        try:
            return (await call(request_id, preparations.create_split, **payload.model_dump())).summary()
        finally:
            capacity.release()

    @app.post(f"{_API}/transforms", status_code=201)
    async def fit_transform(request: Request):
        request_id = authenticate(request)
        payload = await _body(request, request_id, _Transform)
        take_slot(request_id)
        try:
            return (await call(request_id, preparations.create_transform, **payload.model_dump())).summary()
        finally:
            capacity.release()
