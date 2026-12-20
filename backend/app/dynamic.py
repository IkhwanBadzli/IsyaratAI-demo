"""P5.3 dynamic (isolated clip) endpoints. Separate router; the static /recognize/image contract is unchanged.

  GET  /api/v1/dynamic/health      readiness of the temporal model only
  GET  /api/v1/dynamic/model       model, labels, calibration, startup checks
  POST /api/v1/dynamic/landmarks   one raw JPEG/PNG frame -> one bim258 landmark row (nothing stored)
  POST /api/v1/dynamic/recognize   JSON {"rows": [[258 floats], ...], "timestamps_ms": [...] | null}

The browser keeps the rows of one manual capture in memory, posts them once, then discards them.
"""
from __future__ import annotations

import json

from fastapi import APIRouter, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from ai.recognition.landmark_service import InputError
from ai.recognition.temporal_policy import unavailable

router = APIRouter(prefix="/api/v1/dynamic", tags=["dynamic (experimental)"])


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


def _svc(request: Request):
    return getattr(request.app.state, "temporal", None)


async def _read(request: Request, limit: int) -> bytes | JSONResponse:
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > limit:
        return _error(413, "PAYLOAD_TOO_LARGE", f"body larger than {limit} bytes")
    buf = bytearray()
    async for chunk in request.stream():
        buf.extend(chunk)
        if len(buf) > limit:
            return _error(413, "PAYLOAD_TOO_LARGE", f"body larger than {limit} bytes")
    data = bytes(buf)
    buf.clear()
    return data


@router.get("/health")
async def health(request: Request):
    s = _svc(request)
    ready = bool(s and s.ready)
    return {"status": "ok" if ready else "degraded", "dynamic_ready": ready,
            "model_id": s.dm.get("model_id") if s and hasattr(s, "dm") else None,
            "failed_checks": [k for k, v in (s.checks if s else {}).items() if not v],
            "experimental": True, "mode": "isolated clip, manual start/stop"}


@router.get("/model")
async def model(request: Request):
    s = _svc(request)
    return {"dynamic": s.info() if s else None,
            "notice": "Experimental and signer-unverified. Isolated clips only; not sentence translation."}


@router.post("/landmarks")
async def landmarks(request: Request, input_mirrored: bool = Query(False, description="true if the frame pixels are mirrored")):
    s = _svc(request)
    if s is None or not s.ready:
        return JSONResponse(status_code=503, content=unavailable(s.errors if s else ["not initialised"]))
    ctype = (request.headers.get("content-type") or "").split(";")[0].strip().lower()
    data = await _read(request, s.limits["max_bytes"])
    if isinstance(data, JSONResponse):
        return data
    try:
        return await run_in_threadpool(s.landmarks_from_bytes, data, ctype, input_mirrored)
    except InputError as e:
        return _error(e.http_status, e.code, str(e))
    finally:
        del data


@router.post("/recognize")
async def recognize(request: Request, top_k: int = Query(3, ge=1, le=5)):
    s = _svc(request)
    if s is None or not s.ready:
        return JSONResponse(status_code=503, content=unavailable(s.errors if s else ["not initialised"]))
    ctype = (request.headers.get("content-type") or "").split(";")[0].strip().lower()
    if ctype != "application/json":
        return _error(415, "UNSUPPORTED_MEDIA_TYPE", "content type must be application/json")
    data = await _read(request, s.limits["max_json_bytes"])
    if isinstance(data, JSONResponse):
        return data
    try:
        body = json.loads(data)
    except (ValueError, UnicodeDecodeError):
        return _error(422, "BAD_JSON", "body is not valid JSON")
    finally:
        del data
    if not isinstance(body, dict) or set(body) - {"rows", "timestamps_ms"} or "rows" not in body:
        return _error(422, "INVALID_SEQUENCE", "expected an object with 'rows' and optional 'timestamps_ms'")
    try:
        return await run_in_threadpool(s.recognize_rows, body["rows"], body.get("timestamps_ms"), top_k)
    except InputError as e:
        return _error(e.http_status, e.code, str(e))
