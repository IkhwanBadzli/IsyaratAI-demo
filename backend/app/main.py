"""IsyaratAI local inference API (P3). Loopback only; nothing uploaded is stored.

Run:  .\\.venv\\Scripts\\python.exe -m backend.app.main
Docs: http://127.0.0.1:8000/docs

Endpoints (all under /api/v1):
  GET  /health            readiness, model/device summary, failed startup checks (no file paths)
  GET  /models            primary model info (classes, calibration, checks) + research baselines
  POST /recognize/image   body = raw JPEG/PNG bytes (Content-Type image/jpeg|image/png), ?top_k=1..5
  /dynamic/*              P5.3 isolated-clip GRU endpoints (backend/app/dynamic.py); independent of the above
"""

from __future__ import annotations

from contextlib import asynccontextmanager

import yaml
from fastapi import FastAPI, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from ai.recognition.landmark_service import ROOT, InputError, LandmarkRecognizer
from backend.app.schemas import ErrorResponse, Health, RecognitionResponse

API_VERSION = "v1"


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


def create_app(recognizer: LandmarkRecognizer | None = None, config_path: str = "configs/inference.yaml",
               temporal=None, dynamic_config: str | None = "configs/dynamic_inference.yaml") -> FastAPI:
    cfg = yaml.safe_load(open(ROOT / config_path, encoding="utf-8"))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if getattr(app.state, "recognizer", None) is None:
            app.state.recognizer = await run_in_threadpool(LandmarkRecognizer, config_path)
        if app.state.temporal is None and dynamic_config:
            # Independent of the static model: a failure here leaves /recognize/image untouched.
            from ai.recognition.temporal_service import TemporalRecognizer
            app.state.temporal = await run_in_threadpool(TemporalRecognizer, dynamic_config)
        try:
            yield
        finally:
            await run_in_threadpool(app.state.recognizer.close)

    app = FastAPI(title="IsyaratAI local inference API", version="0.3.0-experimental", lifespan=lifespan,
                  description="Experimental, signer-unverified isolated static BIM sign recognition. Local only.")
    app.state.recognizer = recognizer
    app.state.temporal = temporal
    app.state.max_bytes = cfg["input_limits"]["max_bytes"]
    app.add_middleware(CORSMiddleware, allow_origins=cfg["server"]["cors_origins"], allow_methods=["GET", "POST"],
                       allow_headers=["Content-Type"])

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError):
        return _error(422, "INVALID_PARAMETER", "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()))

    @app.exception_handler(Exception)
    async def _unhandled(_: Request, exc: Exception):           # never leak stack traces or paths
        return _error(500, "INTERNAL_ERROR", "internal error")

    def svc(request: Request) -> LandmarkRecognizer | None:
        return request.app.state.recognizer

    @app.get(f"/api/{API_VERSION}/health", response_model=Health)
    async def health(request: Request):
        s = svc(request)
        ready = bool(s and s.ready)
        return Health(status="ok" if ready else "degraded", api_version=API_VERSION, inference_ready=ready,
                      model_id=s.pm["model_id"] if s else None, model_device=str(s.device) if s else None,
                      landmark_device="cpu", failed_checks=[k for k, v in (s.checks if s else {}).items() if not v])

    @app.get(f"/api/{API_VERSION}/models")
    async def models(request: Request):
        s = svc(request)
        base = [{"model_id": b["model_id"], "model_class": b["model_class"], "checkpoint_sha256": b["sha256"][:16],
                 "status": "research_baseline_not_served", "note": b["note"]} for b in cfg.get("research_baselines", [])]
        return {"primary": s.info() if s else None, "research_baselines": base,
                "notice": "Experimental and signer-unverified. Not for public BIM instruction or production use."}

    @app.post(f"/api/{API_VERSION}/recognize/image", response_model=RecognitionResponse,
              responses={400: {"model": ErrorResponse}, 413: {"model": ErrorResponse}, 415: {"model": ErrorResponse},
                         422: {"model": ErrorResponse}, 503: {"model": RecognitionResponse}})
    async def recognize_image(request: Request, top_k: int = Query(3, ge=1, le=5),
                              input_mirrored: bool = Query(False, description="true if the image is a mirrored selfie capture; it is un-mirrored before inference")):
        s = svc(request)
        if s is None or not s.ready:
            from ai.recognition.policy import unavailable
            return JSONResponse(status_code=503, content=unavailable(s.errors if s else ["not initialised"]))
        ctype = (request.headers.get("content-type") or "").split(";")[0].strip().lower()
        declared = request.headers.get("content-length")
        limit = request.app.state.max_bytes
        if declared and declared.isdigit() and int(declared) > limit:
            return _error(413, "PAYLOAD_TOO_LARGE", f"image larger than {limit} bytes")
        buf = bytearray()
        async for chunk in request.stream():                     # bounded read, independent of headers
            buf.extend(chunk)
            if len(buf) > limit:
                return _error(413, "PAYLOAD_TOO_LARGE", f"image larger than {limit} bytes")
        try:
            result = await run_in_threadpool(s.recognize_bytes, bytes(buf), ctype, top_k, input_mirrored)
        except InputError as e:
            return _error(e.http_status, e.code, str(e))
        finally:
            buf.clear()                                          # nothing retained
        return result

    @app.post(f"/api/{API_VERSION}/recognize/landmarks", responses={413: {"model": ErrorResponse}, 415: {"model": ErrorResponse},
                                                                     422: {"model": ErrorResponse}})
    async def recognize_landmarks(request: Request, top_k: int = Query(3, ge=1, le=5)):
        """P5.4: one browser MediaPipe detection (JSON). Same features, policy and response as /recognize/image."""
        from backend.app.dynamic import read_json
        s = svc(request)
        if s is None or not s.ready:
            from ai.recognition.policy import unavailable
            return JSONResponse(status_code=503, content=unavailable(s.errors if s else ["not initialised"]))
        body = await read_json(request, 262_144)
        if isinstance(body, JSONResponse):
            return body
        try:
            return await run_in_threadpool(s.recognize_detection, body, top_k)
        except InputError as e:
            return _error(e.http_status, e.code, str(e))

    from backend.app.dynamic import router as dynamic_router
    app.include_router(dynamic_router)
    return app


def main() -> None:
    import uvicorn
    cfg = yaml.safe_load(open(ROOT / "configs/inference.yaml", encoding="utf-8"))
    host = cfg["server"]["host"]
    if host not in ("127.0.0.1", "localhost", "::1"):
        raise SystemExit("refusing to bind a non-loopback address (handbook §10)")
    uvicorn.run(create_app(), host=host, port=cfg["server"]["port"], log_level="info")


if __name__ == "__main__":
    main()
