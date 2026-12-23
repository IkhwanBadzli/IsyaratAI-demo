"""Public demo entrypoint: Docker host such as a Hugging Face Space or Render (D083, D087). Local use keeps `backend.app.main`, which stays loopback-only.

Serves the same FastAPI app (static + dynamic routes, unchanged contracts) and the built frontend from one
origin. Differences from local mode, all deliberate:
  * binds 0.0.0.0:7860 only inside a Space (SPACE_ID), on Render (RENDER) or with --allow-public;
  * no access log (client IPs are not written to logs); nothing uploaded is stored, as locally;
  * at most MAX_INFLIGHT recognition/landmark requests at once; the rest get 429 BUSY;
  * security headers, and cache rules: files with a content hash in their name are kept, the rest are checked again.

Run locally for a check:  .\\.venv\\Scripts\\python.exe -m backend.app.space --host 127.0.0.1
"""
from __future__ import annotations

import argparse
import mimetypes
import os
import re
from pathlib import Path

from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.app.main import create_app

ROOT = Path(__file__).resolve().parents[2]
WEB = Path(os.environ.get("ISYARATAI_WEB_DIR", ROOT / "frontend/dist"))
MAX_INFLIGHT = int(os.environ.get("ISYARATAI_MAX_INFLIGHT", "6"))


class InflightLimit:
    """ASGI middleware: bound concurrent POSTs under /api/ so one visitor cannot queue unbounded CPU work."""

    def __init__(self, app, limit: int):
        self.app, self.limit, self.active = app, limit, 0

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST" or not scope["path"].startswith("/api/"):
            return await self.app(scope, receive, send)
        if self.active >= self.limit:
            return await JSONResponse(status_code=429, content={"error": {"code": "BUSY", "message": "server busy, retry shortly"}},
                                      headers={"Retry-After": "2"})(scope, receive, send)
        self.active += 1
        try:
            await self.app(scope, receive, send)
        finally:
            self.active -= 1


HASHED = re.compile(r"^/(assets/.+-[\w-]{8}|sign-player/learn/.+\.[0-9a-f]{10})\.\w+$")
SECURITY = [(b"x-content-type-options", b"nosniff"), (b"referrer-policy", b"no-referrer"),
            # The page itself holds the full policy. A worker follows only this header, so connect-src is needed here too.
            (b"content-security-policy", b"connect-src 'self'; frame-ancestors 'self'"),
            (b"permissions-policy", b"camera=(self), microphone=(), geolocation=()")]


class Web(StaticFiles):
    """The web files. A .glb file that the build also packed as .glb.gz is sent packed to a browser that accepts it."""

    def file_response(self, full_path, stat_result, scope, status_code=200):
        packed = f"{full_path}.gz"
        if not str(full_path).endswith(".glb") or not os.path.isfile(packed):
            return super().file_response(full_path, stat_result, scope, status_code)
        names = dict(scope["headers"])
        # A range counts bytes of the plain file, so such a request gets the plain file.
        if b"gzip" in names.get(b"accept-encoding", b"") and b"range" not in names:
            response = super().file_response(packed, os.stat(packed), scope, status_code)
            response.headers["content-type"] = "model/gltf-binary"
            response.headers["content-encoding"] = "gzip"
        else:
            response = super().file_response(full_path, stat_result, scope, status_code)
        response.headers["vary"] = "accept-encoding"
        return response


class Headers:
    """ASGI middleware: security headers on every response, and a cache rule for the web files."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        async def add(message):
            if message["type"] == "http.response.start":
                extra = list(SECURITY)
                if not scope["path"].startswith("/api/"):
                    fixed = message["status"] in (200, 206, 304) and HASHED.match(scope["path"])
                    extra.append((b"cache-control", b"public, max-age=31536000, immutable" if fixed else b"no-cache"))
                message = {**message, "headers": [*message.get("headers", []), *extra]}
            await send(message)
        await self.app(scope, receive, add if scope["type"] == "http" else send)


def build():
    # Explicit types: some hosts (e.g. a Windows registry) map .js to text/plain, which breaks module scripts.
    for ext, kind in ((".js", "text/javascript"), (".css", "text/css"), (".woff2", "font/woff2"), (".svg", "image/svg+xml"), (".mjs", "text/javascript"), (".glb", "model/gltf-binary")):
        mimetypes.add_type(kind, ext)
    app = create_app()
    if not (WEB / "index.html").is_file():
        raise SystemExit("frontend build missing: build with VITE_API_BASE=/api/v1 VITE_HOSTED=public")
    app.mount("/", Web(directory=WEB, html=True), name="web")   # after the API routes
    return Headers(InflightLimit(app, MAX_INFLIGHT))


def main() -> None:
    import uvicorn
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", "7860")))
    ap.add_argument("--allow-public", action="store_true", help="bind a non-loopback address outside a Space")
    a = ap.parse_args()
    if a.host not in ("127.0.0.1", "localhost", "::1") and not (os.environ.get("SPACE_ID") or os.environ.get("RENDER") or a.allow_public):
        raise SystemExit("refusing a public bind outside a hosting platform (use --host 127.0.0.1 or --allow-public)")
    uvicorn.run(build(), host=a.host, port=a.port, log_level="info", access_log=False, proxy_headers=True)


if __name__ == "__main__":
    main()
