"""FastAPI service: the same API and web page as the Vercel deployment.

uvicorn valuation.server:app
"""

from __future__ import annotations

import json
import logging
import mimetypes
import os
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException

from valuation import __version__
from valuation.model import Valuator
from valuation.schema import FIELDS, ROOT, SCHEMA, ValidationError

log = logging.getLogger("valuation")
log.setLevel(logging.INFO)
if not log.handlers:  # uvicorn configures only its own loggers
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(_handler)

WINDOW_SECONDS = 60
# Windows can map .js to text/plain, which browsers refuse to run as a module.
mimetypes.add_type("text/javascript", ".js")
SECURITY_HEADERS = {
    h["key"]: h["value"]
    for h in json.loads((ROOT / "vercel.json").read_text(encoding="utf-8"))["headers"][0]["headers"]
}
# Swagger UI loads its script from a CDN, which the page policy forbids.
DOCS_PATHS = {"/docs", "/redoc"}


class RateLimiter:
    """Fixed one-minute window per client address, for a single process."""

    def __init__(self, limit: int):
        self.limit = limit
        self.started = 0.0
        self.hits: dict[str, int] = {}

    def check(self, client: str) -> None:
        now = time.monotonic()
        if now - self.started >= WINDOW_SECONDS:
            self.started, self.hits = now, {}
        self.hits[client] = self.hits.get(client, 0) + 1
        if self.hits[client] > self.limit:
            wait = str(int(self.started + WINDOW_SECONDS - now) + 1)
            raise HTTPException(
                429, "Too many requests. Please try again shortly.", {"Retry-After": wait}
            )


def _reject_constant(name: str):
    raise ValueError(f"{name} is not valid JSON")


async def read_json(request: Request):
    if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
        raise HTTPException(415, "Send the request as application/json.")
    body = b""
    async for chunk in request.stream():
        body += chunk
        if len(body) > SCHEMA["max_body_bytes"]:
            raise HTTPException(413, "Request body is too large.")
    try:
        return json.loads(body.decode("utf-8"), parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        raise HTTPException(400, "Request body is not valid JSON.") from None


def request_schema() -> dict:
    """OpenAPI description generated from shared/schema.json."""
    properties = {}
    for name, rule in FIELDS.items():
        spec = {"type": rule["type"], "minimum": rule["min"], "maximum": rule["max"]}
        spec["description"] = rule["label"]
        if "default" in rule:
            spec["default"] = rule["default"]
        if "derived" in rule:
            spec["description"] += f" (if omitted: {rule['derived']})"
        properties[name] = spec
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [n for n, r in FIELDS.items() if r.get("required")],
        "properties": properties,
    }


def public_metadata(valuator: Valuator) -> dict:
    meta = valuator.metadata
    copied = ("model_version", "trained_on", "algorithm", "training_rows", "sales_period")
    return {
        **{name: meta[name] for name in copied},
        "metrics": meta["metrics"],
        "interval_coverage": meta["interval"]["coverage"],
        "importance": [
            {"feature": name, "label": SCHEMA["features"][name], "effect": effect}
            for name, effect in meta["importance"].items()
        ],
        "examples": meta["examples"],
        "fields": FIELDS,
        "sale_periods": SCHEMA["sale_periods"],
        "zip_codes": list(meta["zip_table"]),
    }


def create_app(rate_limit: int | None = None) -> FastAPI:
    limiter = RateLimiter(rate_limit or int(os.getenv("RATE_LIMIT_PER_MINUTE", "60")))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.valuator = Valuator()
        yield

    app = FastAPI(title="Residential Property Valuation", version=__version__, lifespan=lifespan)

    app.add_middleware(GZipMiddleware, minimum_size=2048)

    @app.middleware("http")
    async def observe(request: Request, call_next):
        started = time.perf_counter()
        request.state.id = str(uuid.uuid4())
        try:
            response = await call_next(request)
        except Exception:
            log.exception("unhandled error id=%s", request.state.id)
            response = error(request, 500, "Something went wrong on our side. Please try again.")
        response.headers["X-Request-Id"] = request.state.id
        if request.url.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")
        for name, value in SECURITY_HEADERS.items():
            if not (name == "Content-Security-Policy" and request.url.path in DOCS_PATHS):
                response.headers[name] = value
        # The submitted property is deliberately not logged.
        log.info(
            "id=%s method=%s path=%s status=%s ms=%.1f",
            request.state.id,
            request.method,
            request.url.path,
            response.status_code,
            (time.perf_counter() - started) * 1000,
        )
        return response

    def error(request: Request, status: int, message: str, headers=None, **extra):
        body = {"error": message, **extra, "request_id": request.state.id}
        return JSONResponse(body, status, headers)

    @app.exception_handler(ValidationError)
    async def invalid(request: Request, exc: ValidationError):
        return error(request, 422, str(exc), details=exc.details)

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        message = "Method not allowed." if exc.status_code == 405 else exc.detail
        return error(request, exc.status_code, message, exc.headers)

    body_docs = {
        "requestBody": {
            "required": True,
            "content": {"application/json": {"schema": request_schema()}},
        }
    }

    @app.post("/api/predict", openapi_extra=body_docs, summary="Estimate a sale price")
    async def predict(request: Request):
        limiter.check(request.client.host if request.client else "")
        payload = await read_json(request)
        return await run_in_threadpool(app.state.valuator.valuate, payload)

    @app.get("/api/health", summary="Readiness")
    @app.get("/health", include_in_schema=False)
    @app.head("/api/health", include_in_schema=False)
    @app.head("/health", include_in_schema=False)
    async def health():
        return {"status": "ok", "model_version": app.state.valuator.version}

    @app.get("/api/metadata", summary="Model facts and form fields")
    @app.head("/api/metadata", include_in_schema=False)
    async def metadata():
        headers = {"Cache-Control": "public, max-age=300"}
        return JSONResponse(public_metadata(app.state.valuator), headers=headers)

    # Without this the file server below would answer 404 to a wrong method.
    api_methods = {"/api/predict": "POST", "/api/health": "GET, HEAD", "/api/metadata": "GET, HEAD"}

    @app.api_route(
        "/api/{path:path}",
        methods=["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        include_in_schema=False,
    )
    async def no_such_operation(request: Request):
        allowed = api_methods.get(request.url.path)
        if allowed:
            raise HTTPException(405, headers={"Allow": allowed})
        raise HTTPException(404, "Not found.")

    app.mount("/", StaticFiles(directory=ROOT / "public", html=True))
    return app


app = create_app()
