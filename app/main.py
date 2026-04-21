import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from starlette.responses import Response

from app.api.routes import api_router
from app.config import get_settings
from app.deps import es_client, milvus_client
from app.health_checks import run_dependency_checks
from app.tenant_context import apply_tenant_tokens, reset_tenant_tokens, resolve_tenant_resources
from app.utils.logger import get_logger, setup_logging

logger = get_logger(__name__)

HTTP_REQUESTS = Counter(
    "vg_http_requests_total",
    "HTTP 请求总数",
    ["method", "path_group", "status"],
)
HTTP_LATENCY = Histogram(
    "vg_http_request_duration_seconds",
    "HTTP 请求耗时（秒）",
    ["method", "path_group"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 15.0, 30.0),
)


def _path_group(path: str) -> str:
    if path.startswith("/v1/"):
        parts = path.rstrip("/").split("/")
        if len(parts) >= 3:
            return "/".join(parts[:3])
    if path.startswith("/health"):
        return "/health"
    if path == "/metrics":
        return "/metrics"
    return path[:48] if len(path) > 48 else path


def _api_key_authorized(request: Request, settings) -> bool:
    raw = (settings.api_keys or "").strip()
    if not raw:
        return True
    allowed = {x.strip() for x in raw.split(",") if x.strip()}
    hdr = (settings.api_key_header or "X-API-Key").strip()
    key = (request.headers.get(hdr) or "").strip()
    if not key:
        auth = request.headers.get("Authorization") or ""
        if auth.lower().startswith("bearer "):
            key = auth[7:].strip()
    return key in allowed


async def _observe_request(request: Request, call_next, rid: str):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed = time.perf_counter() - start
    response.headers["X-Request-ID"] = rid
    pg = _path_group(request.url.path)
    st = str(response.status_code)
    HTTP_REQUESTS.labels(request.method, pg, st).inc()
    HTTP_LATENCY.labels(request.method, pg).observe(elapsed)
    logger.info(
        "%s %s -> %s %.3fs rid=%s",
        request.method,
        request.url.path,
        response.status_code,
        elapsed,
        rid,
    )
    return response


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    await milvus_client.connect()
    await es_client.connect()
    yield
    await es_client.close()
    await milvus_client.disconnect()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def request_context_and_metrics(request: Request, call_next):
        settings = get_settings()
        path = request.url.path
        rid = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.request_id = rid

        if path.startswith("/v1"):
            if not _api_key_authorized(request, settings):
                return JSONResponse(
                    status_code=401,
                    content={"detail": "无效或缺失的 API Key"},
                    headers={"X-Request-ID": rid},
                )
            tenant_hdr = (settings.tenant_id_header or "X-Tenant-ID").strip()
            tid = (request.headers.get(tenant_hdr) or "").strip()
            es_o, mv_o = resolve_tenant_resources(settings, tid)
            tokens = apply_tenant_tokens(es_o, mv_o)
            try:
                response = await _observe_request(request, call_next, rid)
            finally:
                reset_tenant_tokens(tokens)
            return response

        return await _observe_request(request, call_next, rid)

    app.include_router(api_router, prefix="/v1")

    @app.get("/health/ready")
    async def health_ready() -> JSONResponse:
        """依赖就绪探测（任一失败则 HTTP 503）。"""
        ok_all, checks = await run_dependency_checks(get_settings())
        return JSONResponse(
            {"ready": ok_all, "checks": checks},
            status_code=200 if ok_all else 503,
        )

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()


@app.get("/health")
async def health(request: Request) -> dict:
    """存活探针；`?details=1` 时附带依赖检查结果摘要。"""
    settings = get_settings()
    q = (request.query_params.get("details") or "").lower()
    if q not in ("1", "true", "yes"):
        return {"status": "ok"}
    ok_all, checks = await run_dependency_checks(settings)
    return {
        "status": "ok" if ok_all else "degraded",
        "ready": ok_all,
        "checks": checks,
    }
