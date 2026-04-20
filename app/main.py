import time
import uuid
from contextlib import asynccontextmanager
import asyncio
import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from starlette.responses import Response

from app.api.routes import api_router
from app.config import get_settings
from app.deps import es_client, milvus_client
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
        rid = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.request_id = rid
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

    app.include_router(api_router, prefix="/v1")

    @app.get("/health/ready")
    async def health_ready() -> JSONResponse:
        """依赖就绪探测（并发执行，任一失败则 HTTP 503）。"""
        settings = get_settings()
        checks: dict[str, str] = {}
        ok_all = True

        async def check_milvus():
            try:
                await milvus_client.ping()
                return "milvus", "ok"
            except Exception as e:
                return "milvus", repr(e)

        async def check_elasticsearch():
            try:
                await es_client.ping()
                return "elasticsearch", "ok"
            except Exception as e:
                return "elasticsearch", repr(e)

        async def check_embedding():
            try:
                base = settings.embedding_base_url.rstrip("/")
                if settings.embedding_api_style == "openai":
                    probe = f"{base}/models"
                else:
                    probe = f"{base}/api/tags"
                async with httpx.AsyncClient(timeout=3.0) as client:
                    r = await client.get(probe)
                    r.raise_for_status()
                return "embedding", f"ok(status={r.status_code})"
            except Exception as e:
                return "embedding", repr(e)

        # 并发执行所有检查
        results = await asyncio.gather(
            check_milvus(),
            check_elasticsearch(),
            check_embedding(),
            return_exceptions=True  # 即使某个任务抛异常，也继续等待其他任务完成
        )

        # 处理结果
        for key, value in results:
            checks[key] = value
            if value != "ok" and not (key == "embedding" and value.startswith("ok")):  # embedding 特殊格式
                # 简单判断：非 "ok" 且不是 embedding 成功格式则为失败
                if key == "embedding":
                    if not value.startswith("ok"):
                        ok_all = False
                else:
                    ok_all = False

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
async def health() -> dict[str, str]:
    return {"status": "ok"}
