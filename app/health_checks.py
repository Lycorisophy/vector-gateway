"""Milvus / ES / 嵌入服务依赖探测，供 /health/ready 与可选 /health 摘要复用。"""

from __future__ import annotations

import asyncio
from typing import Any

import httpx

from app.config import Settings
from app.deps import es_client, milvus_client


async def run_dependency_checks(settings: Settings) -> tuple[bool, dict[str, str]]:
    checks: dict[str, str] = {}
    ok_all = True

    async def check_milvus() -> tuple[str, str]:
        try:
            await milvus_client.ping()
            return "milvus", "ok"
        except Exception as e:
            return "milvus", repr(e)

    async def check_elasticsearch() -> tuple[str, str]:
        try:
            await es_client.ping()
            return "elasticsearch", "ok"
        except Exception as e:
            return "elasticsearch", repr(e)

    async def check_embedding() -> tuple[str, str]:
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

    raw: list[Any] = await asyncio.gather(
        check_milvus(),
        check_elasticsearch(),
        check_embedding(),
        return_exceptions=True,
    )
    for item in raw:
        if isinstance(item, BaseException):
            ok_all = False
            checks["gather_error"] = repr(item)
            continue
        key, value = item
        checks[key] = value
        if key == "embedding":
            if not str(value).startswith("ok"):
                ok_all = False
        elif value != "ok":
            ok_all = False
    return ok_all, checks
