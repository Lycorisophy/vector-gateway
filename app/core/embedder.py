import asyncio
import math
from typing import Any, Literal

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from app.config import get_settings
from app.observability.metrics import record_backend_error
from app.utils.logger import get_logger

logger = get_logger(__name__)


def _l2_normalize(vec: list[float]) -> list[float]:
    s = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / s for x in vec]


class Embedder:
    """通过 HTTP 调用外置嵌入服务；支持 OpenAI 兼容 `/v1/embeddings` 与 Ollama `/api/embeddings`。"""

    def __init__(self) -> None:
        self._settings = get_settings()
        self._style: Literal["openai", "ollama"] = self._settings.embedding_api_style
        self._model = self._settings.embedding_model
        self._timeout = httpx.Timeout(self._settings.embedding_timeout_s)

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(timeout=self._timeout)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=0.5, min=0.5, max=8),
        reraise=True,
    )
    async def _post_openai(self, client: httpx.AsyncClient, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        resp = await client.post(url, json=payload)
        resp.raise_for_status()
        return resp.json()

    async def _encode_openai(self, texts: list[str]) -> list[list[float]]:
        base = self._settings.embedding_base_url.rstrip("/")
        url = f"{base}/embeddings"
        payload = {"model": self._model, "input": texts}
        async with self._client() as client:
            data = await self._post_openai(client, url, payload)
            items = sorted(data.get("data", []), key=lambda x: x.get("index", 0))
            vectors = [item["embedding"] for item in items]
            if len(vectors) != len(texts):
                raise ValueError("嵌入服务返回条数与输入不一致")
            return [_l2_normalize(list(map(float, v))) for v in vectors]

    async def _encode_ollama_one(self, client: httpx.AsyncClient, text: str) -> list[float]:
        base = self._settings.embedding_base_url.rstrip("/")
        url = f"{base}/api/embeddings"
        payload = {"model": self._model, "prompt": text}
        resp = await client.post(url, json=payload)
        resp.raise_for_status()
        emb = resp.json().get("embedding")
        if not emb:
            raise ValueError("Ollama 返回无 embedding 字段")
        return _l2_normalize(list(map(float, emb)))

    async def _encode_ollama(self, texts: list[str]) -> list[list[float]]:
        sem = asyncio.Semaphore(self._settings.ollama_max_concurrent)

        async def one(t: str) -> list[float]:
            async with sem:
                async with self._client() as client:
                    return await self._encode_ollama_one(client, t)

        return await asyncio.gather(*(one(t) for t in texts))

    async def encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            if self._style == "openai":
                return await self._encode_openai(texts)
            return await self._encode_ollama(texts)
        except Exception:
            record_backend_error("embedding")
            raise
