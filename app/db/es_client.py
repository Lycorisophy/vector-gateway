from typing import Any, Optional

from elasticsearch import AsyncElasticsearch

from app.config import Settings, get_settings
from app.db.base import VectorDBClient
from app.observability.metrics import record_backend_error
from app.tenant_context import get_effective_elasticsearch_index


class ElasticsearchClient(VectorDBClient):
    def __init__(self, settings: Optional[Settings] = None) -> None:
        self._settings = settings or get_settings()
        self._es: AsyncElasticsearch | None = None

    @property
    def index(self) -> str:
        return get_effective_elasticsearch_index(self._settings)

    async def connect(self) -> None:
        self._es = AsyncElasticsearch(
            self._settings.elasticsearch_url,
            request_timeout=self._settings.elasticsearch_request_timeout_s,
        )
        if self._es is None:
            return
        exists = await self._es.indices.exists(index=self.index)
        if not exists:
            dim = self._settings.embedding_dim
            await self._es.indices.create(
                index=self.index,
                mappings={
                    "properties": {
                        "text": {"type": "text"},
                        "title": {
                            "type": "text",
                            "fields": {
                                "raw": {"type": "keyword", "ignore_above": 256},
                            },
                        },
                        "doc_id": {"type": "keyword"},
                        "category": {"type": "keyword"},
                        "created_at": {"type": "long"},
                        "embedding": {
                            "type": "dense_vector",
                            "dims": dim,
                            "index": True,
                            "similarity": "cosine",
                        },
                        "metadata": {"type": "object", "enabled": True},
                    }
                },
            )

    async def close(self) -> None:
        if self._es is not None:
            await self._es.close()
            self._es = None

    def _client(self) -> AsyncElasticsearch:
        if self._es is None:
            raise RuntimeError("Elasticsearch 未连接，请先调用 connect()")
        return self._es

    async def ping(self) -> bool:
        try:
            return bool(await self._client().ping())
        except Exception:
            record_backend_error("elasticsearch")
            raise

    async def insert(
        self,
        ids: list[str],
        texts: list[str],
        embeddings: list[list[float]],
        metadata: Optional[list[dict[str, Any]]] = None,
    ) -> bool:
        es = self._client()
        try:
            for i, chunk_id in enumerate(ids):
                row = (metadata or [{}])[i] if metadata and i < len(metadata) else {}
                if not isinstance(row, dict):
                    row = {}
                title = str(row.get("title", "") or "")
                doc_id = str(row.get("doc_id", "") or "")
                category = str(row.get("category", "") or "")
                ca = row.get("created_at")
                created_at = int(ca) if ca is not None else 0
                extra = {
                    k: v
                    for k, v in row.items()
                    if k not in ("title", "doc_id", "category", "created_at")
                }
                await es.index(
                    index=self.index,
                    id=chunk_id,
                    document={
                        "text": texts[i],
                        "title": title,
                        "doc_id": doc_id,
                        "category": category,
                        "created_at": created_at,
                        "embedding": embeddings[i],
                        "metadata": extra or {},
                    },
                    refresh="wait_for",
                )
        except Exception:
            record_backend_error("elasticsearch")
            raise
        return True

    def _num_candidates(self, top_k: int) -> int:
        mx = self._settings.elasticsearch_knn_num_candidates_max
        mult = self._settings.elasticsearch_knn_num_candidates_multiplier
        return min(mx, max(top_k * mult, top_k))

    async def search(
        self,
        query_embedding: list[float],
        top_k: int = 10,
        filters: Optional[dict[str, Any]] = None,
    ) -> list[dict[str, Any]]:
        es = self._client()
        num_candidates = self._num_candidates(top_k)
        knn: dict[str, Any] = {
            "field": "embedding",
            "query_vector": query_embedding,
            "k": top_k,
            "num_candidates": num_candidates,
        }
        if filters is not None:
            knn["filter"] = filters

        try:
            res = await es.search(
                index=self.index,
                knn=knn,
                size=top_k,
                source=True,
            )
        except Exception:
            record_backend_error("elasticsearch")
            raise
        hits: list[dict[str, Any]] = []
        for hit in res["hits"]["hits"]:
            src = hit.get("_source") or {}
            ca = src.get("created_at")
            hits.append(
                {
                    "id": hit["_id"],
                    "text": src.get("text", ""),
                    "score": float(hit.get("_score") or 0.0),
                    "title": src.get("title"),
                    "doc_id": src.get("doc_id"),
                    "category": src.get("category"),
                    "created_at": int(ca) if ca is not None else None,
                    "metadata": src.get("metadata"),
                }
            )
        return hits

    async def search_knn_with_text_query(
        self,
        query_embedding: list[float],
        query_text: str,
        top_k: int = 10,
        knn_filters: Optional[dict[str, Any]] = None,
        text_fields: Optional[list[str]] = None,
    ) -> list[dict[str, Any]]:
        """单次 search：顶层 knn + query（multi_match），由 ES 合并打分（8.x）。"""
        es = self._client()
        num_candidates = self._num_candidates(top_k)
        knn: dict[str, Any] = {
            "field": "embedding",
            "query_vector": query_embedding,
            "k": top_k,
            "num_candidates": num_candidates,
        }
        if knn_filters is not None:
            knn["filter"] = knn_filters
        flds = text_fields or ["title^2", "text"]
        qbody: dict[str, Any] = {
            "multi_match": {
                "query": query_text,
                "fields": flds,
                "type": "best_fields",
            }
        }
        try:
            res = await es.search(
                index=self.index,
                knn=knn,
                query=qbody,
                size=top_k,
                source=True,
            )
        except Exception:
            record_backend_error("elasticsearch")
            raise
        hits: list[dict[str, Any]] = []
        for hit in res["hits"]["hits"]:
            src = hit.get("_source") or {}
            ca = src.get("created_at")
            hits.append(
                {
                    "id": hit["_id"],
                    "text": src.get("text", ""),
                    "score": float(hit.get("_score") or 0.0),
                    "title": src.get("title"),
                    "doc_id": src.get("doc_id"),
                    "category": src.get("category"),
                    "created_at": int(ca) if ca is not None else None,
                    "metadata": src.get("metadata"),
                }
            )
        return hits

    async def delete(self, ids: list[str]) -> bool:
        if not ids:
            return True
        es = self._client()
        try:
            await es.delete_by_query(
                index=self.index,
                query={"ids": {"values": ids}},
                refresh=True,
            )
        except Exception:
            record_backend_error("elasticsearch")
            raise
        return True

    async def delete_by_doc_id(self, doc_id: str) -> bool:
        if not doc_id:
            return True
        es = self._client()
        try:
            await es.delete_by_query(
                index=self.index,
                query={"term": {"doc_id": doc_id}},
                refresh=True,
            )
        except Exception:
            record_backend_error("elasticsearch")
            raise
        return True

    async def bulk_index(
        self,
        ids: list[str],
        texts: list[str],
        embeddings: list[list[float]],
        metadata: Optional[list[dict[str, Any]]] = None,
    ) -> bool:
        from elasticsearch.helpers import async_bulk

        es = self._client()
        actions: list[dict[str, Any]] = []
        for i, chunk_id in enumerate(ids):
            row = (metadata or [{}])[i] if metadata and i < len(metadata) else {}
            if not isinstance(row, dict):
                row = {}
            title = str(row.get("title", "") or "")
            doc_id = str(row.get("doc_id", "") or "")
            category = str(row.get("category", "") or "")
            ca = row.get("created_at")
            created_at = int(ca) if ca is not None else 0
            extra = {
                k: v
                for k, v in row.items()
                if k not in ("title", "doc_id", "category", "created_at")
            }
            actions.append(
                {
                    "_op_type": "index",
                    "_index": self.index,
                    "_id": chunk_id,
                    "_source": {
                        "text": texts[i],
                        "title": title,
                        "doc_id": doc_id,
                        "category": category,
                        "created_at": created_at,
                        "embedding": embeddings[i],
                        "metadata": extra or {},
                    },
                }
            )
        try:
            success, failed = await async_bulk(es, actions, refresh="wait_for")
        except Exception:
            record_backend_error("elasticsearch")
            raise
        if isinstance(failed, list) and failed:
            raise RuntimeError(f"Elasticsearch bulk 失败 {len(failed)} 条: {failed[:2]}")
        _ = success
        return True

    async def search_text_bm25(
        self,
        query_text: str,
        top_k: int,
        fields: Optional[list[str]] = None,
    ) -> list[dict[str, Any]]:
        """仅关键词检索（BM25），用于与 knn 结果做 RRF 融合。"""
        es = self._client()
        flds = fields or ["title^2", "text"]
        try:
            res = await es.search(
                index=self.index,
                query={
                    "multi_match": {
                        "query": query_text,
                        "fields": flds,
                        "type": "best_fields",
                    }
                },
                size=top_k,
                source=True,
            )
        except Exception:
            record_backend_error("elasticsearch")
            raise
        hits: list[dict[str, Any]] = []
        for hit in res["hits"]["hits"]:
            src = hit.get("_source") or {}
            ca = src.get("created_at")
            hits.append(
                {
                    "id": hit["_id"],
                    "text": src.get("text", ""),
                    "score": float(hit.get("_score") or 0.0),
                    "title": src.get("title"),
                    "doc_id": src.get("doc_id"),
                    "category": src.get("category"),
                    "created_at": int(ca) if ca is not None else None,
                    "metadata": src.get("metadata"),
                }
            )
        return hits
