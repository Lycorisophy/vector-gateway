import asyncio
from typing import Any, Optional

from pymilvus import (
    Collection,
    CollectionSchema,
    DataType,
    FieldSchema,
    connections,
    utility,
)

from app.config import Settings, get_settings
from app.db.base import VectorDBClient
from app.utils.logger import get_logger

logger = get_logger(__name__)


def _sync_connect(settings: Settings) -> None:
    kw: dict[str, Any] = {
        "alias": "default",
        "host": settings.milvus_host,
        "port": str(settings.milvus_port),
    }
    if settings.milvus_user:
        kw["user"] = settings.milvus_user
    if settings.milvus_password:
        kw["password"] = settings.milvus_password
    connections.connect(**kw)


def _sync_disconnect() -> None:
    connections.disconnect("default")


def _embedding_index_params(settings: Settings) -> dict[str, Any]:
    return {
        "index_type": "IVF_FLAT",
        "metric_type": settings.milvus_metric_type,
        "params": {"nlist": int(settings.milvus_nlist)},
    }


def _embedding_index_exists(collection_name: str) -> bool:
    """检查 embedding 字段是否已有向量索引（Milvus 要求检索前必须建索引）。"""
    try:
        names = utility.list_indexes(collection_name, field_name="embedding")
    except Exception:
        return False
    return bool(names)


def _ensure_embedding_index(col: Collection, settings: Settings, name: str) -> None:
    if _embedding_index_exists(name):
        return
    logger.warning(
        "集合 %s 的 embedding 字段尚无向量索引，正在创建 IVF_FLAT（metric=%s, nlist=%s）",
        name,
        settings.milvus_metric_type,
        settings.milvus_nlist,
    )
    try:
        col.release()
    except Exception:
        pass
    col.create_index(
        field_name="embedding",
        index_params=_embedding_index_params(settings),
    )


def _ensure_collection_sync(settings: Settings) -> Collection:
    name = settings.milvus_collection
    dim = settings.embedding_dim
    metric = settings.milvus_metric_type
    nlist = settings.milvus_nlist
    index_params = _embedding_index_params(settings)

    if utility.has_collection(name):
        col = Collection(name)
        _ensure_embedding_index(col, settings, name)
        col.load()
        return col

    fields = [
        FieldSchema(
            name="id",
            dtype=DataType.VARCHAR,
            is_primary=True,
            auto_id=False,
            max_length=64,
        ),
        FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535),
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=dim),
        FieldSchema(name="title", dtype=DataType.VARCHAR, max_length=2048),
        FieldSchema(name="doc_id", dtype=DataType.VARCHAR, max_length=128),
        FieldSchema(name="created_at", dtype=DataType.INT64),
        FieldSchema(name="category", dtype=DataType.VARCHAR, max_length=128),
    ]
    schema = CollectionSchema(fields=fields, description="Vector Gateway chunks (IVF_FLAT + COSINE)")
    col = Collection(name, schema)
    col.create_index(field_name="embedding", index_params=index_params)
    col.load()
    logger.info(
        "已创建并加载 Milvus 集合: %s (IVF_FLAT, metric=%s, nlist=%s)",
        name,
        metric,
        nlist,
    )
    return col


def _meta_row(meta: Optional[list[dict[str, Any]]], i: int) -> dict[str, Any]:
    if meta and i < len(meta) and isinstance(meta[i], dict):
        return meta[i]
    return {}


class MilvusClient(VectorDBClient):
    def __init__(self, settings: Optional[Settings] = None) -> None:
        self._settings = settings or get_settings()
        self._collection: Collection | None = None

    async def connect(self) -> None:
        await asyncio.to_thread(_sync_connect, self._settings)
        self._collection = await asyncio.to_thread(_ensure_collection_sync, self._settings)

    async def disconnect(self) -> None:
        await asyncio.to_thread(_sync_disconnect)
        self._collection = None

    def _require_collection(self) -> Collection:
        if self._collection is None:
            raise RuntimeError("Milvus 未连接，请先调用 connect()")
        return self._collection

    def _insert_sync(
        self,
        ids: list[str],
        texts: list[str],
        embeddings: list[list[float]],
        metadata: Optional[list[dict[str, Any]]],
    ) -> None:
        col = self._require_collection()
        titles: list[str] = []
        doc_ids: list[str] = []
        created_ats: list[int] = []
        categories: list[str] = []
        for i in range(len(ids)):
            row = _meta_row(metadata, i)
            titles.append(str(row.get("title", "") or "")[:2048])
            doc_ids.append(str(row.get("doc_id", "") or "")[:128])
            ca = row.get("created_at")
            if ca is None:
                created_ats.append(0)
            else:
                created_ats.append(int(ca))
            categories.append(str(row.get("category", "") or "")[:128])

        col.insert(
            [ids, texts, embeddings, titles, doc_ids, created_ats, categories]
        )
        col.flush()

    def _search_sync(
        self,
        query_embedding: list[float],
        top_k: int,
        filters: Optional[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        col = self._require_collection()
        expr = None
        if filters and isinstance(filters, dict):
            expr = filters.get("expr") or filters.get("milvus_expr")

        nprobe = min(self._settings.milvus_nprobe, self._settings.milvus_nlist)
        nprobe = max(1, nprobe)

        search_params = {
            "metric_type": self._settings.milvus_metric_type,
            "params": {"nprobe": int(nprobe)},
        }
        results = col.search(
            data=[query_embedding],
            anns_field="embedding",
            param=search_params,
            limit=top_k,
            expr=expr,
            output_fields=["id", "text", "title", "doc_id", "created_at", "category"],
        )
        hits: list[dict[str, Any]] = []
        for hit in results[0]:
            hid = hit.get("id")
            text = hit.get("text") or ""
            # pymilvus Hit.get 仅支持单参数 key，不能用 .get("distance", 0.0)
            _dist = hit.get("distance")
            dist = float(_dist) if _dist is not None else 0.0
            hits.append(
                {
                    "id": hid,
                    "text": text,
                    "score": dist,
                    "title": hit.get("title") or None,
                    "doc_id": hit.get("doc_id") or None,
                    "created_at": hit.get("created_at"),
                    "category": hit.get("category") or None,
                    "metadata": None,
                }
            )
        return hits

    def _delete_sync(self, ids: list[str]) -> None:
        if not ids:
            return
        col = self._require_collection()
        escaped = [i.replace("\\", "\\\\").replace("'", "\\'") for i in ids]
        expr = "id in [" + ", ".join(f"'{e}'" for e in escaped) + "]"
        col.delete(expr)

    async def insert(
        self,
        ids: list[str],
        texts: list[str],
        embeddings: list[list[float]],
        metadata: Optional[list[dict[str, Any]]] = None,
    ) -> bool:
        await asyncio.to_thread(self._insert_sync, ids, texts, embeddings, metadata)
        return True

    async def search(
        self,
        query_embedding: list[float],
        top_k: int = 10,
        filters: Optional[dict[str, Any]] = None,
    ) -> list[dict[str, Any]]:
        return await asyncio.to_thread(
            self._search_sync, query_embedding, top_k, filters
        )

    async def delete(self, ids: list[str]) -> bool:
        await asyncio.to_thread(self._delete_sync, ids)
        return True

    def _delete_by_doc_id_sync(self, doc_id: str) -> None:
        if not doc_id:
            return
        col = self._require_collection()
        esc = doc_id.replace("\\", "\\\\").replace("'", "\\'")
        col.delete(expr=f"doc_id == '{esc}'")

    async def delete_by_doc_id(self, doc_id: str) -> bool:
        await asyncio.to_thread(self._delete_by_doc_id_sync, doc_id)
        return True

    def _ping_sync(self) -> None:
        _ = utility.list_collections(5.0)

    async def ping(self) -> bool:
        await asyncio.to_thread(self._ping_sync)
        return True
