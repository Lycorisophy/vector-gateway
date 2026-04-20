import asyncio
from typing import Any, Literal

from fastapi import APIRouter, HTTPException

from app.core.milvus_expr import build_structured_expr, combine_milvus_expr
from app.core.models import HybridSearchRequest, SearchHit, SearchRequest, SearchResponse
from app.core.rrf import rrf_merge_by_id
from app.deps import embedder, es_client, milvus_client

router = APIRouter()

_RRF_K = 60


def _raw_to_hit(h: dict[str, Any], source: Literal["milvus", "es"]) -> SearchHit:
    ca = h.get("created_at")
    return SearchHit(
        id=h["id"],
        text=h.get("text", ""),
        score=float(h.get("score", 0.0)),
        source=source,
        metadata=h.get("metadata"),
        title=h.get("title"),
        doc_id=h.get("doc_id"),
        category=h.get("category"),
        created_at=int(ca) if ca is not None else None,
    )


def _rrf_merge(
    milvus_hits: list[dict[str, Any]],
    es_hits: list[dict[str, Any]],
    top_k: int,
) -> list[SearchHit]:
    scores: dict[str, float] = {}
    text_by_id: dict[str, str] = {}
    row_by_id: dict[str, dict[str, Any]] = {}
    source_by_id: dict[str, str] = {}

    for rank, h in enumerate(milvus_hits):
        cid = h["id"]
        rrf = 1.0 / (_RRF_K + rank + 1)
        scores[cid] = scores.get(cid, 0.0) + rrf
        text_by_id.setdefault(cid, h.get("text", ""))
        row_by_id[cid] = {**h, "id": cid}
        source_by_id.setdefault(cid, "milvus")

    for rank, h in enumerate(es_hits):
        cid = h["id"]
        rrf = 1.0 / (_RRF_K + rank + 1)
        scores[cid] = scores.get(cid, 0.0) + rrf
        text_by_id[cid] = h.get("text", text_by_id.get(cid, ""))
        row_by_id[cid] = {**h, "id": cid}
        source_by_id[cid] = "es"

    ordered = sorted(scores.items(), key=lambda x: -x[1])[:top_k]
    out: list[SearchHit] = []
    for cid, sc in ordered:
        src: Any = source_by_id.get(cid, "milvus")
        if src not in ("milvus", "es"):
            src = "milvus"
        base = row_by_id.get(cid, {"id": cid, "text": text_by_id.get(cid, "")})
        merged = {**base, "score": sc}
        out.append(_raw_to_hit(merged, src))
    return out


def _milvus_filters_from_request(req: SearchRequest) -> dict[str, Any] | None:
    structured = build_structured_expr(
        req.category_exact,
        req.category_in,
        req.created_at_gte,
        req.created_at_lte,
    )
    expr_final = combine_milvus_expr(structured, req.milvus_expr)
    if expr_final:
        return {"expr": expr_final}
    return None


async def execute_vector_search(req: SearchRequest) -> SearchResponse:
    """供 /v1/search 与 /v1/query 复用。"""
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    q_emb = (await embedder.encode([req.query.strip()]))[0]
    milvus_filters = _milvus_filters_from_request(req)

    if req.target == "milvus":
        raw = await milvus_client.search(q_emb, req.top_k, milvus_filters)
        return SearchResponse(hits=[_raw_to_hit(h, "milvus") for h in raw])

    if req.target == "es":
        raw = await es_client.search(q_emb, req.top_k, req.filters)
        return SearchResponse(hits=[_raw_to_hit(h, "es") for h in raw])

    m_raw, e_raw = await asyncio.gather(
        milvus_client.search(q_emb, req.top_k, milvus_filters),
        es_client.search(q_emb, req.top_k, req.filters),
    )
    merged = _rrf_merge(m_raw, e_raw, req.top_k)
    return SearchResponse(hits=merged)


@router.post("/search", response_model=SearchResponse)
async def search_documents(req: SearchRequest) -> SearchResponse:
    return await execute_vector_search(req)


@router.post("/search/hybrid", response_model=SearchResponse)
async def search_hybrid(req: HybridSearchRequest) -> SearchResponse:
    """Elasticsearch：dense_vector knn 与 BM25 multi_match 的 RRF 融合。"""
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    q = req.query.strip()
    q_emb = (await embedder.encode([q]))[0]

    knn_hits, bm25_hits = await asyncio.gather(
        es_client.search(q_emb, req.top_k, req.knn_filters),
        es_client.search_text_bm25(q, req.top_k, req.text_fields),
    )

    if not req.use_rrf:
        return SearchResponse(hits=[_raw_to_hit(h, "es") for h in knn_hits])

    merged = rrf_merge_by_id(
        knn_hits,
        bm25_hits,
        req.top_k,
        rank_constant=req.rrf_rank_constant,
    )
    return SearchResponse(hits=[_raw_to_hit(h, "es") for h in merged])
