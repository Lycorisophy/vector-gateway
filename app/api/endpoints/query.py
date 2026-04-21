from fastapi import APIRouter

from app.api.endpoints.search import execute_vector_search
from app.core.models import QueryRequest, QueryResponse, QuerySnippet, SearchRequest

router = APIRouter()

_SNIPPET_MAX = 512


@router.post("/query", response_model=QueryResponse)
async def rag_query(req: QueryRequest) -> QueryResponse:
    """检索并拼接上下文字符串，供上层 LLM 使用。"""
    sreq = SearchRequest(
        query=req.query,
        top_k=req.top_k,
        target=req.target,
        filters=req.filters,
        milvus_expr=req.milvus_expr,
        category_exact=req.category_exact,
        category_in=req.category_in,
        created_at_gte=req.created_at_gte,
        created_at_lte=req.created_at_lte,
    )
    sres = await execute_vector_search(sreq)
    snippets: list[QuerySnippet] = []
    for h in sres.hits:
        t = h.text or ""
        if len(t) > _SNIPPET_MAX:
            t = t[: _SNIPPET_MAX - 1] + "…"
        snippets.append(
            QuerySnippet(
                id=h.id,
                score=h.score,
                text=t,
                doc_id=h.doc_id,
                title=h.title,
                metadata=h.metadata,
            )
        )
    parts: list[str] = []
    total = 0
    for i, h in enumerate(sres.hits, start=1):
        block = f"[{i}] (score={h.score:.4f})\n{h.text}\n"
        if total + len(block) > req.max_chars:
            break
        parts.append(block)
        total += len(block)
    ctx = "\n".join(parts).strip()
    rerank_msg = ""
    if req.rerank:
        rerank_msg = "cross-encoder 重排尚未接入，已忽略 rerank=true"
    return QueryResponse(
        context=ctx,
        hits=sres.hits,
        snippets=snippets,
        rerank_requested=req.rerank,
        rerank_applied=False,
        rerank_message=rerank_msg,
    )
