from fastapi import APIRouter

from app.core.models import QueryRequest, QueryResponse, SearchRequest
from app.api.endpoints.search import execute_vector_search

router = APIRouter()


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
    parts: list[str] = []
    total = 0
    for i, h in enumerate(sres.hits, start=1):
        block = f"[{i}] (score={h.score:.4f})\n{h.text}\n"
        if total + len(block) > req.max_chars:
            break
        parts.append(block)
        total += len(block)
    ctx = "\n".join(parts).strip()
    return QueryResponse(context=ctx, hits=sres.hits)
