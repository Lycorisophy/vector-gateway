import time
import uuid

from fastapi import APIRouter, HTTPException, Request

from app.core.models import DocumentRequest, IndexResponse
from app.deps import chunker, embedder, es_client, milvus_client
from app.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()


async def run_index(req: DocumentRequest) -> IndexResponse:
    """执行单文档索引（供 /v1/index、批量与异步任务复用）。"""
    chunks = chunker.split(req.text)
    if not chunks:
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    embeddings = await embedder.encode(chunks)
    ids = [str(uuid.uuid4()) for _ in chunks]
    doc_id = req.doc_id or str(uuid.uuid4())
    ts = req.created_at if req.created_at is not None else int(time.time() * 1000)

    meta_list: list[dict] = []
    for _ in chunks:
        row: dict = {
            "title": req.title or "",
            "doc_id": doc_id,
            "category": req.category or "",
            "created_at": ts,
        }
        if req.metadata:
            row = {**req.metadata, **row}
        meta_list.append(row)

    if req.target in ("milvus", "both"):
        await milvus_client.insert(ids, chunks, embeddings, meta_list)
    if req.target in ("es", "both"):
        await es_client.insert(ids, chunks, embeddings, meta_list)

    return IndexResponse(
        status="success",
        chunks_created=len(chunks),
        ids=ids,
        doc_id=doc_id,
    )


@router.post("/index", response_model=IndexResponse)
async def index_document(request: Request, req: DocumentRequest) -> IndexResponse:
    res = await run_index(req)
    rid = getattr(request.state, "request_id", "-")
    logger.info("index ok doc_id=%s chunks=%s rid=%s", res.doc_id, res.chunks_created, rid)
    return res
