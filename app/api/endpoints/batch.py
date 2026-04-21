import time
import uuid

from fastapi import APIRouter, HTTPException, Request

from app.core.models import BatchIndexRequest, BatchIndexResponse
from app.deps import chunker, embedder, es_client, milvus_client
from app.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()


@router.post("/index/batch", response_model=BatchIndexResponse)
async def index_batch(request: Request, req: BatchIndexRequest) -> BatchIndexResponse:
    all_chunks: list[str] = []
    meta_per_chunk: list[dict] = []
    doc_ids_out: list[str] = []

    for doc in req.documents:
        doc_id = doc.doc_id or str(uuid.uuid4())
        doc_ids_out.append(doc_id)
        ts = doc.created_at if doc.created_at is not None else int(time.time() * 1000)
        chunks = chunker.split(doc.text)
        if not chunks:
            raise HTTPException(
                status_code=400,
                detail=f"文档 doc_id={doc_id} 的 text 切块后为空",
            )
        for _ in chunks:
            row: dict = {
                "title": doc.title or "",
                "doc_id": doc_id,
                "category": doc.category or "",
                "created_at": ts,
            }
            if doc.metadata:
                row = {**doc.metadata, **row}
            meta_per_chunk.append(row)
        all_chunks.extend(chunks)

    embeddings = await embedder.encode(all_chunks)
    ids = [str(uuid.uuid4()) for _ in all_chunks]

    if req.target in ("milvus", "both"):
        await milvus_client.insert(ids, all_chunks, embeddings, meta_per_chunk)
    if req.target in ("es", "both"):
        await es_client.bulk_index(ids, all_chunks, embeddings, meta_per_chunk)

    rid = getattr(request.state, "request_id", "-")
    logger.info(
        "batch_index ok docs=%s chunks=%s doc_ids=%s rid=%s",
        len(req.documents),
        len(all_chunks),
        doc_ids_out,
        rid,
    )
    return BatchIndexResponse(
        status="success",
        documents_indexed=len(req.documents),
        chunks_created=len(all_chunks),
        doc_ids=doc_ids_out,
    )
