import time
import uuid

from fastapi import APIRouter, HTTPException

from app.core.models import DocumentRequest, IndexResponse
from app.deps import chunker, embedder, es_client, milvus_client

router = APIRouter()


@router.post("/index", response_model=IndexResponse)
async def index_document(req: DocumentRequest) -> IndexResponse:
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
