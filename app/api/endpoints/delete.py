import asyncio

from fastapi import APIRouter, Request

from app.core.models import DeleteRequest, DeleteResponse
from app.deps import es_client, milvus_client
from app.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()


@router.post("/delete", response_model=DeleteResponse)
async def delete_documents(request: Request, req: DeleteRequest) -> DeleteResponse:
    if req.chunk_ids:
        ids = [str(x) for x in req.chunk_ids if str(x).strip()]
        if req.target in ("milvus", "both"):
            await milvus_client.delete(ids)
        if req.target in ("es", "both"):
            await es_client.delete(ids)
        rid = getattr(request.state, "request_id", "-")
        logger.info("delete ok mode=chunk_ids affected=%s rid=%s", len(ids), rid)
        return DeleteResponse(status="success", mode="chunk_ids", affected=len(ids))

    doc_id = (req.doc_id or "").strip()

    tasks = []
    if req.target in ("milvus", "both"):
        tasks.append(milvus_client.delete_by_doc_id(doc_id))
    if req.target in ("es", "both"):
        tasks.append(es_client.delete_by_doc_id(doc_id))
    if tasks:
        await asyncio.gather(*tasks)
    rid = getattr(request.state, "request_id", "-")
    logger.info("delete ok mode=doc_id doc_id=%s rid=%s", doc_id, rid)
    return DeleteResponse(status="success", mode="doc_id", affected=None, doc_id=doc_id)
