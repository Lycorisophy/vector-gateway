import asyncio

from fastapi import APIRouter, HTTPException

from app.core.models import DeleteRequest, DeleteResponse
from app.deps import es_client, milvus_client

router = APIRouter()


@router.post("/delete", response_model=DeleteResponse)
async def delete_documents(req: DeleteRequest) -> DeleteResponse:
    if req.chunk_ids:
        ids = [str(x) for x in req.chunk_ids if str(x).strip()]
        if req.target in ("milvus", "both"):
            await milvus_client.delete(ids)
        if req.target in ("es", "both"):
            await es_client.delete(ids)
        return DeleteResponse(status="success", mode="chunk_ids", affected=len(ids))

    doc_id = (req.doc_id or "").strip()

    tasks = []
    if req.target in ("milvus", "both"):
        tasks.append(milvus_client.delete_by_doc_id(doc_id))
    if req.target in ("es", "both"):
        tasks.append(es_client.delete_by_doc_id(doc_id))
    if tasks:
        await asyncio.gather(*tasks)
    return DeleteResponse(status="success", mode="doc_id", affected=None, doc_id=doc_id)
