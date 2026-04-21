import asyncio
import uuid
from typing import Any

from fastapi import APIRouter, HTTPException, Request

from app.api.endpoints.index import run_index
from app.core.models import DocumentRequest, IndexResponse, JobStatus
from app.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()

_jobs: dict[str, dict[str, Any]] = {}


async def _run_index_job(job_id: str, req: DocumentRequest) -> None:
    _jobs[job_id]["status"] = "running"
    try:
        result = await run_index(req)
        _jobs[job_id] = {
            "status": "completed",
            "result": result.model_dump(),
            "error": None,
        }
    except Exception as e:
        _jobs[job_id] = {
            "status": "failed",
            "result": None,
            "error": repr(e),
        }


@router.post("/index/async")
async def index_async(request: Request, req: DocumentRequest) -> dict[str, str]:
    """异步索引：立即返回 job_id，通过 GET /v1/jobs/{job_id} 查询状态。"""
    job_id = str(uuid.uuid4())
    _jobs[job_id] = {"status": "pending", "result": None, "error": None}
    asyncio.create_task(_run_index_job(job_id, req))
    rid = getattr(request.state, "request_id", "-")
    logger.info("index_async queued job_id=%s rid=%s", job_id, rid)
    return {"job_id": job_id}


@router.get("/jobs/{job_id}", response_model=JobStatus)
async def get_job(job_id: str) -> JobStatus:
    if job_id not in _jobs:
        raise HTTPException(status_code=404, detail="job 不存在")
    j = _jobs[job_id]
    res: IndexResponse | None = None
    raw = j.get("result")
    if raw:
        res = IndexResponse(**raw)
    return JobStatus(
        job_id=job_id,
        status=j["status"],
        error=j.get("error"),
        result=res,
    )
