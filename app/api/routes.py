from fastapi import APIRouter

from app.api.endpoints import batch, delete, index, jobs, query, search

api_router = APIRouter()
api_router.include_router(index.router, tags=["index"])
api_router.include_router(batch.router, tags=["batch"])
api_router.include_router(jobs.router, tags=["jobs"])
api_router.include_router(delete.router, tags=["delete"])
api_router.include_router(search.router, tags=["search"])
api_router.include_router(query.router, tags=["query"])
