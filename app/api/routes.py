from fastapi import APIRouter

from app.api.endpoints import index, search

api_router = APIRouter()
api_router.include_router(index.router, tags=["index"])
api_router.include_router(search.router, tags=["search"])
