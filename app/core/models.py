from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class DocumentRequest(BaseModel):
    text: str = Field(..., description="待索引的全文（切块后写入）")
    title: str = Field("", description="标题/摘要，便于关键词与 ES BM25")
    doc_id: Optional[str] = Field(None, description="逻辑文档 ID；为空则自动生成")
    category: str = Field("", description="类目，用于过滤")
    created_at: Optional[int] = Field(
        None,
        description="创建时间 Unix 毫秒时间戳；为空则使用当前时间",
    )
    metadata: Optional[dict[str, Any]] = Field(
        None,
        description="附加 JSON，写入 ES metadata；与 Milvus 标量字段合并时后者优先同名键",
    )
    target: Literal["milvus", "es", "both"] = "both"


class IndexResponse(BaseModel):
    status: str = "success"
    chunks_created: int = 0
    ids: list[str] = Field(default_factory=list)
    doc_id: str = Field("", description="本次索引使用的文档 ID")


class SearchRequest(BaseModel):
    query: str = Field(..., description="自然语言查询")
    top_k: int = Field(10, ge=1, le=200)
    target: Literal["milvus", "es", "both"] = "both"
    filters: Optional[dict[str, Any]] = Field(
        None,
        description="Elasticsearch 侧 knn.filter 的查询 DSL",
    )
    milvus_expr: Optional[str] = Field(
        None,
        description=(
            "Milvus 布尔过滤表达式，例如："
            "`category == \"news\"` 或 `created_at > 1700000000000`。"
            "与向量检索同时生效。"
        ),
    )


class SearchHit(BaseModel):
    id: str
    text: str
    score: float
    source: Literal["milvus", "es"]
    metadata: Optional[dict[str, Any]] = None
    title: Optional[str] = None
    doc_id: Optional[str] = None
    category: Optional[str] = None
    created_at: Optional[int] = None


class SearchResponse(BaseModel):
    hits: list[SearchHit] = Field(default_factory=list)
