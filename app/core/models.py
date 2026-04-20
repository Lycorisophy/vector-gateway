from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, model_validator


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
    category_exact: Optional[str] = Field(None, description="与 milvus_expr 合并：精确类目")
    category_in: Optional[list[str]] = Field(None, description="类目 in 列表")
    created_at_gte: Optional[int] = Field(None, description="创建时间下限（毫秒）")
    created_at_lte: Optional[int] = Field(None, description="创建时间上限（毫秒）")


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


class DeleteRequest(BaseModel):
    doc_id: Optional[str] = Field(None, description="删除该逻辑文档下全部 chunk")
    chunk_ids: Optional[list[str]] = Field(None, description="按 chunk 主键删除")
    target: Literal["milvus", "es", "both"] = "both"

    @model_validator(mode="after")
    def one_delete_mode(self) -> "DeleteRequest":
        cid = (self.doc_id or "").strip()
        cks = self.chunk_ids if self.chunk_ids is not None else []
        has_doc = bool(cid)
        has_chunks = len(cks) > 0
        if has_doc == has_chunks:
            raise ValueError(
                "必须且只能指定 doc_id 或 chunk_ids 之一（按 chunk 删除时列表不能为空）"
            )
        if has_chunks and any(not str(x).strip() for x in cks):
            raise ValueError("chunk_ids 不能包含空字符串")
        return self


class DeleteResponse(BaseModel):
    status: str = "success"
    mode: Literal["doc_id", "chunk_ids"]
    affected: Optional[int] = Field(None, description="chunk_ids 模式下的条数")
    doc_id: Optional[str] = None


class HybridSearchRequest(BaseModel):
    """仅 Elasticsearch：BM25 与 dense_vector knn 结果 RRF 融合。"""

    query: str = Field(..., description="同一字符串用于嵌入与全文检索")
    top_k: int = Field(10, ge=1, le=200)
    text_fields: Optional[list[str]] = Field(
        None,
        description="multi_match 字段，默认 [\"title^2\", \"text\"]",
    )
    use_rrf: bool = True
    rrf_rank_constant: int = Field(60, ge=1, le=200)
    knn_filters: Optional[dict[str, Any]] = Field(
        None,
        description="附加到 knn 的 filter DSL",
    )


class BatchDocumentItem(BaseModel):
    text: str
    title: str = ""
    doc_id: Optional[str] = None
    category: str = ""
    created_at: Optional[int] = None
    metadata: Optional[dict[str, Any]] = None


class BatchIndexRequest(BaseModel):
    documents: list[BatchDocumentItem] = Field(..., min_length=1)
    target: Literal["milvus", "es", "both"] = "both"


class BatchIndexResponse(BaseModel):
    status: str = "success"
    documents_indexed: int = 0
    chunks_created: int = 0
    doc_ids: list[str] = Field(default_factory=list)


class JobStatus(BaseModel):
    job_id: str
    status: Literal["pending", "running", "completed", "failed"]
    error: Optional[str] = None
    result: Optional[IndexResponse] = None


class QueryRequest(BaseModel):
    """RAG：检索并拼接上下文字符串。"""

    query: str
    top_k: int = Field(5, ge=1, le=50)
    target: Literal["milvus", "es", "both"] = "both"
    max_chars: int = Field(8000, ge=500, le=100000)
    milvus_expr: Optional[str] = None
    filters: Optional[dict[str, Any]] = None
    category_exact: Optional[str] = None
    category_in: Optional[list[str]] = None
    created_at_gte: Optional[int] = None
    created_at_lte: Optional[int] = None


class QueryResponse(BaseModel):
    context: str = ""
    hits: list[SearchHit] = Field(default_factory=list)
