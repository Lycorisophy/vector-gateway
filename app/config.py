from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Vector Gateway"
    app_version: str = "0.1.0"
    log_level: str = "INFO"

    chunk_size: int = 512
    chunk_overlap: int = 64

    milvus_host: str = "127.0.0.1"
    milvus_port: int = 19530
    milvus_user: str = ""
    milvus_password: str = ""
    milvus_collection: str = "vector_gateway_chunks"
    # IVF_FLAT 使用 nlist；检索用 nprobe（需 ≤ nlist）
    milvus_nlist: int = 1024
    milvus_nprobe: int = 16
    # Milvus 度量：余弦用 COSINE（勿写成 COS）
    milvus_metric_type: str = "COSINE"

    elasticsearch_url: str = "http://127.0.0.1:9200"
    elasticsearch_index: str = "vector_gateway_chunks2"
    elasticsearch_request_timeout_s: float = 60.0
    # knn num_candidates：min(上限, max(top_k * 倍数, top_k))
    elasticsearch_knn_num_candidates_max: int = 400
    elasticsearch_knn_num_candidates_multiplier: int = 20
    # 多租户：非空时按请求头替换 {tenant}；索引须已存在或由运维预建
    elasticsearch_index_template: str = ""
    milvus_collection_template: str = ""
    tenant_id_header: str = "X-Tenant-ID"
    # 逗号分隔的合法 API Key；为空则不校验
    api_keys: str = ""
    api_key_header: str = "X-API-Key"

    embedding_base_url: str = "http://127.0.0.1:11434/v1"
    embedding_model: str = "qwen3-embedding:8b"
    embedding_dim: int = 4096
    embedding_api_style: Literal["openai", "ollama"] = "openai"
    embedding_timeout_s: float = 120.0
    embedding_max_retries: int = 3
    ollama_max_concurrent: int = 8


@lru_cache
def get_settings() -> Settings:
    return Settings()
