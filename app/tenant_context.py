"""按请求解析租户对应的 ES 索引名与 Milvus 集合名（ContextVar）。"""

from __future__ import annotations

from contextvars import ContextVar, Token
from typing import Optional

from app.config import Settings

_es_index_override: ContextVar[Optional[str]] = ContextVar("es_index_override", default=None)
_milvus_collection_override: ContextVar[Optional[str]] = ContextVar(
    "milvus_collection_override",
    default=None,
)


def get_effective_elasticsearch_index(settings: Settings) -> str:
    v = _es_index_override.get()
    return v if v else settings.elasticsearch_index


def get_effective_milvus_collection(settings: Settings) -> str:
    v = _milvus_collection_override.get()
    return v if v else settings.milvus_collection


def resolve_tenant_resources(
    settings: Settings,
    tenant_id: Optional[str],
) -> tuple[Optional[str], Optional[str]]:
    tid = (tenant_id or "").strip()
    if not tid:
        return None, None
    es_idx: Optional[str] = None
    mil_col: Optional[str] = None
    tpl_es = (settings.elasticsearch_index_template or "").strip()
    if tpl_es:
        es_idx = tpl_es.replace("{tenant}", tid) if "{tenant}" in tpl_es else tpl_es
    tpl_mv = (settings.milvus_collection_template or "").strip()
    if tpl_mv:
        mil_col = tpl_mv.replace("{tenant}", tid) if "{tenant}" in tpl_mv else tpl_mv
    return es_idx, mil_col


def apply_tenant_tokens(
    es_index: Optional[str],
    milvus_collection: Optional[str],
) -> list[tuple[ContextVar[Optional[str]], Token[Optional[str]]]]:
    tokens: list[tuple[ContextVar[Optional[str]], Token[Optional[str]]]] = []
    if es_index:
        tokens.append((_es_index_override, _es_index_override.set(es_index)))
    if milvus_collection:
        tokens.append(
            (_milvus_collection_override, _milvus_collection_override.set(milvus_collection))
        )
    return tokens


def reset_tenant_tokens(
    tokens: list[tuple[ContextVar[Optional[str]], Token[Optional[str]]]],
) -> None:
    for var, tok in reversed(tokens):
        var.reset(tok)
