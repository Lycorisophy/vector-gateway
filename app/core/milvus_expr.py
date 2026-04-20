"""将结构化过滤条件安全拼接为 Milvus 布尔表达式（仅用于受控字段）。"""

from __future__ import annotations

from typing import Optional


def _esc_varchar(s: str) -> str:
    return s.replace("\\", "\\\\").replace("'", "\\'")


def build_structured_expr(
    category_exact: Optional[str] = None,
    category_in: Optional[list[str]] = None,
    created_at_gte: Optional[int] = None,
    created_at_lte: Optional[int] = None,
) -> Optional[str]:
    parts: list[str] = []
    if category_exact is not None and category_exact.strip():
        parts.append(f"category == '{_esc_varchar(category_exact.strip())}'")
    if category_in:
        esc = [_esc_varchar(c.strip()) for c in category_in if c and str(c).strip()]
        if esc:
            inner = ", ".join(f"'{x}'" for x in esc)
            parts.append(f"category in [{inner}]")
    if created_at_gte is not None:
        parts.append(f"created_at >= {int(created_at_gte)}")
    if created_at_lte is not None:
        parts.append(f"created_at <= {int(created_at_lte)}")
    if not parts:
        return None
    return " and ".join(parts)


def combine_milvus_expr(
    structured: Optional[str],
    manual: Optional[str],
) -> Optional[str]:
    s = (structured or "").strip() or None
    m = (manual or "").strip() or None
    if s and m:
        return f"({s}) and ({m})"
    return s or m
