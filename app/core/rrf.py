"""倒数排名融合（RRF），用于合并两路检索结果。"""

from __future__ import annotations

from typing import Any, Optional


def rrf_merge_by_id(
    list_a: list[dict[str, Any]],
    list_b: list[dict[str, Any]],
    top_k: int,
    rank_constant: int = 60,
    id_key: str = "id",
) -> list[dict[str, Any]]:
    scores: dict[str, float] = {}
    row: dict[str, dict[str, Any]] = {}

    for rank, h in enumerate(list_a):
        cid = str(h[id_key])
        rrf = 1.0 / (rank_constant + rank + 1)
        scores[cid] = scores.get(cid, 0.0) + rrf
        row[cid] = dict(h)

    for rank, h in enumerate(list_b):
        cid = str(h[id_key])
        rrf = 1.0 / (rank_constant + rank + 1)
        scores[cid] = scores.get(cid, 0.0) + rrf
        row[cid] = dict(h)

    ordered = sorted(scores.items(), key=lambda x: -x[1])[:top_k]
    out: list[dict[str, Any]] = []
    for cid, sc in ordered:
        merged = {**row.get(cid, {id_key: cid}), "score": sc}
        out.append(merged)
    return out
