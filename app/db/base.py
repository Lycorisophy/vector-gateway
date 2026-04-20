from abc import ABC, abstractmethod
from typing import Any, Optional


class VectorDBClient(ABC):
    @abstractmethod
    async def insert(
        self,
        ids: list[str],
        texts: list[str],
        embeddings: list[list[float]],
        metadata: Optional[list[dict[str, Any]]] = None,
    ) -> bool:
        pass

    @abstractmethod
    async def search(
        self,
        query_embedding: list[float],
        top_k: int = 10,
        filters: Optional[dict[str, Any]] = None,
    ) -> list[dict[str, Any]]:
        pass

    @abstractmethod
    async def delete(self, ids: list[str]) -> bool:
        pass
