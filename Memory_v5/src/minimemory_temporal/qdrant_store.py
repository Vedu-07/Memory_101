from __future__ import annotations

from datetime import datetime
from typing import Any, Sequence
from uuid import NAMESPACE_URL, uuid5

from .models import Memory, MemoryType, VectorSearchHit


class QdrantMemoryStore:
    """Qdrant adapter: vector candidate generation plus memory payload storage."""

    def __init__(self, client: Any, collection_name: str = "hybrid_memories") -> None:
        try:
            from qdrant_client import models
        except ImportError as exc:  # pragma: no cover - optional at import time
            raise RuntimeError("Install qdrant-client to use QdrantMemoryStore.") from exc
        self.client = client
        self.models = models
        self.collection_name = collection_name
        self._vector_size: int | None = None

    @classmethod
    def from_url(cls, url: str, *, collection_name: str = "hybrid_memories",
                 api_key: str | None = None) -> "QdrantMemoryStore":
        try:
            from qdrant_client import QdrantClient
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("Install qdrant-client to use Qdrant storage.") from exc
        return cls(QdrantClient(url=url, api_key=api_key), collection_name)

    @classmethod
    def from_path(cls, path: str, *, collection_name: str = "hybrid_memories") -> "QdrantMemoryStore":
        try:
            from qdrant_client import QdrantClient
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("Install qdrant-client to use Qdrant storage.") from exc
        return cls(QdrantClient(path=path), collection_name)

    def ensure_collection(self, vector_size: int) -> None:
        if vector_size <= 0:
            raise ValueError("vector_size must be positive")
        if self._vector_size is not None:
            if self._vector_size != vector_size:
                raise ValueError("One Qdrant collection must use one vector dimension.")
            return
        if self.client.collection_exists(self.collection_name):
            info = self.client.get_collection(self.collection_name)
            existing = getattr(info.config.params.vectors, "size", None)
            if existing is not None and existing != vector_size:
                raise ValueError(
                    f"Collection dimension is {existing}, encoder produced {vector_size}. "
                    "Use the same encoder for writes and queries or create a new collection."
                )
        else:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=self.models.VectorParams(
                    size=vector_size, distance=self.models.Distance.COSINE
                ),
            )
            for field_name in ("user_id", "memory_type"):
                self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field_name,
                    field_schema=self.models.PayloadSchemaType.KEYWORD,
                    wait=True,
                )
        self._vector_size = vector_size

    def add(self, memory: Memory) -> None:
        if memory.embedding is None:
            raise ValueError("Cannot persist a memory without an embedding.")
        self.ensure_collection(len(memory.embedding))
        point = self.models.PointStruct(
            id=self.point_id(memory.id),
            vector=list(memory.embedding),
            payload={
                "memory_id": memory.id,
                "user_id": memory.user_id,
                "content": memory.content,
                "memory_type": memory.memory_type.value,
                "importance": float(memory.importance),
                "created_at": memory.created_at.isoformat(),
                "updated_at": memory.updated_at.isoformat(),
                "access_count": int(memory.access_count),
            },
        )
        self.client.upsert(collection_name=self.collection_name, points=[point], wait=True)

    def get(self, memory_id: str) -> Memory | None:
        points = self.get_many([memory_id])
        return points[0] if points else None

    def get_many(self, memory_ids: Sequence[str]) -> list[Memory]:
        if not memory_ids or not self.client.collection_exists(self.collection_name):
            return []
        points = self.client.retrieve(
            collection_name=self.collection_name,
            ids=[self.point_id(value) for value in memory_ids],
            with_payload=True,
            with_vectors=True,
        )
        return [self._to_memory(point) for point in points]

    def delete(self, memory_id: str) -> bool:
        existing = self.get(memory_id)
        if existing is None:
            return False
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=self.models.PointIdsList(points=[self.point_id(memory_id)]),
            wait=True,
        )
        return True

    def search(self, user_id: str, query_vector: tuple[float, ...], limit: int = 50) -> list[VectorSearchHit]:
        if limit < 1:
            return []
        self.ensure_collection(len(query_vector))
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=list(query_vector),
            query_filter=self.models.Filter(must=[
                self.models.FieldCondition(
                    key="user_id",
                    match=self.models.MatchValue(value=user_id),
                )
            ]),
            limit=limit,
            with_payload=True,
            with_vectors=True,
        )
        return [
            VectorSearchHit(memory=self._to_memory(point), similarity=float(point.score))
            for point in response.points
        ]

    @staticmethod
    def point_id(memory_id: str) -> str:
        return str(uuid5(NAMESPACE_URL, f"mini-memory:{memory_id}"))

    def close(self) -> None:
        close = getattr(self.client, "close", None)
        if callable(close):
            close()

    @staticmethod
    def _parse_datetime(value: str | datetime) -> datetime:
        return value if isinstance(value, datetime) else datetime.fromisoformat(value)

    @classmethod
    def _to_memory(cls, point: Any) -> Memory:
        payload = point.payload or {}
        vector = point.vector
        if isinstance(vector, dict):
            raise ValueError("Expected one unnamed vector, found named vectors.")
        return Memory(
            id=str(payload.get("memory_id", point.id)),
            user_id=str(payload["user_id"]),
            content=str(payload["content"]),
            memory_type=MemoryType(payload["memory_type"]),
            importance=float(payload["importance"]),
            created_at=cls._parse_datetime(payload["created_at"]),
            updated_at=cls._parse_datetime(payload["updated_at"]),
            access_count=int(payload.get("access_count", 0)),
            embedding=tuple(float(value) for value in vector) if vector is not None else None,
        )
