from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from .models import Memory, MemoryType
from .retrieval import VectorSearchHit


class QdrantMemoryStore:
    """Qdrant repository adapter.

    Qdrant stores vectors plus JSON payload. Memory policy and final reranking
    remain in the application layer. The client can be a local persistent
    QdrantClient(path=...) or a remote/server QdrantClient(url=...).
    """

    def __init__(self, client: Any, collection_name: str = "memories") -> None:
        self.client = client
        self.collection_name = collection_name
        try:
            from qdrant_client import models
        except ImportError as exc:  # pragma: no cover - exercised in user setup
            raise RuntimeError(
                "Qdrant is required for MiniMemory v2. Install with "
                '`python -m pip install -e ".[dev,embeddings]"`'
            ) from exc
        self.models = models
        self._vector_size: int | None = None

    @classmethod
    def from_path(
        cls,
        path: str,
        collection_name: str = "memories",
    ) -> "QdrantMemoryStore":
        try:
            from qdrant_client import QdrantClient
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("Install qdrant-client to use Qdrant storage.") from exc
        return cls(QdrantClient(path=path), collection_name=collection_name)

    @classmethod
    def from_url(
        cls,
        url: str,
        collection_name: str = "memories",
        api_key: str | None = None,
    ) -> "QdrantMemoryStore":
        try:
            from qdrant_client import QdrantClient
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("Install qdrant-client to use Qdrant storage.") from exc
        return cls(
            QdrantClient(url=url, api_key=api_key),
            collection_name=collection_name,
        )

    def ensure_collection(self, vector_size: int) -> None:
        if vector_size <= 0:
            raise ValueError("vector_size must be positive.")
        if self._vector_size is not None:
            if self._vector_size != vector_size:
                raise ValueError(
                    f"This store is already configured for {self._vector_size}-dimensional "
                    f"vectors, not {vector_size}. Use one embedding model per collection."
                )
            return
        if self.client.collection_exists(self.collection_name):
            info = self.client.get_collection(self.collection_name)
            existing = getattr(info.config.params.vectors, "size", None)
            if existing is not None and existing != vector_size:
                raise ValueError(
                    f"Collection '{self.collection_name}' uses {existing}-dimensional "
                    f"vectors, but the encoder produced {vector_size}. Use the same "
                    "embedding model for stored memories and queries, or create a new collection."
                )
            self._vector_size = vector_size
            return

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=self.models.VectorParams(
                size=vector_size,
                distance=self.models.Distance.COSINE,
            ),
        )
        # Payload indexes make the tenant filter efficient on a server-backed
        # collection and document which metadata fields are query dimensions.
        self.client.create_payload_index(
            collection_name=self.collection_name,
            field_name="user_id",
            field_schema=self.models.PayloadSchemaType.KEYWORD,
            wait=True,
        )
        self.client.create_payload_index(
            collection_name=self.collection_name,
            field_name="memory_type",
            field_schema=self.models.PayloadSchemaType.KEYWORD,
            wait=True,
        )
        self._vector_size = vector_size

    def add(self, memory: Memory) -> None:
        if memory.embedding is None:
            raise ValueError("Cannot store a memory without an embedding.")
        self.ensure_collection(len(memory.embedding))
        point = self.models.PointStruct(
            # Qdrant point IDs accept integers or UUIDs. UUID5 gives the
            # application a stable Qdrant ID even when its own memory ID is
            # an arbitrary string used by an upstream system.
            id=self._point_id(memory.id),
            vector=list(memory.embedding),
            payload=self._payload(memory),
        )
        self.client.upsert(
            collection_name=self.collection_name,
            points=[point],
            wait=True,
        )

    def get(self, memory_id: str) -> Memory | None:
        if not self._collection_exists():
            return None
        points = self.client.retrieve(
            collection_name=self.collection_name,
            ids=[self._point_id(memory_id)],
            with_payload=True,
            with_vectors=True,
        )
        return self._record_to_memory(points[0]) if points else None

    def delete(self, memory_id: str) -> bool:
        existing = self.get(memory_id)
        if existing is None:
            return False
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=self.models.PointIdsList(points=[self._point_id(memory_id)]),
            wait=True,
        )
        return True

    def all(self) -> list[Memory]:
        return self._scroll_memories(scroll_filter=None)

    def for_user(self, user_id: str) -> list[Memory]:
        if not self._collection_exists():
            return []
        return self._scroll_memories(scroll_filter=self._user_filter(user_id))

    def search(
        self,
        user_id: str,
        query_embedding: tuple[float, ...],
        limit: int = 100,
    ) -> list[VectorSearchHit]:
        if limit <= 0:
            return []
        self.ensure_collection(len(query_embedding))
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=list(query_embedding),
            query_filter=self._user_filter(user_id),
            limit=limit,
            with_payload=True,
            with_vectors=True,
        )
        hits: list[VectorSearchHit] = []
        for point in response.points:
            hits.append(
                VectorSearchHit(
                    memory=self._record_to_memory(point),
                    similarity=float(point.score),
                )
            )
        return hits

    def count(self) -> int:
        if not self._collection_exists():
            return 0
        return int(self.client.count(collection_name=self.collection_name, exact=True).count)

    def close(self) -> None:
        close = getattr(self.client, "close", None)
        if callable(close):
            close()

    def _collection_exists(self) -> bool:
        return bool(self.client.collection_exists(self.collection_name))

    def _user_filter(self, user_id: str) -> Any:
        return self.models.Filter(
            must=[
                self.models.FieldCondition(
                    key="user_id",
                    match=self.models.MatchValue(value=user_id),
                )
            ]
        )

    def _scroll_memories(self, scroll_filter: Any) -> list[Memory]:
        if not self._collection_exists():
            return []
        output: list[Memory] = []
        offset = None
        while True:
            records, next_offset = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=scroll_filter,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=True,
            )
            output.extend(self._record_to_memory(record) for record in records)
            if next_offset is None:
                break
            offset = next_offset
        return output

    @staticmethod
    def _point_id(memory_id: str) -> str:
        return str(uuid5(NAMESPACE_URL, f"mini-memory:{memory_id}"))

    @staticmethod
    def _payload(memory: Memory) -> dict[str, Any]:
        return {
            "memory_id": memory.id,
            "user_id": memory.user_id,
            "content": memory.content,
            "memory_type": memory.memory_type.value,
            "importance": float(memory.importance),
            "created_at": memory.created_at.isoformat(),
            "updated_at": memory.updated_at.isoformat(),
            "access_count": int(memory.access_count),
        }

    @staticmethod
    def _parse_datetime(value: str | datetime) -> datetime:
        return value if isinstance(value, datetime) else datetime.fromisoformat(value)

    @classmethod
    def _record_to_memory(cls, record: Any) -> Memory:
        payload = record.payload or {}
        vector = record.vector
        if isinstance(vector, dict):
            # This project uses one unnamed vector; guard against accidentally
            # opening a collection configured with named vectors.
            raise ValueError("Expected one unnamed vector, found named vectors.")
        return Memory(
            id=str(payload.get("memory_id", record.id)),
            user_id=str(payload["user_id"]),
            content=str(payload["content"]),
            memory_type=MemoryType(payload["memory_type"]),
            importance=float(payload["importance"]),
            created_at=cls._parse_datetime(payload["created_at"]),
            updated_at=cls._parse_datetime(payload["updated_at"]),
            access_count=int(payload.get("access_count", 0)),
            embedding=tuple(float(value) for value in vector) if vector is not None else None,
        )
