from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

from .models import Memory, MemoryType
from .store import MemoryStore


class MemoryFormation:
    """Turn an explicitly supplied memory candidate into a stored record.

    Extracting candidates from free-form conversation is intentionally not
    automated yet. Our current lesson is representation + semantic retrieval,
    not LLM-based extraction.
    """

    def __init__(self, store: MemoryStore) -> None:
        self.store = store

    def create(
        self,
        user_id: str,
        content: str,
        memory_type: MemoryType,
        importance: float,
        embedding: tuple[float, ...],
        *,
        memory_id: str | None = None,
        now: datetime | None = None,
    ) -> Memory:
        user_id = user_id.strip()
        content = " ".join(content.split())
        if not user_id:
            raise ValueError("user_id cannot be empty.")
        if not content:
            raise ValueError("Memory content cannot be empty.")
        if not embedding:
            raise ValueError("Embedding cannot be empty.")

        now = now or datetime.now(timezone.utc)
        memory = Memory(
            id=memory_id or str(uuid4()),
            user_id=user_id,
            content=content,
            memory_type=memory_type,
            importance=max(0.0, min(1.0, float(importance))),
            created_at=now,
            updated_at=now,
            embedding=tuple(embedding),
        )
        self.store.add(memory)
        return memory
