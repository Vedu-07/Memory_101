from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

from .models import Memory, MemoryType


class MemoryFormation:
    """Create a durable memory record from an explicitly supplied candidate."""

    def __init__(self, store) -> None:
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
        if any(not isinstance(value, (int, float)) for value in embedding):
            raise ValueError("Embedding values must be numeric.")
        now = now or datetime.now(timezone.utc)
        memory = Memory(
            id=memory_id or str(uuid4()),
            user_id=user_id,
            content=content,
            memory_type=memory_type,
            importance=max(0.0, min(1.0, float(importance))),
            created_at=now,
            updated_at=now,
            embedding=tuple(float(value) for value in embedding),
        )
        self.store.add(memory)
        return memory
