from __future__ import annotations

from datetime import datetime, timedelta, timezone

from .models import Memory
from .similarity import cosine_similarity
from .store import MemoryStore


class MemoryEvolution:
    """Simple update, forgetting and embedding-based consolidation policies."""

    def __init__(self, store: MemoryStore) -> None:
        self.store = store

    def update(
        self,
        memory_id: str,
        *,
        content: str | None = None,
        importance: float | None = None,
        embedding: tuple[float, ...] | None = None,
        now: datetime | None = None,
    ) -> Memory | None:
        memory = self.store.get(memory_id)
        if memory is None:
            return None

        if content is not None:
            content = " ".join(content.split())
            if not content:
                raise ValueError("Memory content cannot be empty.")
            if embedding is None:
                raise ValueError("Updating content requires a fresh embedding.")
            memory.content = content
            memory.embedding = tuple(embedding)

        if importance is not None:
            memory.importance = max(0.0, min(1.0, float(importance)))

        memory.updated_at = now or datetime.now(timezone.utc)
        return memory

    def forget(
        self,
        *,
        max_age_days: float,
        max_importance: float,
        now: datetime | None = None,
    ) -> list[str]:
        """Delete memories that are both older than the age limit and low-value."""
        if max_age_days < 0:
            raise ValueError("max_age_days cannot be negative.")

        now = now or datetime.now(timezone.utc)
        cutoff = now - timedelta(days=max_age_days)
        removed: list[str] = []
        importance_limit = max(0.0, min(1.0, float(max_importance)))

        for memory in self.store.all():
            if memory.updated_at <= cutoff and memory.importance <= importance_limit:
                self.store.delete(memory.id)
                removed.append(memory.id)
        return removed

    def consolidate(
        self,
        *,
        user_id: str,
        similarity_threshold: float = 0.86,
        now: datetime | None = None,
    ) -> list[Memory]:
        """Merge highly similar same-type memories for one user.

        This is a deliberately conservative greedy algorithm, not a universal
        deduplication policy. It retains the longest phrasing and highest
        importance; real systems should ask whether memories truly express the
        same fact before merging, especially when time or negation is involved.
        """
        if not -1.0 <= similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be between -1 and 1.")

        candidates = [m for m in self.store.for_user(user_id) if m.embedding]
        now = now or datetime.now(timezone.utc)
        merged: list[Memory] = []
        consumed: set[str] = set()

        for index, first in enumerate(candidates):
            if first.id in consumed:
                continue

            group = [first]
            consumed.add(first.id)

            for second in candidates[index + 1 :]:
                if second.id in consumed or second.memory_type != first.memory_type:
                    continue
                assert first.embedding is not None and second.embedding is not None
                if cosine_similarity(first.embedding, second.embedding) >= similarity_threshold:
                    group.append(second)
                    consumed.add(second.id)

            if len(group) == 1:
                continue

            preferred = max(group, key=lambda item: len(item.content))
            earliest_created = min(item.created_at for item in group)
            max_importance = max(item.importance for item in group)
            updated = self.update(
                first.id,
                content=preferred.content,
                importance=max_importance,
                embedding=preferred.embedding,
                now=now,
            )
            assert updated is not None
            updated.created_at = earliest_created

            for duplicate in group:
                if duplicate.id != first.id:
                    self.store.delete(duplicate.id)

            merged.append(updated)

        return merged
