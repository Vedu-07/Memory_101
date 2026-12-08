from __future__ import annotations

from .models import Memory


class MemoryStore:
    """In-memory repository with no ranking logic."""

    def __init__(self) -> None:
        self._memories: dict[str, Memory] = {}

    def add(self, memory: Memory) -> None:
        self._memories[memory.id] = memory

    def get(self, memory_id: str) -> Memory | None:
        return self._memories.get(memory_id)

    def delete(self, memory_id: str) -> bool:
        if memory_id not in self._memories:
            return False
        del self._memories[memory_id]
        return True

    def all(self) -> list[Memory]:
        return list(self._memories.values())

    def for_user(self, user_id: str) -> list[Memory]:
        return [memory for memory in self._memories.values() if memory.user_id == user_id]

    def count(self) -> int:
        return len(self._memories)
