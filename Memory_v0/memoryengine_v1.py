# Imports
from dataclasses import dataclass
from enum import Enum
from datetime import datetime, timezone
from uuid import uuid4
import math
import re

# Enums
class MemoryType(str, Enum):
    SEMANTIC = "semantic"
    EPISODIC = "episodic"
    PROCEDURAL = "procedural"


@dataclass
class Memory:
    id: str
    user_id: str
    content: str
    memory_type: MemoryType
    importance: float
    created_at: datetime
    updated_at: datetime


@dataclass
class RetrievalResult:
    memory: Memory
    similarity: float
    recency: float
    importance: float
    score: float

# Memory Store
class MemoryStore:

    def __init__(self):
        self.memories: dict[str, Memory] = {}

    def add(self, memory: Memory) -> None:
        self.memories[memory.id] = memory

    def get(self, memory_id: str) -> Memory | None:
        return self.memories.get(memory_id)

    def delete(self, memory_id: str) -> bool:
        if memory_id not in self.memories:
            return False

        del self.memories[memory_id]
        return True

    def all(self) -> list[Memory]:
        return list(self.memories.values())

# Memory Engine
class MemoryEngine:

    def __init__(self):
        self.store = MemoryStore()

    # Remembering the memory
    def remember(
        self,
        user_id: str,
        content: str,
        memory_type: MemoryType,
        importance: float,
    ) -> Memory:

        now = datetime.now(timezone.utc)

        memory = Memory(
            id=str(uuid4()),
            user_id=user_id,
            content=content,
            memory_type=memory_type,
            importance=max(0.0, min(1.0, importance)),
            created_at=now,
            updated_at=now,
        )

        self.store.add(memory)

        return memory

    # Basic Retreival
    def retrieve(
        self,
        user_id: str,
        query: str,
        top_k: int = 5,
    ) -> list[RetrievalResult]:

        now = datetime.now(timezone.utc)

        candidates = [
            memory
            for memory in self.store.all()
            if memory.user_id == user_id
        ]

        results = []

        for memory in candidates:

            sim = self._similarity(
                query,
                memory.content,
            )

            recency = self._recency_score(
                memory.updated_at,
                now,
            )

            importance = memory.importance

            score = (
                0.40 * sim
                + 0.35 * recency
                + 0.25 * importance
            )

            results.append(
                RetrievalResult(
                    memory=memory,
                    similarity=sim,
                    recency=recency,
                    importance=importance,
                    score=score,
                )
            )

        results.sort(
            key=lambda x: x.score,
            reverse=True,
        )

        return results[:top_k]

    # Update 
    def update(
        self,
        memory_id: str,
        content: str | None = None,
        importance: float | None = None,
    ) -> Memory | None:

        memory = self.store.get(memory_id)

        if memory is None:
            return None

        if content is not None:
            memory.content = content

        if importance is not None:
            memory.importance = max(
                0.0,
                min(1.0, importance),
            )

        memory.updated_at = datetime.now(timezone.utc)

        return memory

    # Delete
    def delete(self, memory_id: str) -> bool:
        return self.store.delete(memory_id)

    # Static Methods
    @staticmethod
    def _tokenize(text: str) -> set[str]:
        return set(
            re.findall(
                r"\b[a-zA-Z0-9]+\b",
                text.lower(),
            )
        )

    @classmethod
    def _similarity(
        cls,
        text_a: str,
        text_b: str,
    ) -> float:

        a = cls._tokenize(text_a)
        b = cls._tokenize(text_b)

        if not a or not b:
            return 0.0

        return len(a & b) / len(a | b)

    @staticmethod
    def _recency_score(
        created_at: datetime,
        now: datetime,
        half_life_days: float = 30.0,
    ) -> float:

        age_seconds = max(
            0.0,
            (now - created_at).total_seconds(),
        )

        age_days = age_seconds / 86_400

        return 2 ** (
            -age_days / half_life_days
        )