
from dataclasses import dataclass
from enum import Enum
from datetime import datetime, timezone
from uuid import uuid4
import re


# 1. Memory categories
class MemoryType(str, Enum):
    SEMANTIC = "semantic"
    EPISODIC = "episodic"
    PROCEDURAL = "procedural"


# 2. Memory structure
@dataclass
class Memory:
    id: str
    user_id: str
    content: str
    memory_type: MemoryType
    importance: float
    created_at: datetime
    updated_at: datetime


# 3. Retrieval result
@dataclass
class RetrievalResult:
    memory: Memory
    similarity: float
    recency: float
    importance: float
    score: float


# 4. Storage layer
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


# 5. Main memory engine
class MemoryEngine:

    def __init__(self):
        self.store = MemoryStore()

    # ---------- REMEMBER ----------

    def remember(
        self,
        user_id: str,
        content: str,
        memory_type: MemoryType,
        importance: float = 0.5,
    ) -> Memory:

        if not user_id.strip():
            raise ValueError("user_id cannot be empty")

        if not content.strip():
            raise ValueError("content cannot be empty")

        if not isinstance(memory_type, MemoryType):
            raise ValueError("Invalid memory type")

        if not 0.0 <= importance <= 1.0:
            importance = max(0.0, min(1.0, importance))

        now = datetime.now(timezone.utc)

        memory = Memory(
            id=str(uuid4()),
            user_id=user_id,
            content=content.strip(),
            memory_type=memory_type,
            importance=importance,
            created_at=now,
            updated_at=now,
        )

        self.store.add(memory)

        return memory

    # ---------- RETRIEVE ----------

    def retrieve(
        self,
        user_id: str,
        query: str,
        top_k: int = 5,
    ) -> list[RetrievalResult]:

        if top_k <= 0:
            return []

        if not query.strip():
            return []

        now = datetime.now(timezone.utc)

        # Only retrieve this user's memories
        candidates = [
            memory
            for memory in self.store.all()
            if memory.user_id == user_id
        ]

        results = []

        for memory in candidates:

            similarity = self._similarity(
                query,
                memory.content,
            )

            recency = self._recency_score(
                memory.updated_at,
                now,
            )

            importance = memory.importance

            # Combined ranking
            score = (
                0.40 * similarity
                + 0.35 * recency
                + 0.25 * importance
            )

            results.append(
                RetrievalResult(
                    memory=memory,
                    similarity=similarity,
                    recency=recency,
                    importance=importance,
                    score=score,
                )
            )

        # Highest score first
        results.sort(
            key=lambda result: result.score,
            reverse=True,
        )

        return results[:top_k]

    # ---------- UPDATE ----------

    def update(
        self,
        user_id: str,
        memory_id: str,
        content: str | None = None,
        importance: float | None = None,
    ) -> Memory | None:

        memory = self.store.get(memory_id)

        if memory is None or memory.user_id != user_id:
            return None

        if content is not None:
            if not content.strip():
                raise ValueError("content cannot be empty")

            memory.content = content.strip()

        if importance is not None:
            memory.importance = max(
                0.0,
                min(1.0, importance),
            )

        memory.updated_at = datetime.now(timezone.utc)

        return memory

    # ---------- DELETE ----------

    def delete(self, memory_id: str) -> bool:
        return self.store.delete(memory_id)

    # ---------- FORGET ----------

    def forget(
        self,
        user_id: str,
        memory_id: str,
    ) -> bool:

        memory = self.store.get(memory_id)

        if memory is None or memory.user_id != user_id:
            return False

        return self.delete(memory_id)

    # ---------- CONSOLIDATE ----------

    def consolidate(self, user_id: str) -> int:

        # Only process memories belonging to this user
        memories = [
            memory
            for memory in self.store.all()
            if memory.user_id == user_id
        ]

        groups = {}

        # Normalize content to identify exact duplicates
        for memory in memories:

            key = " ".join(
                memory.content.lower().split()
            )

            groups.setdefault(key, []).append(memory)

        merged_count = 0

        for group in groups.values():

            if len(group) < 2:
                continue

            # Keep the most important memory
            # Break ties using the most recently updated
            group.sort(
                key=lambda memory: (
                    memory.importance,
                    memory.updated_at,
                ),
                reverse=True,
            )

            primary = group[0]

            for duplicate in group[1:]:

                primary.importance = max(
                    primary.importance,
                    duplicate.importance,
                )

                primary.created_at = min(
                    primary.created_at,
                    duplicate.created_at,
                )

                primary.updated_at = max(
                    primary.updated_at,
                    duplicate.updated_at,
                )

                self.store.delete(duplicate.id)
                merged_count += 1

        return merged_count

    # ---------- TEXT PROCESSING ----------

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
        updated_at: datetime,
        now: datetime,
        half_life_days: float = 30.0,
    ) -> float:

        age_seconds = max(
            0.0,
            (now - updated_at).total_seconds(),
        )

        age_days = age_seconds / 86400

        return 2 ** (
            -age_days / half_life_days
        )
