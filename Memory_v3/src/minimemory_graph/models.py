from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Sequence
from uuid import uuid4


class MemoryType(str, Enum):
    SEMANTIC = "semantic"
    EPISODIC = "episodic"
    PROCEDURAL = "procedural"


@dataclass(frozen=True, slots=True)
class EntityInput:
    """An entity mentioned by a memory, e.g. Redis or MiniMemory."""

    name: str
    entity_type: str = "concept"


@dataclass(frozen=True, slots=True)
class FactInput:
    """A directed relationship represented as a reified graph fact."""

    subject: str
    predicate: str
    object: str
    subject_type: str = "concept"
    object_type: str = "concept"
    confidence: float = 1.0
    valid_from: datetime | None = None
    valid_to: datetime | None = None


@dataclass(frozen=True, slots=True)
class GraphMemory:
    memory_id: str
    user_id: str
    content: str
    memory_type: MemoryType
    importance: float
    created_at: datetime
    updated_at: datetime
    entities: Sequence[EntityInput] = field(default_factory=tuple)
    facts: Sequence[FactInput] = field(default_factory=tuple)

    @classmethod
    def create(
        cls,
        *,
        user_id: str,
        content: str,
        memory_type: MemoryType,
        importance: float,
        entities: Sequence[EntityInput] = (),
        facts: Sequence[FactInput] = (),
        memory_id: str | None = None,
        now: datetime | None = None,
    ) -> "GraphMemory":
        if not user_id.strip():
            raise ValueError("user_id must not be empty")
        if not content.strip():
            raise ValueError("content must not be empty")
        if not 0.0 <= importance <= 1.0:
            raise ValueError("importance must be between 0.0 and 1.0")

        timestamp = now or datetime.now(timezone.utc)
        if timestamp.tzinfo is None:
            raise ValueError("now must be timezone-aware")

        return cls(
            memory_id=memory_id or str(uuid4()),
            user_id=user_id.strip(),
            content=content.strip(),
            memory_type=memory_type,
            importance=importance,
            created_at=timestamp,
            updated_at=timestamp,
            entities=tuple(entities),
            facts=tuple(facts),
        )
