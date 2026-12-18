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
    name: str
    entity_type: str = "concept"

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Entity name cannot be empty.")
        if not self.entity_type.strip():
            raise ValueError("Entity type cannot be empty.")


@dataclass(frozen=True, slots=True)
class FactInput:
    subject: str
    predicate: str
    object: str
    subject_type: str = "concept"
    object_type: str = "concept"
    confidence: float = 1.0
    valid_from: datetime | None = None
    valid_to: datetime | None = None

    def __post_init__(self) -> None:
        for field_name in ("subject", "predicate", "object", "subject_type", "object_type"):
            if not getattr(self, field_name).strip():
                raise ValueError(f"{field_name} cannot be empty.")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("Fact confidence must be between 0.0 and 1.0.")
        for name in ("valid_from", "valid_to"):
            value = getattr(self, name)
            if value is not None and (value.tzinfo is None or value.utcoffset() is None):
                raise ValueError(f"{name} must be timezone-aware.")
        if self.valid_from is not None and self.valid_to is not None and self.valid_to <= self.valid_from:
            raise ValueError("valid_to must be later than valid_from.")


@dataclass(slots=True)
class Memory:
    id: str
    user_id: str
    content: str
    memory_type: MemoryType
    importance: float
    created_at: datetime
    updated_at: datetime
    access_count: int = 0
    embedding: tuple[float, ...] | None = None


@dataclass(frozen=True, slots=True)
class VectorSearchHit:
    memory: Memory
    similarity: float


@dataclass(frozen=True, slots=True)
class GraphEvidence:
    predicate: str
    confidence: float
    subject: str | None = None
    object: str | None = None
    valid_from: str | None = None
    valid_to: str | None = None
    recorded_from: str | None = None
    recorded_to: str | None = None

    def as_text(self) -> str:
        if self.subject and self.object:
            text = f"{self.subject} -[{self.predicate}]-> {self.object} (confidence={self.confidence:.2f})"
        else:
            text = f"{self.predicate} (confidence={self.confidence:.2f})"
        if self.valid_from or self.valid_to:
            text += f" | valid=[{self.valid_from or '-∞'}, {self.valid_to or '∞'})"
        if self.recorded_from or self.recorded_to:
            text += f" | recorded=[{self.recorded_from or '-∞'}, {self.recorded_to or '∞'})"
        return text


@dataclass(frozen=True, slots=True)
class GraphHit:
    memory_id: str
    matched_entity: str
    related_entity_type: str
    hops: int
    graph_score: float
    evidence: tuple[GraphEvidence, ...] = field(default_factory=tuple)
    rank: int | None = None


@dataclass(frozen=True, slots=True)
class HybridRetrievalResult:
    memory: Memory
    vector_similarity: float | None
    vector_rank: int | None
    graph_score: float | None
    graph_rank: int | None
    graph_hops: int | None
    graph_evidence: tuple[GraphEvidence, ...]
    sources: tuple[str, ...]
    recency: float
    importance: float
    rrf_score: float
    score: float
    valid_at: datetime | None = None
    known_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class GraphMemoryInput:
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
        memory_id: str | None = None,
        user_id: str,
        content: str,
        memory_type: MemoryType,
        importance: float,
        entities: Sequence[EntityInput] = (),
        facts: Sequence[FactInput] = (),
        now: datetime | None = None,
    ) -> "GraphMemoryInput":
        if not user_id.strip():
            raise ValueError("user_id cannot be empty.")
        if not content.strip():
            raise ValueError("content cannot be empty.")
        if not 0.0 <= importance <= 1.0:
            raise ValueError("importance must be between 0.0 and 1.0.")
        timestamp = now or datetime.now(timezone.utc)
        if timestamp.tzinfo is None:
            raise ValueError("now must be timezone-aware.")
        return cls(
            memory_id=memory_id or str(uuid4()),
            user_id=user_id.strip(),
            content=" ".join(content.split()),
            memory_type=memory_type,
            importance=importance,
            created_at=timestamp,
            updated_at=timestamp,
            entities=tuple(entities),
            facts=tuple(facts),
        )
