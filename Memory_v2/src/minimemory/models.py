from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum


class MemoryType(str, Enum):
    SEMANTIC = "semantic"
    EPISODIC = "episodic"
    PROCEDURAL = "procedural"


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
    # v1 keeps vectors in the in-memory record to make the concept tangible.
    # A production adapter would usually persist metadata and vectors in stores
    # designed for each responsibility (e.g. SQL + a vector index).
    embedding: tuple[float, ...] | None = None


@dataclass(slots=True)
class RetrievalResult:
    memory: Memory
    similarity: float  # raw cosine similarity, normally in [-1, 1]
    recency: float     # [0, 1]
    importance: float  # [0, 1]
    score: float       # weighted ranking score; larger is better
