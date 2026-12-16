from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

from .models import Memory, RetrievalResult


@dataclass(frozen=True, slots=True)
class VectorSearchHit:
    """A Qdrant candidate and its vector similarity score."""

    memory: Memory
    similarity: float


class MemoryRetriever:
    """Rerank Qdrant's semantic candidates using similarity, recency and value.

    Qdrant performs candidate generation. This class performs application-level
    reranking, so the vector database does not own memory policy.
    """

    def __init__(
        self,
        similarity_weight: float = 0.40,
        recency_weight: float = 0.35,
        importance_weight: float = 0.25,
        half_life_days: float = 30.0,
    ) -> None:
        weights = (similarity_weight, recency_weight, importance_weight)
        if any(weight < 0 for weight in weights):
            raise ValueError("Retrieval weights cannot be negative.")
        total = sum(weights)
        if total <= 0:
            raise ValueError("Retrieval weights must sum to a positive value.")
        if half_life_days <= 0:
            raise ValueError("half_life_days must be positive.")
        self.similarity_weight = similarity_weight / total
        self.recency_weight = recency_weight / total
        self.importance_weight = importance_weight / total
        self.half_life_days = half_life_days

    def rerank(
        self,
        hits: list[VectorSearchHit],
        top_k: int = 5,
        *,
        now: datetime | None = None,
        min_similarity: float | None = None,
    ) -> list[RetrievalResult]:
        if top_k <= 0:
            return []
        if min_similarity is not None and not -1.0 <= min_similarity <= 1.0:
            raise ValueError("min_similarity must be between -1 and 1.")

        now = now or datetime.now(timezone.utc)
        results: list[RetrievalResult] = []
        for hit in hits:
            similarity = max(-1.0, min(1.0, float(hit.similarity)))
            if min_similarity is not None and similarity < min_similarity:
                continue
            recency = self.recency_score(hit.memory.updated_at, now)
            importance = hit.memory.importance
            score = (
                self.similarity_weight * max(0.0, similarity)
                + self.recency_weight * recency
                + self.importance_weight * importance
            )
            results.append(
                RetrievalResult(
                    memory=hit.memory,
                    similarity=similarity,
                    recency=recency,
                    importance=importance,
                    score=score,
                )
            )
        results.sort(key=lambda item: item.score, reverse=True)
        return results[:top_k]

    def recency_score(self, timestamp: datetime, now: datetime) -> float:
        age_seconds = max(0.0, (now - timestamp).total_seconds())
        age_days = age_seconds / 86_400
        return 2 ** (-age_days / self.half_life_days)
