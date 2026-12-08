from __future__ import annotations

from datetime import datetime, timezone

from .models import Memory, RetrievalResult
from .similarity import cosine_similarity


class MemoryRetriever:
    """Rank candidate memories with semantic similarity, recency and importance."""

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

    def retrieve(
        self,
        memories: list[Memory],
        query_embedding: tuple[float, ...],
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

        for memory in memories:
            if memory.embedding is None:
                # Missing vectors should not silently fall back to lexical
                # retrieval: that would mix incomparable retrieval strategies.
                continue
            similarity = cosine_similarity(query_embedding, memory.embedding)
            if min_similarity is not None and similarity < min_similarity:
                continue

            recency = self.recency_score(memory.updated_at, now)
            importance = memory.importance
            # Keep a raw cosine score for inspection, but clamp negative
            # similarity to zero for the weighted ranking component so a
            # negative semantic match cannot contribute positively.
            relevance_for_ranking = max(0.0, similarity)
            score = (
                self.similarity_weight * relevance_for_ranking
                + self.recency_weight * recency
                + self.importance_weight * importance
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

        results.sort(key=lambda result: result.score, reverse=True)
        return results[:top_k]

    def recency_score(self, timestamp: datetime, now: datetime) -> float:
        age_seconds = max(0.0, (now - timestamp).total_seconds())
        age_days = age_seconds / 86_400
        return 2 ** (-age_days / self.half_life_days)
