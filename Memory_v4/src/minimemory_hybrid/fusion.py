from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Mapping

from .models import GraphHit, HybridRetrievalResult, Memory


@dataclass(frozen=True, slots=True)
class FusionWeights:
    vector: float = 1.0
    graph: float = 1.0
    recency: float = 0.20
    importance: float = 0.15

    def __post_init__(self) -> None:
        if min(self.vector, self.graph, self.recency, self.importance) < 0:
            raise ValueError("Fusion weights cannot be negative.")
        if self.vector + self.graph <= 0:
            raise ValueError("At least one retrieval-source weight must be positive.")
        if self.recency + self.importance >= 1.0:
            raise ValueError("recency + importance weights must be less than 1.0")


class ReciprocalRankFusion:
    """Fuse vector and graph rankings without comparing their raw score scales.

    RRF contribution = source_weight / (rrf_k + rank), with ranks starting at 1.
    The source-fusion score is normalized against the best possible ranks from
    the sources that actually returned candidates for this query.
    """

    def __init__(self, *, rrf_k: int = 60, weights: FusionWeights | None = None,
                 half_life_days: float = 30.0) -> None:
        if rrf_k < 1:
            raise ValueError("rrf_k must be >= 1")
        if half_life_days <= 0:
            raise ValueError("half_life_days must be positive")
        self.rrf_k = rrf_k
        self.weights = weights or FusionWeights()
        self.half_life_days = half_life_days

    def fuse(
        self,
        memories: Mapping[str, Memory],
        vector_ranks: Mapping[str, int],
        graph_hits: Mapping[str, GraphHit],
        vector_similarities: Mapping[str, float],
        *,
        top_k: int = 5,
        now: datetime | None = None,
    ) -> list[HybridRetrievalResult]:
        if top_k <= 0:
            return []
        now = now or datetime.now(timezone.utc)
        vector_active = bool(vector_ranks) and self.weights.vector > 0
        graph_active = bool(graph_hits) and self.weights.graph > 0
        denominator = 0.0
        if vector_active:
            denominator += self.weights.vector / (self.rrf_k + 1)
        if graph_active:
            denominator += self.weights.graph / (self.rrf_k + 1)

        results: list[HybridRetrievalResult] = []
        for memory_id, memory in memories.items():
            vector_rank = vector_ranks.get(memory_id)
            graph_hit = graph_hits.get(memory_id)
            graph_rank = graph_hit.rank if graph_hit else None

            raw_rrf = 0.0
            if vector_rank is not None and self.weights.vector > 0:
                raw_rrf += self.weights.vector / (self.rrf_k + vector_rank)
            if graph_rank is not None and self.weights.graph > 0:
                raw_rrf += self.weights.graph / (self.rrf_k + graph_rank)
            rrf_score = min(1.0, raw_rrf / denominator) if denominator else 0.0

            age_seconds = max(0.0, (now - memory.updated_at).total_seconds())
            recency = 2 ** (-(age_seconds / 86400.0) / self.half_life_days)
            importance = min(1.0, max(0.0, memory.importance))
            relevance_weight = 1.0 - self.weights.recency - self.weights.importance
            score = (
                relevance_weight * rrf_score
                + self.weights.recency * recency
                + self.weights.importance * importance
            )
            sources: list[str] = []
            if vector_rank is not None:
                sources.append("vector")
            if graph_hit is not None:
                sources.append("graph")

            results.append(HybridRetrievalResult(
                memory=memory,
                vector_similarity=vector_similarities.get(memory_id),
                vector_rank=vector_rank,
                graph_score=graph_hit.graph_score if graph_hit else None,
                graph_rank=graph_rank,
                graph_hops=graph_hit.hops if graph_hit else None,
                graph_evidence=graph_hit.evidence if graph_hit else (),
                sources=tuple(sources),
                recency=recency,
                importance=importance,
                rrf_score=rrf_score,
                score=score,
            ))
        results.sort(key=lambda item: (item.score, item.rrf_score), reverse=True)
        return results[:top_k]
