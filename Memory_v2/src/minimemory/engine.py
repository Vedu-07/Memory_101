from __future__ import annotations

from datetime import datetime
from pathlib import Path

from .embeddings import EmbeddingEncoder, SentenceTransformerEncoder
from .evolution import MemoryEvolution
from .formation import MemoryFormation
from .models import Memory, MemoryType, RetrievalResult
from .qdrant_store import QdrantMemoryStore
from .retrieval import MemoryRetriever


class MemoryEngine:
    """Memory facade using Qdrant for persistent vector candidate retrieval."""

    def __init__(
        self,
        encoder: EmbeddingEncoder | None = None,
        *,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        qdrant_path: str | Path = "data/qdrant",
        qdrant_url: str | None = None,
        qdrant_api_key: str | None = None,
        collection_name: str = "memories",
        candidate_limit: int = 100,
        store: QdrantMemoryStore | None = None,
    ) -> None:
        if candidate_limit <= 0:
            raise ValueError("candidate_limit must be positive.")
        self.encoder = encoder or SentenceTransformerEncoder(model_name=model_name)
        if store is not None:
            self.store = store
        elif qdrant_url:
            self.store = QdrantMemoryStore.from_url(
                qdrant_url,
                collection_name=collection_name,
                api_key=qdrant_api_key,
            )
        else:
            Path(qdrant_path).parent.mkdir(parents=True, exist_ok=True)
            self.store = QdrantMemoryStore.from_path(
                str(qdrant_path),
                collection_name=collection_name,
            )
        self.candidate_limit = candidate_limit
        self.formation = MemoryFormation(self.store)
        self.retriever = MemoryRetriever()
        self.evolution = MemoryEvolution(self.store)

    def remember(
        self,
        user_id: str,
        content: str,
        memory_type: MemoryType,
        importance: float,
        *,
        memory_id: str | None = None,
        now: datetime | None = None,
    ) -> Memory:
        normalized = " ".join(content.split())
        if not normalized:
            raise ValueError("Memory content cannot be empty.")
        vectors = self.encoder.encode([normalized])
        if len(vectors) != 1 or not vectors[0]:
            raise ValueError("Encoder must return one non-empty vector per text.")
        return self.formation.create(
            user_id=user_id,
            content=normalized,
            memory_type=memory_type,
            importance=importance,
            embedding=vectors[0],
            memory_id=memory_id,
            now=now,
        )

    def retrieve(
        self,
        user_id: str,
        query: str,
        top_k: int = 5,
        *,
        now: datetime | None = None,
        min_similarity: float | None = None,
        candidate_limit: int | None = None,
    ) -> list[RetrievalResult]:
        query = query.strip()
        if not query:
            raise ValueError("Query cannot be empty.")
        if top_k <= 0:
            return []
        query_vectors = self.encoder.encode([query])
        if len(query_vectors) != 1 or not query_vectors[0]:
            raise ValueError("Encoder must return one non-empty vector per query.")
        limit = max(self.candidate_limit, top_k) if candidate_limit is None else candidate_limit
        if limit <= 0:
            raise ValueError("candidate_limit must be positive.")
        # Never fetch fewer candidates than the caller asks us to return.
        limit = max(limit, top_k)
        hits = self.store.search(user_id, query_vectors[0], limit=limit)
        results = self.retriever.rerank(
            hits,
            top_k=top_k,
            now=now,
            min_similarity=min_similarity,
        )
        # Access counts are persisted by re-upserting the updated payload.
        for result in results:
            result.memory.access_count += 1
            self.store.add(result.memory)
        return results

    def update(
        self,
        memory_id: str,
        *,
        content: str | None = None,
        importance: float | None = None,
        now: datetime | None = None,
    ) -> Memory | None:
        embedding = None
        if content is not None:
            content = " ".join(content.split())
            if not content:
                raise ValueError("Memory content cannot be empty.")
            vectors = self.encoder.encode([content])
            if len(vectors) != 1 or not vectors[0]:
                raise ValueError("Encoder must return one non-empty vector per text.")
            embedding = vectors[0]
        return self.evolution.update(
            memory_id,
            content=content,
            importance=importance,
            embedding=embedding,
            now=now,
        )

    def delete(self, memory_id: str) -> bool:
        return self.store.delete(memory_id)

    def forget(
        self,
        *,
        max_age_days: float,
        max_importance: float,
        now: datetime | None = None,
    ) -> list[str]:
        return self.evolution.forget(
            max_age_days=max_age_days,
            max_importance=max_importance,
            now=now,
        )

    def consolidate(
        self,
        user_id: str,
        *,
        similarity_threshold: float = 0.86,
        now: datetime | None = None,
    ) -> list[Memory]:
        return self.evolution.consolidate(
            user_id=user_id,
            similarity_threshold=similarity_threshold,
            now=now,
        )

    def close(self) -> None:
        self.store.close()
