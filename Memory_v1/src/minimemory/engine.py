from __future__ import annotations

from datetime import datetime

from .embeddings import EmbeddingEncoder, SentenceTransformerEncoder
from .evolution import MemoryEvolution
from .formation import MemoryFormation
from .models import Memory, MemoryType, RetrievalResult
from .retrieval import MemoryRetriever
from .store import MemoryStore


class MemoryEngine:
    """Facade that connects formation, embeddings, retrieval and evolution."""

    def __init__(
        self,
        encoder: EmbeddingEncoder | None = None,
        *,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        self.store = MemoryStore()
        self.encoder = encoder or SentenceTransformerEncoder(model_name=model_name)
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
        normalized_content = " ".join(content.split())
        if not normalized_content:
            raise ValueError("Memory content cannot be empty.")
        # Compute before inserting so an encoder failure does not leave a record
        # that cannot participate in semantic retrieval.
        vectors = self.encoder.encode([normalized_content])
        if len(vectors) != 1:
            raise ValueError("Encoder must return exactly one vector per input text.")
        return self.formation.create(
            user_id=user_id,
            content=normalized_content,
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
    ) -> list[RetrievalResult]:
        query = query.strip()
        if not query:
            raise ValueError("Query cannot be empty.")

        vectors = self.encoder.encode([query])
        if len(vectors) != 1:
            raise ValueError("Encoder must return exactly one vector per query.")

        # Critical isolation boundary: do not rank memories belonging to others.
        candidates = self.store.for_user(user_id)
        results = self.retriever.retrieve(
            candidates,
            query_embedding=vectors[0],
            top_k=top_k,
            now=now,
            min_similarity=min_similarity,
        )
        for result in results:
            result.memory.access_count += 1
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
            normalized_content = " ".join(content.split())
            if not normalized_content:
                raise ValueError("Memory content cannot be empty.")
            embedding = self.encoder.encode([normalized_content])[0]
            content = normalized_content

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
