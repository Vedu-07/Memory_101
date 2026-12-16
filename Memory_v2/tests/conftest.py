from __future__ import annotations

import pytest


class MappingEncoder:
    """Deterministic test encoder; it tests plumbing, not language semantics."""

    def __init__(self, mapping: dict[str, tuple[float, ...]] | None = None) -> None:
        self.mapping = mapping or {}

    def encode(self, texts):
        return [self.mapping.get(text, (0.0, 0.0, 1.0)) for text in texts]


class InMemoryTestStore:
    """Tiny repository fake for application-layer tests; not a vector DB."""

    def __init__(self):
        self.memories = {}

    def add(self, memory):
        self.memories[memory.id] = memory

    def get(self, memory_id):
        return self.memories.get(memory_id)

    def delete(self, memory_id):
        return self.memories.pop(memory_id, None) is not None

    def all(self):
        return list(self.memories.values())

    def for_user(self, user_id):
        return [m for m in self.memories.values() if m.user_id == user_id]

    def count(self):
        return len(self.memories)

    def search(self, user_id, query_embedding, limit=100):
        from minimemory.retrieval import VectorSearchHit
        from minimemory.similarity import cosine_similarity

        hits = [
            VectorSearchHit(memory=m, similarity=cosine_similarity(query_embedding, m.embedding))
            for m in self.for_user(user_id)
            if m.embedding is not None
        ]
        return sorted(hits, key=lambda h: h.similarity, reverse=True)[:limit]

    def close(self):
        pass


@pytest.fixture
def mapping_encoder():
    return MappingEncoder(
        {
            "User prefers Python for backend development.": (1.0, 0.0, 0.0),
            "Which programming language does the user enjoy for server-side work?": (0.98, 0.2, 0.0),
            "User loves cooking Italian food.": (0.0, 1.0, 0.0),
            "User prefers Go for backend development.": (0.96, 0.25, 0.0),
            "User likes Go for server-side projects.": (0.95, 0.28, 0.0),
            "An unrelated memory about travel.": (-1.0, 0.0, 0.0),
            "What should I cook for dinner?": (0.0, 0.9, 0.2),
        }
    )


@pytest.fixture
def memory_engine(mapping_encoder):
    from minimemory import MemoryEngine
    return MemoryEngine(encoder=mapping_encoder, store=InMemoryTestStore())
