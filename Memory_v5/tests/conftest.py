from __future__ import annotations

from datetime import datetime, timezone

import pytest

from minimemory_temporal.models import GraphHit, Memory, MemoryType


class MappingEncoder:
    def __init__(self, mapping=None):
        self.mapping = mapping or {}

    def encode(self, texts):
        return [self.mapping.get(text, (1.0, 0.0, 0.0)) for text in texts]


class FakeVectorStore:
    def __init__(self):
        self.memories = {}
        self.search_order = []
        self.fail_add = False

    def add(self, memory):
        if self.fail_add:
            raise RuntimeError("simulated Qdrant outage")
        self.memories[memory.id] = memory

    def get_many(self, memory_ids):
        return [self.memories[item] for item in memory_ids if item in self.memories]

    def get(self, memory_id):
        return self.memories.get(memory_id)

    def delete(self, memory_id):
        return self.memories.pop(memory_id, None) is not None

    def search(self, user_id, query_vector, limit=50):
        from minimemory_temporal.similarity import cosine_similarity
        from minimemory_temporal.models import VectorSearchHit
        records = [m for m in self.memories.values() if m.user_id == user_id]
        records.sort(key=lambda m: cosine_similarity(query_vector, m.embedding or ()), reverse=True)
        if self.search_order:
            order = {memory_id: rank for rank, memory_id in enumerate(self.search_order, start=1)}
            records.sort(key=lambda m: order.get(m.id, 10_000))
        return [
            VectorSearchHit(m, cosine_similarity(query_vector, m.embedding or ()))
            for m in records[:limit]
        ]

    def close(self):
        pass


class FakeGraphStore:
    def __init__(self):
        self.memories = {}
        self.direct = {}
        self.related = {}
        self.fail_upsert = False
        self.fail_delete = False
        self.temporal_statuses = {}
        self.last_temporal_query = None

    def ensure_schema(self):
        pass

    def upsert_memory(self, memory):
        if self.fail_upsert:
            raise RuntimeError("simulated Neo4j outage")
        self.memories[memory.memory_id] = memory

    def find_memories_for_entity(self, *, user_id, entity, limit=50, valid_at=None, known_at=None):
        self.last_temporal_query = (valid_at, known_at)
        return [hit for hit in self.direct.get(entity.name, []) if hit.memory_id in self.memories and self.memories[hit.memory_id].user_id == user_id][:limit]

    def find_related_memories(self, *, user_id, entity, max_hops=2, limit=50, valid_at=None, known_at=None):
        self.last_temporal_query = (valid_at, known_at)
        return [hit for hit in self.related.get(entity.name, []) if hit.hops <= max_hops and hit.memory_id in self.memories and self.memories[hit.memory_id].user_id == user_id][:limit]

    def temporal_status(self, *, user_id, memory_ids, valid_at=None, known_at=None):
        self.last_temporal_query = (valid_at, known_at)
        return {memory_id: self.temporal_statuses.get(memory_id, "timeless")
                for memory_id in memory_ids
                if memory_id in self.memories and self.memories[memory_id].user_id == user_id}

    def delete_memory(self, *, user_id, memory_id):
        if self.fail_delete:
            raise RuntimeError("simulated Neo4j delete failure")
        memory = self.memories.get(memory_id)
        if memory and memory.user_id == user_id:
            del self.memories[memory_id]
            return True
        return False

    def close(self):
        pass


@pytest.fixture

def stores():
    return FakeVectorStore(), FakeGraphStore()


@pytest.fixture

def engine(stores):
    from minimemory_temporal.engine import HybridMemoryEngine
    vector, graph = stores
    encoder = MappingEncoder({
        "redis caching retrieval issue": (1.0, 0.0, 0.0),
        "semantic query about project architecture": (0.0, 1.0, 0.0),
        "vector only query": (0.0, 0.0, 1.0),
        "graph only query": (0.0, 1.0, 0.0),
    })
    return HybridMemoryEngine(
        encoder=encoder,
        vector_store=vector,
        graph_store=graph,
        vector_candidate_limit=10,
        graph_candidate_limit=10,
    )


def make_memory(memory_id, user_id="u1", content="content", vector=(1.0, 0.0, 0.0), importance=0.8):
    now = datetime.now(timezone.utc)
    return Memory(
        id=memory_id,
        user_id=user_id,
        content=content,
        memory_type=MemoryType.SEMANTIC,
        importance=importance,
        created_at=now,
        updated_at=now,
        embedding=tuple(vector),
    )


def graph_hit(memory_id, name="Redis", hops=0, score=1.0, evidence=()):
    return GraphHit(
        memory_id=memory_id,
        matched_entity=name,
        related_entity_type="technology",
        hops=hops,
        graph_score=score,
        evidence=tuple(evidence),
    )
