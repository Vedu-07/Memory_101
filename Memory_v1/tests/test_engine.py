from datetime import datetime, timezone, timedelta

import pytest

from minimemory import MemoryEngine, MemoryType


PYTHON_MEMORY = "User prefers Python for backend development."
PYTHON_QUERY = "Which programming language does the user enjoy for server-side work?"
FOOD_MEMORY = "User loves cooking Italian food."


def test_remember_stores_an_embedding(mapping_encoder):
    engine = MemoryEngine(encoder=mapping_encoder)
    memory = engine.remember(
        user_id="user-a",
        content=f"  {PYTHON_MEMORY}  ",
        memory_type=MemoryType.SEMANTIC,
        importance=0.8,
    )
    assert memory.content == PYTHON_MEMORY
    assert memory.embedding == (1.0, 0.0, 0.0)
    assert engine.store.count() == 1


def test_retrieval_finds_semantic_match(mapping_encoder):
    engine = MemoryEngine(encoder=mapping_encoder)
    engine.remember("user-a", PYTHON_MEMORY, MemoryType.SEMANTIC, 0.8)
    engine.remember("user-a", FOOD_MEMORY, MemoryType.SEMANTIC, 0.8)

    results = engine.retrieve("user-a", PYTHON_QUERY)

    assert results[0].memory.content == PYTHON_MEMORY
    assert results[0].similarity > 0.9


def test_retrieval_is_scoped_to_user(mapping_encoder):
    engine = MemoryEngine(encoder=mapping_encoder)
    engine.remember("user-a", PYTHON_MEMORY, MemoryType.SEMANTIC, 0.8)
    engine.remember("user-b", FOOD_MEMORY, MemoryType.SEMANTIC, 1.0)

    results = engine.retrieve("user-a", PYTHON_QUERY)

    assert results
    assert all(result.memory.user_id == "user-a" for result in results)


def test_min_similarity_can_filter_irrelevant_memories(mapping_encoder):
    engine = MemoryEngine(encoder=mapping_encoder)
    engine.remember("user-a", PYTHON_MEMORY, MemoryType.SEMANTIC, 0.8)
    engine.remember("user-a", "An unrelated memory about travel.", MemoryType.EPISODIC, 0.8)

    results = engine.retrieve("user-a", PYTHON_QUERY, min_similarity=0.5)

    assert [result.memory.content for result in results] == [PYTHON_MEMORY]


def test_top_k_non_positive_returns_empty(mapping_encoder):
    engine = MemoryEngine(encoder=mapping_encoder)
    engine.remember("user-a", PYTHON_MEMORY, MemoryType.SEMANTIC, 0.8)
    assert engine.retrieve("user-a", PYTHON_QUERY, top_k=0) == []


def test_empty_query_is_rejected(mapping_encoder):
    engine = MemoryEngine(encoder=mapping_encoder)
    with pytest.raises(ValueError, match="Query cannot be empty"):
        engine.retrieve("user-a", "   ")


def test_update_content_recomputes_embedding(mapping_encoder):
    engine = MemoryEngine(encoder=mapping_encoder)
    memory = engine.remember("user-a", PYTHON_MEMORY, MemoryType.SEMANTIC, 0.8)
    updated = engine.update(memory.id, content="User prefers Go for backend development.")

    assert updated is not None
    assert updated.content == "User prefers Go for backend development."
    assert updated.embedding == (0.96, 0.25, 0.0)


def test_update_missing_id_returns_none(mapping_encoder):
    engine = MemoryEngine(encoder=mapping_encoder)
    assert engine.update("missing-id", importance=0.3) is None


def test_forgetting_removes_only_old_low_importance_memories(mapping_encoder):
    engine = MemoryEngine(encoder=mapping_encoder)
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    old_low = engine.remember(
        "user-a", FOOD_MEMORY, MemoryType.SEMANTIC, 0.1,
        memory_id="old-low", now=now - timedelta(days=100),
    )
    recent_high = engine.remember(
        "user-a", PYTHON_MEMORY, MemoryType.SEMANTIC, 0.9,
        memory_id="recent-high", now=now,
    )

    removed = engine.forget(max_age_days=60, max_importance=0.3, now=now)

    assert removed == [old_low.id]
    assert engine.store.get(recent_high.id) is not None


def test_consolidate_merges_similar_same_type_memories(mapping_encoder):
    engine = MemoryEngine(encoder=mapping_encoder)
    first = engine.remember(
        "user-a", "User prefers Go for backend development.",
        MemoryType.SEMANTIC, 0.7, memory_id="first",
    )
    second = engine.remember(
        "user-a", "User likes Go for server-side projects.",
        MemoryType.SEMANTIC, 0.9, memory_id="second",
    )

    merged = engine.consolidate("user-a", similarity_threshold=0.95)

    assert len(merged) == 1
    assert merged[0].id == first.id
    assert merged[0].importance == pytest.approx(0.9)
    assert engine.store.get(second.id) is None
    assert engine.store.count() == 1


def test_access_count_increments_for_retrieved_memories(mapping_encoder):
    engine = MemoryEngine(encoder=mapping_encoder)
    memory = engine.remember("user-a", PYTHON_MEMORY, MemoryType.SEMANTIC, 0.8)
    engine.retrieve("user-a", PYTHON_QUERY)
    assert memory.access_count == 1
