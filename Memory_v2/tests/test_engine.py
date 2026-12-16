from datetime import datetime, timezone, timedelta

import pytest

from minimemory import MemoryEngine, MemoryType

PYTHON_MEMORY = "User prefers Python for backend development."
PYTHON_QUERY = "Which programming language does the user enjoy for server-side work?"


def test_remember_persists_record_and_embedding(memory_engine):
    memory = memory_engine.remember("user-a", f"  {PYTHON_MEMORY}  ", MemoryType.SEMANTIC, 0.8)
    assert memory.content == PYTHON_MEMORY
    assert memory.embedding == (1.0, 0.0, 0.0)
    assert memory_engine.store.count() == 1


def test_retrieval_uses_vector_candidates_and_reranks(memory_engine):
    memory_engine.remember("user-a", PYTHON_MEMORY, MemoryType.SEMANTIC, 0.8)
    memory_engine.remember("user-a", "User loves cooking Italian food.", MemoryType.SEMANTIC, 0.8)
    results = memory_engine.retrieve("user-a", PYTHON_QUERY)
    assert results[0].memory.content == PYTHON_MEMORY
    assert results[0].similarity > 0.9


def test_retrieval_is_scoped_to_user(memory_engine):
    memory_engine.remember("user-a", PYTHON_MEMORY, MemoryType.SEMANTIC, 0.8)
    memory_engine.remember("user-b", "User loves cooking Italian food.", MemoryType.SEMANTIC, 1.0)
    results = memory_engine.retrieve("user-a", PYTHON_QUERY)
    assert results
    assert all(item.memory.user_id == "user-a" for item in results)


def test_min_similarity_filters_candidates(memory_engine):
    memory_engine.remember("user-a", PYTHON_MEMORY, MemoryType.SEMANTIC, 0.8)
    memory_engine.remember("user-a", "An unrelated memory about travel.", MemoryType.EPISODIC, 0.8)
    results = memory_engine.retrieve("user-a", PYTHON_QUERY, min_similarity=0.5)
    assert [item.memory.content for item in results] == [PYTHON_MEMORY]


def test_update_recomputes_vector_and_upserts(memory_engine):
    memory = memory_engine.remember("user-a", PYTHON_MEMORY, MemoryType.SEMANTIC, 0.8)
    updated = memory_engine.update(memory.id, content="User prefers Go for backend development.")
    assert updated is not None
    assert updated.embedding == (0.96, 0.25, 0.0)
    assert memory_engine.store.get(memory.id).content == "User prefers Go for backend development."


def test_forget_removes_old_low_importance(memory_engine):
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    old = memory_engine.remember(
        "user-a", "User loves cooking Italian food.", MemoryType.SEMANTIC, 0.1,
        memory_id="old-memory", now=now - timedelta(days=100),
    )
    recent = memory_engine.remember(
        "user-a", PYTHON_MEMORY, MemoryType.SEMANTIC, 0.9,
        memory_id="recent-memory", now=now,
    )
    removed = memory_engine.forget(max_age_days=60, max_importance=0.3, now=now)
    assert removed == [old.id]
    assert memory_engine.store.get(recent.id) is not None


def test_consolidation_upserts_kept_record_and_deletes_duplicate(memory_engine):
    first = memory_engine.remember(
        "user-a", "User prefers Go for backend development.",
        MemoryType.SEMANTIC, 0.7, memory_id="first",
    )
    second = memory_engine.remember(
        "user-a", "User likes Go for server-side projects.",
        MemoryType.SEMANTIC, 0.9, memory_id="second",
    )
    merged = memory_engine.consolidate("user-a", similarity_threshold=0.95)
    assert len(merged) == 1
    assert merged[0].id == first.id
    assert merged[0].importance == pytest.approx(0.9)
    assert memory_engine.store.get(second.id) is None
    assert memory_engine.store.count() == 1


def test_access_count_updates_after_retrieval(memory_engine):
    memory = memory_engine.remember("user-a", PYTHON_MEMORY, MemoryType.SEMANTIC, 0.8)
    memory_engine.retrieve("user-a", PYTHON_QUERY)
    assert memory_engine.store.get(memory.id).access_count == 1


def test_invalid_candidate_limit_is_rejected(memory_engine):
    with pytest.raises(ValueError, match="candidate_limit must be positive"):
        memory_engine.retrieve("user-a", PYTHON_QUERY, candidate_limit=0)


def test_close_delegates_to_store(memory_engine):
    memory_engine.close()  # The test repository exposes the same lifecycle method.
