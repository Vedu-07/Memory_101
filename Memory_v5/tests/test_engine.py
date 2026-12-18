from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from minimemory_temporal import EntityInput, FactInput, MemoryType
from minimemory_temporal.engine import HybridConsistencyError, HybridMemoryEngine, HybridWriteError
from minimemory_temporal.models import GraphEvidence
from conftest import graph_hit, make_memory


def test_remember_writes_same_memory_id_to_both_stores(engine, stores):
    vector, graph = stores
    memory = engine.remember(
        user_id="u1",
        content="MiniMemory uses Qdrant for vector retrieval.",
        memory_type=MemoryType.SEMANTIC,
        importance=0.9,
        entities=[EntityInput("MiniMemory", "project"), EntityInput("Qdrant", "database")],
        facts=[FactInput("MiniMemory", "USES", "Qdrant", "project", "database", 0.99)],
    )
    assert memory.id in vector.memories
    assert memory.id in graph.memories
    assert vector.memories[memory.id].user_id == "u1"
    assert graph.memories[memory.id].user_id == "u1"


def test_vector_candidates_and_graph_candidates_are_fused(engine, stores):
    vector, graph = stores
    a = make_memory("a", content="Vector-ranked only memory", vector=(1, 0, 0), importance=0.8)
    b = make_memory("b", content="Memory found by vector and graph", vector=(0.9, 0.1, 0), importance=0.8)
    vector.add(a)
    vector.add(b)
    graph.memories.update({"a": SimpleNamespace(user_id="u1"), "b": SimpleNamespace(user_id="u1")})
    vector.search_order = ["a", "b"]
    graph.direct["MiniMemory"] = [graph_hit("b", name="MiniMemory")]
    results = engine.retrieve(
        user_id="u1",
        query="semantic query about project architecture",
        query_entities=[EntityInput("MiniMemory", "project")],
    )
    by_id = {item.memory.id: item for item in results}
    assert set(by_id) == {"a", "b"}
    assert by_id["b"].sources == ("vector", "graph")
    assert by_id["a"].sources == ("vector",)
    assert by_id["b"].score > by_id["a"].score


def test_graph_only_candidate_is_fetched_from_vector_store(engine, stores):
    vector, graph = stores
    c = make_memory("c", content="Graph expansion found this supporting memory", vector=(0, 1, 0))
    decoy = make_memory("decoy", content="A vector candidate outside graph expansion", vector=(0, 0, 1))
    vector.add(c)
    vector.add(decoy)
    vector.search_order = ["decoy", "c"]
    graph.memories["c"] = SimpleNamespace(user_id="u1")
    graph.related["MiniMemory"] = [graph_hit("c", name="Qdrant", hops=2, score=0.5)]
    results = engine.retrieve(
        user_id="u1",
        query="graph only query",
        query_entities=[EntityInput("MiniMemory", "project")],
        vector_candidate_limit=1,
    )
    by_id = {item.memory.id: item for item in results}
    assert "c" in by_id
    assert by_id["c"].sources == ("graph",)
    assert by_id["c"].vector_similarity is not None
    assert by_id["c"].vector_rank is None


def test_vector_only_retrieval_works_without_query_entities(engine, stores):
    vector, _ = stores
    vector.add(make_memory("v1", vector=(0, 0, 1)))
    results = engine.retrieve(user_id="u1", query="vector only query")
    assert results[0].memory.id == "v1"
    assert results[0].sources == ("vector",)
    assert results[0].rrf_score == pytest.approx(1.0)


def test_other_tenants_graph_candidate_is_not_returned(engine, stores):
    vector, graph = stores
    foreign = make_memory("foreign", user_id="u2", vector=(0, 1, 0))
    vector.add(foreign)
    graph.memories["foreign"] = SimpleNamespace(user_id="u2")
    graph.direct["MiniMemory"] = [graph_hit("foreign")]
    results = engine.retrieve(
        user_id="u1",
        query="semantic query about project architecture",
        query_entities=[EntityInput("MiniMemory", "project")],
    )
    assert results == []


def test_graph_write_failure_compensates_qdrant_write(engine, stores):
    vector, graph = stores
    graph.fail_upsert = True
    with pytest.raises(HybridWriteError, match="compensated"):
        engine.remember(user_id="u1", content="A memory", importance=0.5)
    assert vector.memories == {}


def test_vector_write_failure_does_not_write_graph(engine, stores):
    vector, graph = stores
    vector.fail_add = True
    with pytest.raises(RuntimeError, match="Qdrant outage"):
        engine.remember(user_id="u1", content="A memory", importance=0.5)
    assert graph.memories == {}


def test_forget_deletes_both_stores(engine, stores):
    vector, graph = stores
    memory = make_memory("m-delete")
    vector.add(memory)
    graph.memories["m-delete"] = SimpleNamespace(user_id="u1")
    assert engine.forget(user_id="u1", memory_id="m-delete") is True
    assert "m-delete" not in vector.memories
    assert "m-delete" not in graph.memories


def test_forget_detects_store_disagreement(engine, stores):
    vector, graph = stores
    vector.add(make_memory("only-vector"))
    with pytest.raises(HybridConsistencyError, match="disagreed"):
        engine.forget(user_id="u1", memory_id="only-vector")


def test_build_context_contains_source_labels_and_fact_evidence(engine, stores):
    vector, graph = stores
    memory = make_memory("m-context", content="Redis invalidation caused stale results.")
    vector.add(memory)
    graph.memories["m-context"] = SimpleNamespace(user_id="u1")
    graph.direct["Redis"] = [graph_hit(
        "m-context", name="Redis", evidence=(GraphEvidence("CAUSED", 0.95, "Redis", "StaleResults"),)
    )]
    results = engine.retrieve(
        user_id="u1",
        query="redis caching retrieval issue",
        query_entities=[EntityInput("Redis", "technology")],
    )
    context = engine.build_context(results)
    assert "sources=vector+graph" in context
    assert "Redis invalidation" in context
    assert "Redis -[CAUSED]-> StaleResults" in context


def test_context_truncation_is_bounded(engine):
    result = engine.remember(user_id="u1", content="Long memory " * 30, importance=0.5)
    # Build a retrieval result through normal retrieval, then enforce a tiny budget.
    output = engine.retrieve(user_id="u1", query="redis caching retrieval issue")
    context = engine.build_context(output, max_chars=70)
    assert len(context) <= 70
    assert "truncated" in context


def test_empty_and_invalid_inputs(engine):
    assert engine.retrieve(user_id="u1", query="valid", top_k=0) == []
    with pytest.raises(ValueError):
        engine.retrieve(user_id="", query="valid")
    with pytest.raises(ValueError):
        engine.remember(user_id="u1", content=" ", importance=0.5)
    with pytest.raises(ValueError):
        engine.remember(user_id="u1", content="valid", importance=1.5)


def test_forget_rejects_cross_tenant_memory(engine, stores):
    vector, graph = stores
    vector.add(make_memory("secret", user_id="u2"))
    graph.memories["secret"] = SimpleNamespace(user_id="u2")
    with pytest.raises(PermissionError):
        engine.forget(user_id="u1", memory_id="secret")
    assert "secret" in vector.memories
    assert "secret" in graph.memories


def test_vector_results_are_rechecked_for_tenant_ownership(engine, stores):
    vector, _ = stores
    foreign = make_memory("foreign-vector", user_id="u2", vector=(1, 0, 0))
    vector.add(foreign)
    # Simulate a faulty adapter returning a record despite a user filter.
    vector.search = lambda user_id, query_vector, limit=50: [
        __import__("minimemory_temporal.models", fromlist=["VectorSearchHit"]).VectorSearchHit(foreign, 1.0)
    ]
    results = engine.retrieve(user_id="u1", query="redis caching retrieval issue")
    assert results == []


def test_graph_delete_failure_compensates_vector_delete(engine, stores):
    vector, graph = stores
    original = make_memory("m-rollback-delete")
    vector.add(original)
    graph.memories["m-rollback-delete"] = SimpleNamespace(user_id="u1")
    graph.fail_delete = True
    with pytest.raises(HybridConsistencyError, match="compensated"):
        engine.forget(user_id="u1", memory_id="m-rollback-delete")
    assert vector.memories["m-rollback-delete"] is original
    assert "m-rollback-delete" in graph.memories


def test_temporal_retrieval_drops_memories_whose_facts_are_inactive(engine, stores):
    vector, graph = stores
    old = make_memory("old", content="Project uses Postgres.", vector=(1, 0, 0))
    current = make_memory("current", content="Project uses Qdrant.", vector=(0.9, 0.1, 0))
    vector.add(old)
    vector.add(current)
    graph.memories["old"] = SimpleNamespace(user_id="u1")
    graph.memories["current"] = SimpleNamespace(user_id="u1")
    graph.temporal_statuses.update({"old": "inactive", "current": "active"})

    results = engine.retrieve(
        user_id="u1", query="semantic query about project architecture", top_k=5,
        as_of=datetime(2026, 11, 3, tzinfo=timezone.utc),
        known_at=datetime(2026, 11, 3, tzinfo=timezone.utc),
    )

    assert [item.memory.id for item in results] == ["current"]
    assert graph.last_temporal_query == (
        datetime(2026, 11, 3, tzinfo=timezone.utc),
        datetime(2026, 11, 3, tzinfo=timezone.utc),
    )


def test_temporal_query_rejects_naive_as_of(engine):
    with pytest.raises(ValueError, match="timezone-aware"):
        engine.retrieve(
            user_id="u1", query="valid query",
            as_of=datetime(2026, 11, 3),
        )


def test_context_includes_temporal_snapshot(engine, stores):
    vector, _ = stores
    vector.add(make_memory("temporal-context", content="A historical memory."))
    valid_at = datetime(2026, 4, 1, tzinfo=timezone.utc)
    known_at = datetime(2026, 11, 3, tzinfo=timezone.utc)
    results = engine.retrieve(
        user_id="u1", query="redis caching retrieval issue",
        as_of=valid_at, known_at=known_at,
    )
    context = engine.build_context(results)
    assert "Temporal snapshot" in context
    assert "valid_at=2026-04-01T00:00:00+00:00" in context
    assert "known_at=2026-11-03T00:00:00+00:00" in context
