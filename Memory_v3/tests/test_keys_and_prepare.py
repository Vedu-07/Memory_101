from datetime import datetime, timezone

import pytest

from minimemory_graph.keys import entity_key, normalize_name
from minimemory_graph.models import EntityInput, FactInput, GraphMemory, MemoryType
from minimemory_graph.prepare import prepare_memory


def test_entity_key_is_stable_and_normalized():
    assert entity_key("u1", "Neo4j", "Database") == entity_key("u1", " neo4j ", "database")


def test_entity_key_is_user_scoped():
    assert entity_key("u1", "Neo4j", "database") != entity_key("u2", "Neo4j", "database")


def test_normalization_collapses_whitespace_and_case():
    assert normalize_name("  Memory   Engine ") == "memory engine"


def test_prepare_memory_creates_entities_for_fact_endpoints():
    memory = GraphMemory.create(
        user_id="u1",
        content="MiniMemory uses Neo4j.",
        memory_type=MemoryType.SEMANTIC,
        importance=0.8,
        facts=[FactInput("MiniMemory", "USES", "Neo4j")],
    )
    prepared = prepare_memory(memory)
    assert len(prepared.entities) == 2
    assert len(prepared.facts) == 1
    assert prepared.facts[0]["predicate"] == "USES"


def test_duplicate_facts_in_one_memory_are_deduplicated():
    memory = GraphMemory.create(
        user_id="u1",
        content="A uses B.",
        memory_type=MemoryType.SEMANTIC,
        importance=0.8,
        facts=[FactInput("A", "USES", "B"), FactInput("A", "uses", "B")],
    )
    assert len(prepare_memory(memory).facts) == 1


def test_fact_confidence_must_be_in_range():
    memory = GraphMemory.create(
        user_id="u1",
        content="A uses B.",
        memory_type=MemoryType.SEMANTIC,
        importance=0.8,
        facts=[FactInput("A", "USES", "B", confidence=1.5)],
    )
    with pytest.raises(ValueError):
        prepare_memory(memory)


def test_naive_datetime_is_rejected_for_fact_validity():
    memory = GraphMemory.create(
        user_id="u1",
        content="A uses B.",
        memory_type=MemoryType.SEMANTIC,
        importance=0.8,
        facts=[FactInput("A", "USES", "B", valid_from=datetime(2026, 1, 1))],
    )
    with pytest.raises(ValueError):
        prepare_memory(memory)


def test_memory_importance_must_be_in_range():
    with pytest.raises(ValueError):
        GraphMemory.create(
            user_id="u1",
            content="remember this",
            memory_type=MemoryType.SEMANTIC,
            importance=1.1,
        )
