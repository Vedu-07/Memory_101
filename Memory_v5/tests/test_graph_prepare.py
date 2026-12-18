from datetime import datetime, timezone

from minimemory_temporal.graph_store import Neo4jGraphStore
from minimemory_temporal.models import EntityInput, FactInput, GraphMemoryInput, MemoryType


def test_prepare_adds_fact_endpoints_as_entities_and_scopes_keys():
    memory = GraphMemoryInput.create(
        user_id="u1",
        content="MiniMemory uses Qdrant.",
        memory_type=MemoryType.SEMANTIC,
        importance=0.9,
        entities=[EntityInput("MiniMemory", "project")],
        facts=[FactInput("MiniMemory", "USES", "Qdrant", "project", "database", 0.99)],
        now=datetime(2026, 11, 3, tzinfo=timezone.utc),
    )
    entities, facts = Neo4jGraphStore._prepare(memory)
    assert {entity["name"] for entity in entities} == {"MiniMemory", "Qdrant"}
    assert facts[0]["predicate"] == "USES"
    assert facts[0]["confidence"] == 0.99


def test_entity_keys_are_tenant_scoped():
    one = GraphMemoryInput.create(
        user_id="u1", content="A", memory_type=MemoryType.SEMANTIC,
        importance=0.5, entities=[EntityInput("Redis", "database")],
    )
    two = GraphMemoryInput.create(
        user_id="u2", content="A", memory_type=MemoryType.SEMANTIC,
        importance=0.5, entities=[EntityInput("Redis", "database")],
    )
    one_entities, _ = Neo4jGraphStore._prepare(one)
    two_entities, _ = Neo4jGraphStore._prepare(two)
    assert one_entities[0]["entity_key"] != two_entities[0]["entity_key"]
