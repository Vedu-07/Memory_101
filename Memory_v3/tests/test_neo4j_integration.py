"""Optional live Neo4j tests. Set NEO4J_URI to enable them."""

import os
import uuid

import pytest
from minimemory_graph import EntityInput, FactInput, GraphMemoryEngine, MemoryType

URI = os.getenv("NEO4J_URI")
USERNAME = os.getenv("NEO4J_USERNAME", "neo4j")
PASSWORD = os.getenv("NEO4J_PASSWORD")
DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")

pytestmark = pytest.mark.skipif(
    not (URI and PASSWORD),
    reason="Set NEO4J_URI and NEO4J_PASSWORD to run live integration tests",
)


def test_add_direct_and_multi_hop_graph_retrieval():
    suffix = uuid.uuid4().hex[:10]
    user_id = f"pytest-{suffix}"
    with GraphMemoryEngine(
        uri=URI,
        username=USERNAME,
        password=PASSWORD,
        database=DATABASE,
    ) as engine:
        engine.verify_connection()
        engine.initialize()
        engine.remember(
            user_id=user_id,
            content="Project Apollo uses Neo4j.",
            memory_type=MemoryType.SEMANTIC,
            importance=0.9,
            entities=[EntityInput("Project Apollo", "project"), EntityInput("Neo4j", "database")],
            facts=[FactInput("Project Apollo", "USES", "Neo4j", subject_type="project", object_type="database")],
        )
        engine.remember(
            user_id=user_id,
            content="The graph retrieval service queries Neo4j.",
            memory_type=MemoryType.PROCEDURAL,
            importance=0.8,
            entities=[EntityInput("Graph Retrieval Service", "component"), EntityInput("Neo4j", "database")],
            facts=[FactInput("Graph Retrieval Service", "QUERIES", "Neo4j", subject_type="component", object_type="database")],
        )

        direct = engine.retrieve_about(user_id=user_id, entity="Neo4j", entity_type="database")
        related = engine.retrieve_related(
            user_id=user_id,
            entity="Project Apollo",
            entity_type="project",
            max_hops=2,
        )

        assert len(direct) == 2
        assert any(item["related_entity"] == "Graph Retrieval Service" for item in related)


def test_user_scoping_does_not_return_another_users_graph():
    suffix = uuid.uuid4().hex[:10]
    owner = f"owner-{suffix}"
    stranger = f"stranger-{suffix}"
    with GraphMemoryEngine(
        uri=URI,
        username=USERNAME,
        password=PASSWORD,
        database=DATABASE,
    ) as engine:
        engine.initialize()
        engine.remember(
            user_id=owner,
            content="Owner remembers Redis.",
            memory_type=MemoryType.SEMANTIC,
            importance=0.8,
            entities=[EntityInput("Redis", "database")],
        )
        assert engine.retrieve_about(
            user_id=stranger,
            entity="Redis",
            entity_type="database",
        ) == []
