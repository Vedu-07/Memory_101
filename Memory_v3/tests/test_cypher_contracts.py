from minimemory_graph import cypher


def test_memory_reads_are_user_scoped():
    assert "User {user_id: $user_id}" in cypher.FIND_MEMORY
    assert "User {user_id: $user_id}" in cypher.FIND_ENTITY_MEMORIES
    assert "User {user_id: $user_id}" in cypher.RELATED_MEMORIES
    assert "User {user_id: $user_id}" in cypher.DELETE_MEMORY


def test_graph_schema_has_unique_identity_constraints():
    schema = "\n".join(cypher.ENSURE_SCHEMA)
    for label, prop in (
        ("User", "user_id"),
        ("Memory", "memory_id"),
        ("Entity", "entity_key"),
        ("Fact", "fact_id"),
    ):
        assert f":{label}) REQUIRE" in schema
        assert f"{prop} IS UNIQUE" in schema


def test_related_query_traverses_reified_fact_graph():
    assert "PARTICIPATES_IN*2..6" in cypher.RELATED_MEMORIES
    assert "EVIDENCE_FOR" in cypher.RELATED_MEMORIES
