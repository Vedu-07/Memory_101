from minimemory_temporal import graph_store


def test_cypher_uses_parameters_and_tenant_scope():
    for query in (graph_store.UPSERT_MEMORY, graph_store.FIND_ENTITY_MEMORIES, graph_store.RELATED_MEMORIES):
        assert "$user_id" in query
        assert "$memory_id" in query or query != graph_store.UPSERT_MEMORY
    assert "user_id: $user_id" in graph_store.FIND_ENTITY_MEMORIES
    assert "user_id: $user_id" in graph_store.RELATED_MEMORIES
    assert "$start_key" in graph_store.RELATED_MEMORIES
    assert "$max_hops" in graph_store.RELATED_MEMORIES


def test_related_query_caps_traversal_depth():
    assert "*2..6" in graph_store.RELATED_MEMORIES
    assert "length(path) / 2 <= $max_hops" in graph_store.RELATED_MEMORIES


def test_graph_write_runs_entities_and_facts_in_one_managed_transaction():
    source = graph_store.Neo4jGraphStore._upsert_tx.__code__
    assert source.co_argcount == 4
    # Transaction callback includes the memory, entity and fact writes.
    import inspect
    text = inspect.getsource(graph_store.Neo4jGraphStore._upsert_tx)
    assert "UPSERT_MEMORY" in text and "UPSERT_ENTITIES" in text and "UPSERT_FACTS" in text
