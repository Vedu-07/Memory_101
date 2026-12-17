from __future__ import annotations

from typing import Any, Sequence

from .models import EntityInput, FactInput, GraphMemory, MemoryType
from .store import Neo4jMemoryStore


class GraphMemoryEngine:
    """Small public API coordinating graph-memory formation and retrieval."""

    def __init__(
        self,
        *,
        uri: str,
        username: str,
        password: str,
        database: str = "neo4j",
    ) -> None:
        try:
            from neo4j import GraphDatabase
        except ImportError as exc:  # pragma: no cover - installation guidance
            raise RuntimeError(
                "Neo4j driver not installed. Run: python -m pip install -e ."
            ) from exc
        self.driver = GraphDatabase.driver(uri, auth=(username, password))
        self.database = database
        self.store = Neo4jMemoryStore(self.driver, database=database)

    def verify_connection(self) -> None:
        self.driver.verify_connectivity()

    def initialize(self) -> None:
        self.store.ensure_schema()

    def remember(
        self,
        *,
        user_id: str,
        content: str,
        memory_type: MemoryType = MemoryType.SEMANTIC,
        importance: float = 0.5,
        entities: Sequence[EntityInput] = (),
        facts: Sequence[FactInput] = (),
    ) -> dict[str, Any]:
        memory = GraphMemory.create(
            user_id=user_id,
            content=content,
            memory_type=memory_type,
            importance=importance,
            entities=entities,
            facts=facts,
        )
        return self.store.add_memory(memory)

    def retrieve_about(
        self,
        *,
        user_id: str,
        entity: str,
        entity_type: str = "concept",
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        return self.store.find_memories_for_entity(
            user_id=user_id,
            name=entity,
            entity_type=entity_type,
            limit=limit,
        )

    def retrieve_related(
        self,
        *,
        user_id: str,
        entity: str,
        entity_type: str = "concept",
        max_hops: int = 1,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        return self.store.find_related_memories(
            user_id=user_id,
            start_entity=entity,
            entity_type=entity_type,
            max_hops=max_hops,
            limit=limit,
        )

    def forget(self, *, user_id: str, memory_id: str) -> bool:
        return self.store.delete_memory(user_id=user_id, memory_id=memory_id)

    def close(self) -> None:
        self.driver.close()

    def __enter__(self) -> "GraphMemoryEngine":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
