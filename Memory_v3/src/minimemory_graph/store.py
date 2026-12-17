from __future__ import annotations

from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from neo4j import Driver

from . import cypher
from .keys import entity_key
from .models import GraphMemory
from .prepare import PreparedMemory, prepare_memory


class Neo4jMemoryStore:
    """Neo4j persistence and graph retrieval adapter.

    The driver is injected so the store can be unit-tested without a live DB.
    """

    def __init__(self, driver: Driver, database: str = "neo4j") -> None:
        self.driver = driver
        self.database = database

    def ensure_schema(self) -> None:
        with self.driver.session(database=self.database) as session:
            for statement in cypher.ENSURE_SCHEMA:
                session.run(statement).consume()

    def add_memory(self, memory: GraphMemory) -> dict[str, Any]:
        prepared = prepare_memory(memory)
        with self.driver.session(database=self.database) as session:
            return session.execute_write(self._add_memory_tx, prepared)

    @staticmethod
    def _add_memory_tx(tx: Any, prepared: PreparedMemory) -> dict[str, Any]:
        """All memory, entity, and fact writes happen in one transaction."""
        created = tx.run(cypher.CREATE_MEMORY, **prepared.memory).single()
        if created is None:
            raise RuntimeError("Neo4j did not return the created memory")

        if prepared.entities:
            tx.run(
                cypher.UPSERT_ENTITIES,
                memory_id=prepared.memory["memory_id"],
                entities=list(prepared.entities),
            ).consume()

        if prepared.facts:
            tx.run(
                cypher.UPSERT_FACTS,
                memory_id=prepared.memory["memory_id"],
                facts=list(prepared.facts),
            ).consume()

        return {"memory_id": created["memory_id"], "entities": len(prepared.entities), "facts": len(prepared.facts)}

    def get_memory(self, user_id: str, memory_id: str) -> dict[str, Any] | None:
        with self.driver.session(database=self.database) as session:
            record = session.execute_read(
                lambda tx: tx.run(
                    cypher.FIND_MEMORY,
                    user_id=user_id,
                    memory_id=memory_id,
                ).single()
            )
            return dict(record) if record is not None else None

    def find_memories_for_entity(
        self,
        *,
        user_id: str,
        name: str,
        entity_type: str = "concept",
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        if limit < 1 or limit > 100:
            raise ValueError("limit must be between 1 and 100")
        key = entity_key(user_id, name, entity_type)
        with self.driver.session(database=self.database) as session:
            records = session.execute_read(
                lambda tx: list(
                    tx.run(
                        cypher.FIND_ENTITY_MEMORIES,
                        user_id=user_id,
                        entity_key=key,
                        limit=limit,
                    )
                )
            )
        return [dict(record) for record in records]

    def find_related_memories(
        self,
        *,
        user_id: str,
        start_entity: str,
        entity_type: str = "concept",
        max_hops: int = 1,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        if max_hops < 1 or max_hops > 3:
            raise ValueError("max_hops must be between 1 and 3")
        if limit < 1 or limit > 100:
            raise ValueError("limit must be between 1 and 100")
        key = entity_key(user_id, start_entity, entity_type)
        with self.driver.session(database=self.database) as session:
            records = session.execute_read(
                lambda tx: list(
                    tx.run(
                        cypher.RELATED_MEMORIES,
                        user_id=user_id,
                        start_key=key,
                        max_hops=max_hops,
                        limit=limit,
                    )
                )
            )
        return [dict(record) for record in records]

    def delete_memory(self, *, user_id: str, memory_id: str) -> bool:
        with self.driver.session(database=self.database) as session:
            def delete_tx(tx: Any) -> bool:
                result = tx.run(
                    cypher.DELETE_MEMORY,
                    user_id=user_id,
                    memory_id=memory_id,
                ).single()
                if result is None:
                    return False
                tx.run(cypher.DELETE_ORPHAN_FACTS).consume()
                tx.run(cypher.DELETE_ORPHAN_ENTITIES).consume()
                return True

            return session.execute_write(delete_tx)
