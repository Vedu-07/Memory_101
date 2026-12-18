from __future__ import annotations

from typing import Any, Sequence

from .keys import entity_key, fact_key, normalize_name
from .models import EntityInput, FactInput, GraphEvidence, GraphHit, GraphMemoryInput


ENSURE_SCHEMA = (
    "CREATE CONSTRAINT hybrid_user_id_unique IF NOT EXISTS FOR (u:User) REQUIRE u.user_id IS UNIQUE",
    "CREATE CONSTRAINT hybrid_memory_id_unique IF NOT EXISTS FOR (m:Memory) REQUIRE m.memory_id IS UNIQUE",
    "CREATE CONSTRAINT hybrid_entity_key_unique IF NOT EXISTS FOR (e:Entity) REQUIRE e.entity_key IS UNIQUE",
    "CREATE CONSTRAINT hybrid_fact_id_unique IF NOT EXISTS FOR (f:Fact) REQUIRE f.fact_id IS UNIQUE",
    "CREATE INDEX hybrid_memory_type_index IF NOT EXISTS FOR (m:Memory) ON (m.memory_type)",
)

UPSERT_MEMORY = """
MERGE (u:User {user_id: $user_id})
MERGE (m:Memory {memory_id: $memory_id})
ON CREATE SET m.created_at = $created_at
SET m.user_id = $user_id,
    m.content = $content,
    m.memory_type = $memory_type,
    m.importance = $importance,
    m.updated_at = $updated_at
MERGE (u)-[:OWNS]->(m)
WITH m
OPTIONAL MATCH (m)-[old:MENTIONS|EVIDENCE_FOR]->()
WITH m, collect(old) AS old_relationships
FOREACH (relationship IN old_relationships | DELETE relationship)
RETURN m.memory_id AS memory_id
"""

UPSERT_ENTITIES = """
UNWIND $entities AS item
MERGE (e:Entity {entity_key: item.entity_key})
ON CREATE SET e.created_at = datetime()
SET e.name = item.name,
    e.normalized_name = item.normalized_name,
    e.entity_type = item.entity_type,
    e.updated_at = datetime()
WITH e
MATCH (m:Memory {memory_id: $memory_id})
MERGE (m)-[:MENTIONS]->(e)
RETURN count(e) AS linked_entities
"""

UPSERT_FACTS = """
UNWIND $facts AS item
MATCH (subject:Entity {entity_key: item.subject_key})
MATCH (object:Entity {entity_key: item.object_key})
MATCH (m:Memory {memory_id: $memory_id})
MERGE (f:Fact {fact_id: item.fact_id})
ON CREATE SET f.created_at = datetime()
SET f.predicate = item.predicate,
    f.normalized_predicate = item.normalized_predicate,
    f.confidence = item.confidence,
    f.valid_from = item.valid_from,
    f.valid_to = item.valid_to,
    f.updated_at = datetime()
MERGE (subject)-[:PARTICIPATES_IN {role: 'subject'}]->(f)
MERGE (object)-[:PARTICIPATES_IN {role: 'object'}]->(f)
MERGE (m)-[:EVIDENCE_FOR]->(f)
RETURN count(f) AS linked_facts
"""

FIND_ENTITY_MEMORIES = """
MATCH (u:User {user_id: $user_id})-[:OWNS]->(m:Memory)-[:MENTIONS]->
      (e:Entity {entity_key: $entity_key})
OPTIONAL MATCH (m)-[:EVIDENCE_FOR]->(f:Fact)
OPTIONAL MATCH (subject:Entity)-[:PARTICIPATES_IN {role: 'subject'}]->(f)
OPTIONAL MATCH (object:Entity)-[:PARTICIPATES_IN {role: 'object'}]->(f)
WITH m, e, collect(DISTINCT CASE WHEN f IS NULL THEN NULL ELSE {
    predicate: f.predicate,
    confidence: f.confidence,
    subject: subject.name,
    object: object.name,
    valid_from: f.valid_from,
    valid_to: f.valid_to
} END) AS evidence
RETURN m.memory_id AS memory_id,
       e.name AS matched_entity,
       e.entity_type AS related_entity_type,
       m.content AS content,
       evidence
ORDER BY m.updated_at DESC
LIMIT $limit
"""

RELATED_MEMORIES = """
MATCH path = (start:Entity {entity_key: $start_key})
              -[:PARTICIPATES_IN*2..6]-(target:Entity)
WHERE target.entity_key <> start.entity_key
  AND length(path) / 2 <= $max_hops
MATCH (target)-[:PARTICIPATES_IN]-(f:Fact)<-[:EVIDENCE_FOR]-(m:Memory)
MATCH (u:User {user_id: $user_id})-[:OWNS]->(m)
OPTIONAL MATCH (subject:Entity)-[:PARTICIPATES_IN {role: 'subject'}]->(f)
OPTIONAL MATCH (object:Entity)-[:PARTICIPATES_IN {role: 'object'}]->(f)
WITH m, target, length(path) / 2 AS hops,
     collect(DISTINCT {
         predicate: f.predicate,
         confidence: f.confidence,
         subject: subject.name,
         object: object.name,
         valid_from: f.valid_from,
         valid_to: f.valid_to
     }) AS evidence
RETURN DISTINCT m.memory_id AS memory_id,
       target.name AS matched_entity,
       target.entity_type AS related_entity_type,
       m.content AS content,
       hops,
       evidence
ORDER BY hops ASC, m.importance DESC
LIMIT $limit
"""

DELETE_MEMORY = """
MATCH (u:User {user_id: $user_id})-[:OWNS]->(m:Memory {memory_id: $memory_id})
DETACH DELETE m
RETURN $memory_id AS deleted_id
"""

DELETE_ORPHAN_FACTS = """
MATCH (f:Fact)
WHERE NOT EXISTS { MATCH (:Memory)-[:EVIDENCE_FOR]->(f) }
DETACH DELETE f
"""

DELETE_ORPHAN_ENTITIES = """
MATCH (e:Entity)
WHERE NOT EXISTS { MATCH (e)-[:PARTICIPATES_IN]-(:Fact) }
  AND NOT EXISTS { MATCH (:Memory)-[:MENTIONS]->(e) }
DETACH DELETE e
"""


class Neo4jGraphStore:
    """Neo4j adapter for entities, reified facts, and source-memory provenance."""

    def __init__(self, driver: Any, database: str = "neo4j") -> None:
        self.driver = driver
        self.database = database

    def ensure_schema(self) -> None:
        with self.driver.session(database=self.database) as session:
            for statement in ENSURE_SCHEMA:
                session.run(statement).consume()

    def upsert_memory(self, memory: GraphMemoryInput) -> None:
        entities, facts = self._prepare(memory)
        with self.driver.session(database=self.database) as session:
            session.execute_write(
                self._upsert_tx,
                memory,
                entities,
                facts,
            )

    @staticmethod
    def _upsert_tx(tx: Any, memory: GraphMemoryInput,
                   entities: list[dict[str, Any]], facts: list[dict[str, Any]]) -> None:
        record = tx.run(
            UPSERT_MEMORY,
            user_id=memory.user_id,
            memory_id=memory.memory_id,
            content=memory.content,
            memory_type=memory.memory_type.value,
            importance=memory.importance,
            created_at=memory.created_at.isoformat(),
            updated_at=memory.updated_at.isoformat(),
        ).single()
        if record is None:
            raise RuntimeError("Neo4j did not confirm the memory upsert.")
        if entities:
            tx.run(UPSERT_ENTITIES, memory_id=memory.memory_id, entities=entities).consume()
        if facts:
            tx.run(UPSERT_FACTS, memory_id=memory.memory_id, facts=facts).consume()

    @staticmethod
    def _prepare(memory: GraphMemoryInput) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        entities: dict[tuple[str, str], dict[str, Any]] = {}

        def add_entity(name: str, entity_type: str) -> dict[str, Any]:
            display_name = " ".join(name.split()).strip()
            display_type = " ".join(entity_type.split()).strip() or "concept"
            normalized_name = normalize_name(display_name)
            normalized_type = normalize_name(display_type)
            identity = (normalized_name, normalized_type)
            if identity not in entities:
                entities[identity] = {
                    "entity_key": entity_key(memory.user_id, display_name, display_type),
                    "name": display_name,
                    "normalized_name": normalized_name,
                    "entity_type": display_type,
                }
            return entities[identity]

        for entity in memory.entities:
            add_entity(entity.name, entity.entity_type)

        facts: list[dict[str, Any]] = []
        seen: set[str] = set()
        for item in memory.facts:
            subject = add_entity(item.subject, item.subject_type)
            obj = add_entity(item.object, item.object_type)
            predicate = " ".join(item.predicate.split()).strip()
            identifier = fact_key(
                memory.user_id,
                subject["entity_key"],
                predicate,
                obj["entity_key"],
            )
            if identifier in seen:
                continue
            seen.add(identifier)
            facts.append({
                "fact_id": identifier,
                "predicate": predicate,
                "normalized_predicate": normalize_name(predicate),
                "confidence": item.confidence,
                "valid_from": item.valid_from.isoformat() if item.valid_from else None,
                "valid_to": item.valid_to.isoformat() if item.valid_to else None,
                "subject_key": subject["entity_key"],
                "object_key": obj["entity_key"],
            })
        return list(entities.values()), facts

    def find_memories_for_entity(self, *, user_id: str, entity: EntityInput,
                                 limit: int = 50) -> list[GraphHit]:
        self._validate_limit(limit)
        key = entity_key(user_id, entity.name, entity.entity_type)
        with self.driver.session(database=self.database) as session:
            rows = session.execute_read(lambda tx: list(tx.run(
                FIND_ENTITY_MEMORIES,
                user_id=user_id,
                entity_key=key,
                limit=limit,
            )))
        hits = []
        for row in rows:
            evidence = self._parse_evidence(row.get("evidence", []))
            hits.append(GraphHit(
                memory_id=str(row["memory_id"]),
                matched_entity=str(row.get("matched_entity", entity.name)),
                related_entity_type=str(row.get("related_entity_type", entity.entity_type)),
                hops=0,
                graph_score=1.0,
                evidence=evidence,
            ))
        return hits

    def find_related_memories(self, *, user_id: str, entity: EntityInput,
                              max_hops: int = 2, limit: int = 50) -> list[GraphHit]:
        if max_hops < 1 or max_hops > 3:
            raise ValueError("max_hops must be between 1 and 3")
        self._validate_limit(limit)
        key = entity_key(user_id, entity.name, entity.entity_type)
        with self.driver.session(database=self.database) as session:
            rows = session.execute_read(lambda tx: list(tx.run(
                RELATED_MEMORIES,
                user_id=user_id,
                start_key=key,
                max_hops=max_hops,
                limit=limit,
            )))
        hits = []
        for row in rows:
            evidence = self._parse_evidence(row.get("evidence", []))
            hops = int(row.get("hops", 1))
            confidence = (sum(item.confidence for item in evidence) / len(evidence)) if evidence else 0.75
            path_factor = 1.0 / (1.0 + 0.5 * hops)
            hits.append(GraphHit(
                memory_id=str(row["memory_id"]),
                matched_entity=str(row.get("matched_entity", "")),
                related_entity_type=str(row.get("related_entity_type", "concept")),
                hops=hops,
                graph_score=path_factor * confidence,
                evidence=evidence,
            ))
        return hits

    def delete_memory(self, *, user_id: str, memory_id: str) -> bool:
        with self.driver.session(database=self.database) as session:
            def delete_tx(tx: Any) -> bool:
                record = tx.run(
                    DELETE_MEMORY,
                    user_id=user_id,
                    memory_id=memory_id,
                ).single()
                if record is None:
                    return False
                tx.run(DELETE_ORPHAN_FACTS).consume()
                tx.run(DELETE_ORPHAN_ENTITIES).consume()
                return True
            return bool(session.execute_write(delete_tx))

    def close(self) -> None:
        self.driver.close()

    @staticmethod
    def _validate_limit(limit: int) -> None:
        if not 1 <= limit <= 200:
            raise ValueError("limit must be between 1 and 200")

    @staticmethod
    def _parse_evidence(items: Sequence[dict[str, Any]] | None) -> tuple[GraphEvidence, ...]:
        output = []
        for item in items or ():
            if not item or not item.get("predicate"):
                continue
            output.append(GraphEvidence(
                predicate=str(item["predicate"]),
                confidence=float(item.get("confidence", 0.75)),
                subject=item.get("subject"),
                object=item.get("object"),
                valid_from=item.get("valid_from"),
                valid_to=item.get("valid_to"),
            ))
        return tuple(output)
