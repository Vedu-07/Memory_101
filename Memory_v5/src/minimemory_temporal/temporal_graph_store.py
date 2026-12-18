from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Any, Sequence

from .graph_store import (
    UPSERT_ENTITIES,
    UPSERT_MEMORY,
    Neo4jGraphStore,
)
from .keys import entity_key, normalize_name
from .models import EntityInput, FactInput, GraphEvidence, GraphHit, GraphMemoryInput
from .temporal import ensure_aware, intervals_overlap, normalize_predicate, subtract_interval


TEMPORAL_SCHEMA = (
    "CREATE CONSTRAINT temporal_fact_id_unique IF NOT EXISTS FOR (f:TemporalFact) REQUIRE f.fact_id IS UNIQUE",
    "CREATE INDEX temporal_fact_slot_index IF NOT EXISTS FOR (f:TemporalFact) ON (f.slot_id)",
    "CREATE INDEX temporal_fact_valid_from_index IF NOT EXISTS FOR (f:TemporalFact) ON (f.valid_from)",
    "CREATE INDEX temporal_fact_recorded_from_index IF NOT EXISTS FOR (f:TemporalFact) ON (f.recorded_from)",
)

DELETE_TEMPORAL_ORPHAN_FACTS = """
MATCH (f:TemporalFact)
WHERE NOT EXISTS { MATCH (:Memory)-[:EVIDENCE_FOR]->(f) }
DETACH DELETE f
"""

DELETE_TEMPORAL_ORPHAN_ENTITIES = """
MATCH (e:Entity)
WHERE NOT EXISTS { MATCH (e)-[:TEMPORAL_PARTICIPATES_IN]-() }
  AND NOT EXISTS { MATCH (e)-[:PARTICIPATES_IN]-() }
  AND NOT EXISTS { MATCH (:Memory)-[:MENTIONS]->(e) }
DETACH DELETE e
"""

GET_FACT_BY_ID = "MATCH (f:TemporalFact {fact_id: $fact_id}) RETURN f.fact_id AS fact_id"

FIND_OPEN_FUNCTIONAL_FACTS = """
MATCH (u:User {user_id: $user_id})-[:OWNS]->(:Memory)-[:EVIDENCE_FOR]->(old:TemporalFact)
WHERE old.slot_id = $slot_id
  AND old.recorded_to IS NULL
  AND old.object_key <> $object_key
OPTIONAL MATCH (:User {user_id: $user_id})-[:OWNS]->(source:Memory)-[:EVIDENCE_FOR]->(old)
WITH old, collect(DISTINCT source.memory_id) AS source_memory_ids
RETURN old.fact_id AS fact_id,
       old.predicate AS predicate,
       old.normalized_predicate AS normalized_predicate,
       old.confidence AS confidence,
       old.valid_from AS valid_from,
       old.valid_to AS valid_to,
       old.recorded_from AS recorded_from,
       old.subject_key AS subject_key,
       old.object_key AS object_key,
       old.subject_name AS subject_name,
       old.object_name AS object_name,
       old.slot_id AS slot_id,
       source_memory_ids
"""

CLOSE_RECORDED_VERSION = """
MATCH (old:TemporalFact {fact_id: $fact_id})
WHERE old.recorded_to IS NULL
SET old.recorded_to = datetime($recorded_at)
RETURN old.fact_id AS fact_id
"""

CREATE_CORRECTED_SNAPSHOT = """
MATCH (subject:Entity {entity_key: $subject_key})
MATCH (object:Entity {entity_key: $object_key})
MATCH (old:TemporalFact {fact_id: $old_fact_id})
CREATE (snapshot:TemporalFact {
    fact_id: $snapshot_id,
    slot_id: $slot_id,
    predicate: $predicate,
    normalized_predicate: $normalized_predicate,
    confidence: $confidence,
    valid_from: CASE WHEN $valid_from IS NULL THEN null ELSE datetime($valid_from) END,
    valid_to: CASE WHEN $valid_to IS NULL THEN null ELSE datetime($valid_to) END,
    recorded_from: datetime($recorded_from),
    recorded_to: null,
    subject_key: $subject_key,
    object_key: $object_key,
    subject_name: $subject_name,
    object_name: $object_name,
    created_at: datetime($recorded_from),
    revision_of: $old_fact_id
})
MERGE (subject)-[:TEMPORAL_PARTICIPATES_IN {role: 'subject'}]->(snapshot)
MERGE (object)-[:TEMPORAL_PARTICIPATES_IN {role: 'object'}]->(snapshot)
MERGE (snapshot)-[:REVISION_OF]->(old)
WITH snapshot
UNWIND $source_memory_ids AS source_id
MATCH (:User {user_id: $user_id})-[:OWNS]->(source:Memory {memory_id: source_id})
MERGE (source)-[:EVIDENCE_FOR]->(snapshot)
RETURN snapshot.fact_id AS fact_id
"""

CREATE_TEMPORAL_FACT = """
MATCH (subject:Entity {entity_key: $subject_key})
MATCH (object:Entity {entity_key: $object_key})
MATCH (m:Memory {memory_id: $memory_id})
CREATE (f:TemporalFact {
    fact_id: $fact_id,
    slot_id: $slot_id,
    predicate: $predicate,
    normalized_predicate: $normalized_predicate,
    confidence: $confidence,
    valid_from: CASE WHEN $valid_from IS NULL THEN null ELSE datetime($valid_from) END,
    valid_to: CASE WHEN $valid_to IS NULL THEN null ELSE datetime($valid_to) END,
    recorded_from: datetime($recorded_from),
    recorded_to: null,
    subject_key: $subject_key,
    object_key: $object_key,
    subject_name: $subject_name,
    object_name: $object_name,
    created_at: datetime($recorded_from)
})
MERGE (subject)-[:TEMPORAL_PARTICIPATES_IN {role: 'subject'}]->(f)
MERGE (object)-[:TEMPORAL_PARTICIPATES_IN {role: 'object'}]->(f)
MERGE (m)-[:EVIDENCE_FOR]->(f)
WITH f
UNWIND $superseded_ids AS old_id
MATCH (old:TemporalFact {fact_id: old_id})
MERGE (f)-[:SUPERSEDES]->(old)
RETURN f.fact_id AS fact_id
"""

TEMPORAL_FILTER = """(
    (f.valid_from IS NULL OR f.valid_from <= datetime($valid_at))
    AND (f.valid_to IS NULL OR datetime($valid_at) < f.valid_to)
    AND f.recorded_from <= datetime($known_at)
    AND (f.recorded_to IS NULL OR datetime($known_at) < f.recorded_to)
)"""

FIND_ENTITY_MEMORIES_AT_TIME = f"""
MATCH (u:User {{user_id: $user_id}})-[:OWNS]->(m:Memory)-[:MENTIONS]->
      (e:Entity {{entity_key: $entity_key}})
OPTIONAL MATCH (m)-[:EVIDENCE_FOR]->(all_fact:TemporalFact)
WITH m, e, collect(DISTINCT all_fact) AS all_facts
WITH m, e, all_facts,
     [fact IN all_facts WHERE fact IS NOT NULL AND {TEMPORAL_FILTER.replace('f.', 'fact.')}] AS active_facts
WHERE size(all_facts) = 0 OR size(active_facts) > 0
UNWIND CASE WHEN size(active_facts) = 0 THEN [null] ELSE active_facts END AS f
OPTIONAL MATCH (subject:Entity)-[:TEMPORAL_PARTICIPATES_IN {{role: 'subject'}}]->(f)
OPTIONAL MATCH (object:Entity)-[:TEMPORAL_PARTICIPATES_IN {{role: 'object'}}]->(f)
WITH m, e, collect(DISTINCT CASE WHEN f IS NULL THEN NULL ELSE {{
    predicate: f.predicate,
    confidence: f.confidence,
    subject: subject.name,
    object: object.name,
    valid_from: toString(f.valid_from),
    valid_to: toString(f.valid_to),
    recorded_from: toString(f.recorded_from),
    recorded_to: toString(f.recorded_to)
}} END) AS evidence
RETURN m.memory_id AS memory_id,
       e.name AS matched_entity,
       e.entity_type AS related_entity_type,
       m.content AS content,
       evidence
ORDER BY m.updated_at DESC
LIMIT $limit
"""

RELATED_MEMORIES_AT_TIME = f"""
MATCH path = (start:Entity {{entity_key: $start_key}})
              -[:TEMPORAL_PARTICIPATES_IN*2..6]-(target:Entity)
WHERE target.entity_key <> start.entity_key
  AND length(path) / 2 <= $max_hops
  AND all(node IN nodes(path) WHERE NOT node:TemporalFact OR (
      (node.valid_from IS NULL OR node.valid_from <= datetime($valid_at))
      AND (node.valid_to IS NULL OR datetime($valid_at) < node.valid_to)
      AND node.recorded_from <= datetime($known_at)
      AND (node.recorded_to IS NULL OR datetime($known_at) < node.recorded_to)
  ))
MATCH (target)-[:TEMPORAL_PARTICIPATES_IN]-(f:TemporalFact)<-[:EVIDENCE_FOR]-(m:Memory)
WHERE {TEMPORAL_FILTER}
MATCH (u:User {{user_id: $user_id}})-[:OWNS]->(m)
OPTIONAL MATCH (subject:Entity)-[:TEMPORAL_PARTICIPATES_IN {{role: 'subject'}}]->(f)
OPTIONAL MATCH (object:Entity)-[:TEMPORAL_PARTICIPATES_IN {{role: 'object'}}]->(f)
WITH m, target, length(path) / 2 AS hops,
     collect(DISTINCT {{
         predicate: f.predicate,
         confidence: f.confidence,
         subject: subject.name,
         object: object.name,
         valid_from: toString(f.valid_from),
         valid_to: toString(f.valid_to),
         recorded_from: toString(f.recorded_from),
         recorded_to: toString(f.recorded_to)
     }}) AS evidence
RETURN DISTINCT m.memory_id AS memory_id,
       target.name AS matched_entity,
       target.entity_type AS related_entity_type,
       m.content AS content,
       hops,
       evidence
ORDER BY hops ASC, m.importance DESC
LIMIT $limit
"""

MEMORY_TEMPORAL_STATUS = f"""
MATCH (u:User {{user_id: $user_id}})-[:OWNS]->(m:Memory)
WHERE m.memory_id IN $memory_ids
OPTIONAL MATCH (m)-[:EVIDENCE_FOR]->(f:TemporalFact)
WITH m, collect(DISTINCT f) AS facts
WITH m, facts,
     size([fact IN facts WHERE fact IS NOT NULL AND (
         (fact.valid_from IS NULL OR fact.valid_from <= datetime($valid_at))
         AND (fact.valid_to IS NULL OR datetime($valid_at) < fact.valid_to)
         AND fact.recorded_from <= datetime($known_at)
         AND (fact.recorded_to IS NULL OR datetime($known_at) < fact.recorded_to)
     )]) AS active_count
RETURN m.memory_id AS memory_id,
       size(facts) AS total_fact_count,
       active_count
"""


class TemporalNeo4jGraphStore(Neo4jGraphStore):
    """Neo4j graph adapter with valid-time + recorded-time fact versions."""

    DEFAULT_FUNCTIONAL_PREDICATES = frozenset({
        "WORKS_AT", "LIVES_IN", "CURRENT_ROLE", "PRIMARY_DATABASE",
        "HAS_PRIMARY_LANGUAGE", "REPORTS_TO",
    })

    def __init__(
        self,
        driver: Any,
        database: str = "neo4j",
        functional_predicates: Sequence[str] | None = None,
    ) -> None:
        super().__init__(driver, database=database)
        source = self.DEFAULT_FUNCTIONAL_PREDICATES if functional_predicates is None else functional_predicates
        self.functional_predicates = frozenset(normalize_predicate(item) for item in source)

    def ensure_schema(self) -> None:
        super().ensure_schema()
        with self.driver.session(database=self.database) as session:
            for statement in TEMPORAL_SCHEMA:
                session.run(statement).consume()

    def upsert_memory(self, memory: GraphMemoryInput) -> None:
        entities, facts = self._prepare_temporal(memory, self.functional_predicates)
        with self.driver.session(database=self.database) as session:
            session.execute_write(self._upsert_temporal_tx, memory, entities, facts,
                                  self.functional_predicates)

    @staticmethod
    def _upsert_temporal_tx(
        tx: Any,
        memory: GraphMemoryInput,
        entities: list[dict[str, Any]],
        facts: list[dict[str, Any]],
        functional_predicates: frozenset[str],
    ) -> None:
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

        for item in facts:
            # A retry of the same memory write must not close the fact it just created.
            existing = tx.run(GET_FACT_BY_ID, fact_id=item["fact_id"]).single()
            if existing is not None:
                tx.run(
                    "MATCH (m:Memory {memory_id: $memory_id}), (f:TemporalFact {fact_id: $fact_id}) "
                    "MERGE (m)-[:EVIDENCE_FOR]->(f)",
                    memory_id=memory.memory_id,
                    fact_id=item["fact_id"],
                ).consume()
                continue

            superseded_ids: list[str] = []
            if item["normalized_predicate"] in functional_predicates:
                prior_rows = list(tx.run(
                    FIND_OPEN_FUNCTIONAL_FACTS,
                    user_id=memory.user_id,
                    slot_id=item["slot_id"],
                    object_key=item["object_key"],
                ))
                for prior in prior_rows:
                    prior_data = dict(prior)
                    prior_id = str(prior_data["fact_id"])
                    prior_recorded_from = prior_data.get("recorded_from")
                    if hasattr(prior_recorded_from, "to_native"):
                        prior_recorded_from = prior_recorded_from.to_native()
                    incoming_recorded_at = datetime.fromisoformat(item["recorded_from"])
                    if prior_recorded_from is not None and incoming_recorded_at <= prior_recorded_from:
                        raise ValueError("recorded_from must be later than the fact version being revised")
                    old_valid_from = prior_data.get("valid_from")
                    old_valid_to = prior_data.get("valid_to")
                    old_from_dt = old_valid_from.to_native() if hasattr(old_valid_from, "to_native") else old_valid_from
                    old_to_dt = old_valid_to.to_native() if hasattr(old_valid_to, "to_native") else old_valid_to
                    new_from_dt = datetime.fromisoformat(item["valid_from"])
                    new_to_dt = datetime.fromisoformat(item["valid_to"]) if item["valid_to"] else None
                    fragments = subtract_interval(old_from_dt, old_to_dt, new_from_dt, new_to_dt)
                    # Non-overlapping assertions can both be true at different times.
                    if fragments == ((old_from_dt, old_to_dt),):
                        continue
                    superseded_ids.append(prior_id)
                    tx.run(
                        CLOSE_RECORDED_VERSION,
                        fact_id=prior_id,
                        recorded_at=item["recorded_from"],
                    ).consume()
                    source_ids = [str(value) for value in prior_data.get("source_memory_ids", []) if value]
                    for fragment_index, (fragment_start, fragment_end) in enumerate(fragments):
                        if not source_ids:
                            continue
                        snapshot_id = hashlib.sha256(
                            f"snapshot|{item['fact_id']}|{prior_id}|{fragment_index}|{fragment_start}|{fragment_end}".encode("utf-8")
                        ).hexdigest()
                        tx.run(
                            CREATE_CORRECTED_SNAPSHOT,
                            snapshot_id=snapshot_id,
                            old_fact_id=prior_id,
                            slot_id=prior_data["slot_id"],
                            predicate=prior_data["predicate"],
                            normalized_predicate=prior_data["normalized_predicate"],
                            confidence=float(prior_data["confidence"]),
                            valid_from=fragment_start.isoformat() if fragment_start else None,
                            valid_to=fragment_end.isoformat() if fragment_end else None,
                            recorded_from=item["recorded_from"],
                            subject_key=prior_data["subject_key"],
                            object_key=prior_data["object_key"],
                            subject_name=prior_data["subject_name"],
                            object_name=prior_data["object_name"],
                            source_memory_ids=source_ids,
                            user_id=memory.user_id,
                        ).consume()

            tx.run(
                CREATE_TEMPORAL_FACT,
                memory_id=memory.memory_id,
                fact_id=item["fact_id"],
                slot_id=item["slot_id"],
                predicate=item["predicate"],
                normalized_predicate=item["normalized_predicate"],
                confidence=item["confidence"],
                valid_from=item["valid_from"],
                valid_to=item["valid_to"],
                recorded_from=item["recorded_from"],
                subject_key=item["subject_key"],
                object_key=item["object_key"],
                subject_name=item["subject_name"],
                object_name=item["object_name"],
                superseded_ids=superseded_ids,
            ).consume()

    def delete_memory(self, *, user_id: str, memory_id: str) -> bool:
        with self.driver.session(database=self.database) as session:
            def delete_tx(tx: Any) -> bool:
                record = tx.run(
                    "MATCH (u:User {user_id: $user_id})-[:OWNS]->(m:Memory {memory_id: $memory_id}) "
                    "DETACH DELETE m RETURN $memory_id AS deleted_id",
                    user_id=user_id, memory_id=memory_id,
                ).single()
                if record is None:
                    return False
                tx.run(DELETE_TEMPORAL_ORPHAN_FACTS).consume()
                tx.run(DELETE_TEMPORAL_ORPHAN_ENTITIES).consume()
                return True
            return bool(session.execute_write(delete_tx))

    @staticmethod
    def _prepare_temporal(
        memory: GraphMemoryInput,
        functional_predicates: Sequence[str] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        functional = frozenset(
            normalize_predicate(item) for item in (
                TemporalNeo4jGraphStore.DEFAULT_FUNCTIONAL_PREDICATES
                if functional_predicates is None else functional_predicates
            )
        )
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
        seen_assertions: set[tuple[str, str, str, str]] = set()
        for item in memory.facts:
            subject = add_entity(item.subject, item.subject_type)
            obj = add_entity(item.object, item.object_type)
            predicate = normalize_predicate(item.predicate)
            slot_raw = "|".join((memory.user_id, subject["entity_key"], predicate))
            slot_id = hashlib.sha256(slot_raw.encode("utf-8")).hexdigest()
            valid_from = item.valid_from or memory.created_at
            valid_to = item.valid_to
            if valid_to is not None and valid_to <= valid_from:
                raise ValueError("Fact valid_to must be later than valid_from.")
            assertion_signature = (
                slot_id, obj["entity_key"], valid_from.isoformat(),
                valid_to.isoformat() if valid_to else "<unbounded>",
            )
            if assertion_signature in seen_assertions:
                continue
            seen_assertions.add(assertion_signature)
            if predicate in functional:
                for previous in facts:
                    if previous["slot_id"] == slot_id and previous["object_key"] != obj["entity_key"]:
                        previous_start = datetime.fromisoformat(previous["valid_from"])
                        previous_end = datetime.fromisoformat(previous["valid_to"]) if previous["valid_to"] else None
                        if intervals_overlap(previous_start, previous_end, valid_from, valid_to):
                            raise ValueError(
                                f"One memory cannot assert overlapping values for functional predicate {predicate}."
                            )
            raw_id = "|".join((memory.user_id, memory.memory_id, slot_id, obj["entity_key"],
                               valid_from.isoformat(), valid_to.isoformat() if valid_to else "<unbounded>"))
            fact_id = hashlib.sha256(raw_id.encode("utf-8")).hexdigest()
            facts.append({
                "fact_id": fact_id,
                "slot_id": slot_id,
                "predicate": predicate,
                "normalized_predicate": predicate,
                "confidence": item.confidence,
                "valid_from": valid_from.isoformat(),
                "valid_to": valid_to.isoformat() if valid_to else None,
                "recorded_from": memory.created_at.isoformat(),
                "subject_key": subject["entity_key"],
                "object_key": obj["entity_key"],
                "subject_name": subject["name"],
                "object_name": obj["name"],
            })
        return list(entities.values()), facts

    def find_memories_for_entity(
        self, *, user_id: str, entity: EntityInput, limit: int = 50,
        valid_at: datetime | None = None, known_at: datetime | None = None,
    ) -> list[GraphHit]:
        self._validate_limit(limit)
        valid_at, known_at = self._query_times(valid_at, known_at)
        key = entity_key(user_id, entity.name, entity.entity_type)
        with self.driver.session(database=self.database) as session:
            rows = session.execute_read(lambda tx: list(tx.run(
                FIND_ENTITY_MEMORIES_AT_TIME,
                user_id=user_id, entity_key=key, limit=limit,
                valid_at=valid_at.isoformat(), known_at=known_at.isoformat(),
            )))
        hits = []
        for row in rows:
            evidence = self._parse_temporal_evidence(row.get("evidence", []))
            hits.append(GraphHit(
                memory_id=str(row["memory_id"]),
                matched_entity=str(row.get("matched_entity", entity.name)),
                related_entity_type=str(row.get("related_entity_type", entity.entity_type)),
                hops=0,
                graph_score=1.0,
                evidence=evidence,
            ))
        return hits

    def find_related_memories(
        self, *, user_id: str, entity: EntityInput, max_hops: int = 2,
        limit: int = 50, valid_at: datetime | None = None,
        known_at: datetime | None = None,
    ) -> list[GraphHit]:
        if max_hops < 1 or max_hops > 3:
            raise ValueError("max_hops must be between 1 and 3")
        self._validate_limit(limit)
        valid_at, known_at = self._query_times(valid_at, known_at)
        key = entity_key(user_id, entity.name, entity.entity_type)
        with self.driver.session(database=self.database) as session:
            rows = session.execute_read(lambda tx: list(tx.run(
                RELATED_MEMORIES_AT_TIME,
                user_id=user_id, start_key=key, max_hops=max_hops, limit=limit,
                valid_at=valid_at.isoformat(), known_at=known_at.isoformat(),
            )))
        hits = []
        for row in rows:
            evidence = self._parse_temporal_evidence(row.get("evidence", []))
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

    def temporal_status(
        self, *, user_id: str, memory_ids: Sequence[str],
        valid_at: datetime | None = None, known_at: datetime | None = None,
    ) -> dict[str, str]:
        if not memory_ids:
            return {}
        valid_at, known_at = self._query_times(valid_at, known_at)
        with self.driver.session(database=self.database) as session:
            rows = session.execute_read(lambda tx: list(tx.run(
                MEMORY_TEMPORAL_STATUS,
                user_id=user_id,
                memory_ids=list(memory_ids),
                valid_at=valid_at.isoformat(),
                known_at=known_at.isoformat(),
            )))
        statuses: dict[str, str] = {}
        for row in rows:
            total = int(row["total_fact_count"] or 0)
            active = int(row["active_count"] or 0)
            status = "timeless" if total == 0 else ("active" if active > 0 else "inactive")
            statuses[str(row["memory_id"])] = status
        return statuses

    @staticmethod
    def _query_times(valid_at: datetime | None, known_at: datetime | None) -> tuple[datetime, datetime]:
        now = datetime.now(timezone.utc)
        valid_value = ensure_aware(valid_at or now, "valid_at")
        known_value = ensure_aware(known_at or now, "known_at")
        return valid_value, known_value

    @staticmethod
    def _parse_temporal_evidence(items: Sequence[dict[str, Any]] | None) -> tuple[GraphEvidence, ...]:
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
                recorded_from=item.get("recorded_from"),
                recorded_to=item.get("recorded_to"),
            ))
        return tuple(output)
