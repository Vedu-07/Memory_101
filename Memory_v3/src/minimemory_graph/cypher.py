"""Fixed Cypher templates. User content is always passed as parameters."""

CREATE_MEMORY = """
MERGE (u:User {user_id: $user_id})
MERGE (m:Memory {memory_id: $memory_id})
ON CREATE SET m.created_at = $created_at
SET m.content = $content,
    m.memory_type = $memory_type,
    m.importance = $importance,
    m.updated_at = $updated_at
MERGE (u)-[:OWNS]->(m)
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

CLEAR_MEMORY_LINKS = """
MATCH (m:Memory {memory_id: $memory_id})
OPTIONAL MATCH (m)-[r:MENTIONS|EVIDENCE_FOR]->()
WITH m, collect(r) AS relationships
FOREACH (relationship IN relationships | DELETE relationship)
RETURN m.memory_id AS memory_id
"""

FIND_MEMORY = """
MATCH (u:User {user_id: $user_id})-[:OWNS]->(m:Memory {memory_id: $memory_id})
RETURN m.memory_id AS memory_id,
       m.content AS content,
       m.memory_type AS memory_type,
       m.importance AS importance,
       m.created_at AS created_at,
       m.updated_at AS updated_at
"""

FIND_ENTITY_MEMORIES = """
MATCH (u:User {user_id: $user_id})-[:OWNS]->(m:Memory)-[:MENTIONS]->(e:Entity {entity_key: $entity_key})
RETURN DISTINCT m.memory_id AS memory_id,
       m.content AS content,
       m.memory_type AS memory_type,
       m.importance AS importance,
       e.name AS matched_entity
ORDER BY m.updated_at DESC
LIMIT $limit
"""

RELATED_MEMORIES = """
MATCH path = (start:Entity {entity_key: $start_key})-[:PARTICIPATES_IN*2..6]-(target:Entity)
WHERE target.entity_key <> start.entity_key
  AND length(path) / 2 <= $max_hops
MATCH (target)-[:PARTICIPATES_IN]-(fact:Fact)<-[:EVIDENCE_FOR]-(memory:Memory)
MATCH (user:User {user_id: $user_id})-[:OWNS]->(memory)
RETURN DISTINCT memory.memory_id AS memory_id,
       memory.content AS content,
       memory.memory_type AS memory_type,
       memory.importance AS importance,
       target.name AS related_entity,
       target.entity_type AS related_entity_type,
       length(path) / 2 AS hops
ORDER BY hops ASC, importance DESC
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
RETURN count(f) AS deleted_facts
"""

DELETE_ORPHAN_ENTITIES = """
MATCH (e:Entity)
WHERE NOT EXISTS { MATCH (e)-[:PARTICIPATES_IN]-(:Fact) }
  AND NOT EXISTS { MATCH (:Memory)-[:MENTIONS]->(e) }
DETACH DELETE e
RETURN count(e) AS deleted_entities
"""

ENSURE_SCHEMA = (
    "CREATE CONSTRAINT user_id_unique IF NOT EXISTS FOR (u:User) REQUIRE u.user_id IS UNIQUE",
    "CREATE CONSTRAINT memory_id_unique IF NOT EXISTS FOR (m:Memory) REQUIRE m.memory_id IS UNIQUE",
    "CREATE CONSTRAINT entity_key_unique IF NOT EXISTS FOR (e:Entity) REQUIRE e.entity_key IS UNIQUE",
    "CREATE CONSTRAINT fact_id_unique IF NOT EXISTS FOR (f:Fact) REQUIRE f.fact_id IS UNIQUE",
    "CREATE INDEX memory_type_index IF NOT EXISTS FOR (m:Memory) ON (m.memory_type)",
    "CREATE INDEX entity_normalized_name_index IF NOT EXISTS FOR (e:Entity) ON (e.normalized_name)",
)
