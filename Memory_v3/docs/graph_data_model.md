# MiniMemory v3 — Graph Data Model

## 1. Requirements driving the schema

We want to represent:

1. A user owns memories.
2. A memory mentions entities.
3. Entities participate in directed facts.
4. A memory supplies evidence for a fact.
5. A graph query can start from one entity and discover related memories over several relationship hops.
6. Users must not see another user's graph.

## 2. Schema

```text
(:User {user_id})
   -[:OWNS]->
(:Memory {
  memory_id, content, memory_type,
  importance, created_at, updated_at
})
   -[:MENTIONS]->
(:Entity {
  entity_key, name, normalized_name, entity_type
})

(:Entity)-[:PARTICIPATES_IN {role: 'subject'}]->(:Fact {
  fact_id, predicate, normalized_predicate,
  confidence, valid_from, valid_to
})<-[:PARTICIPATES_IN {role: 'object'}]-(:Entity)

(:Memory)-[:EVIDENCE_FOR]->(:Fact)
```

## 3. Why each node exists

### User

Tenant / ownership anchor. Every read is scoped through a `User` node and `OWNS` relationship.

### Memory

The original normalized memory text and memory metadata. It preserves the evidence that can later be retrieved and shown to the model. We do not throw away the memory text after extracting entities/facts.

### Entity

A real-world or application concept: person, project, technology, task, organization, incident, and so on. `entity_type` helps distinguish entities with similar names.

### Fact

A directed subject-predicate-object assertion represented as a node. Example: `MiniMemory -USES-> Qdrant`.

A Fact node can have confidence and validity dates and can be linked to multiple memory evidence records.

## 4. Why Fact is a node rather than only a relationship

If we only create:

```text
(Project)-[:USES]->(Database)
```

we can attach relationship properties, but a memory's provenance link cannot directly point to that relationship in the same simple way it points to a node.

Reification gives us:

```text
(Project)-[:PARTICIPATES_IN {role: 'subject'}]->(Fact)<-[:PARTICIPATES_IN {role: 'object'}]-(Database)
(Memory)-[:EVIDENCE_FOR]->(Fact)
```

Now facts are independently addressable. Later builds can attach correction records, sources, validity intervals, and confidence updates.

## 5. User scoping

Entity identifiers are SHA-256 hashes of:

```text
user_id | normalized_entity_type | normalized_entity_name
```

Fact identifiers are hashes of:

```text
user_id | subject_entity_key | normalized_predicate | object_entity_key
```

This deliberately duplicates an entity like `Qdrant` across users rather than sharing a global node. It is a simple isolation-first learning design. A production system might model shared global knowledge separately from private user-specific assertions, with explicit tenant-aware authorization.

This hash scheme is deterministic, not secret. It does not replace access control.

## 6. Constraints and indexes

`ensure_schema()` creates uniqueness constraints for:

- `User.user_id`
- `Memory.memory_id`
- `Entity.entity_key`
- `Fact.fact_id`

It also creates indexes for `Memory.memory_type` and `Entity.normalized_name`.

Uniqueness constraints prevent duplicate logical identities. Indexes support lookup. They are not substitutes for modeling or tenant authorization.

## 7. Contradictions and time

Example:

```text
(User)-[:OWNS]->(Memory A)-[:EVIDENCE_FOR]->(Fact: prefers Python)
(User)-[:OWNS]->(Memory B)-[:EVIDENCE_FOR]->(Fact: prefers Go)
```

Both fact nodes can coexist. v3 does not decide which is current. It preserves both assertions and their evidence. A later temporal/evolution build will decide whether they are contradictory, project-specific, historical, or compatible.

The `valid_from` and `valid_to` fields are foundations for valid-time modeling, but v3 does not yet implement a full bitemporal database. `created_at` is when the system recorded a memory; `valid_from` / `valid_to` describe when the assertion is believed to apply.

## 8. Known limitations

- Entities and facts are explicitly supplied by the caller; there is no LLM extraction.
- Entity resolution is exact after normalization; aliases and fuzzy matching are future work.
- Fact confidence is stored but not yet used in a graph reranker.
- Conflicting facts coexist; no automatic truth-maintenance policy exists.
- Vector and graph stores are not yet synchronized.
