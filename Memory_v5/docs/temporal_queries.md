# Temporal querying in MiniMemory v5

## Current truth

```python
now = datetime.now(timezone.utc)
results = engine.retrieve(
    user_id="user-123",
    query="What is my current role?",
    query_entities=[EntityInput("Vedant", "person")],
    as_of=now,
    known_at=now,
)
```

## What was true at a past instant, using today's knowledge?

```python
as_of = datetime(2026, 4, 1, tzinfo=timezone.utc)
known_at = datetime.now(timezone.utc)
```

This asks what the system currently believes was true on April 1, 2026.

## What did the system believe at that past instant?

```python
as_of = datetime(2026, 4, 1, tzinfo=timezone.utc)
known_at = datetime(2026, 4, 1, tzinfo=timezone.utc)
```

This asks what was true on April 1 according to information recorded by that date.

## Inspect graph facts in Neo4j Browser

```cypher
MATCH (m:Memory)-[:EVIDENCE_FOR]->(f:TemporalFact)
MATCH (subject:Entity)-[:TEMPORAL_PARTICIPATES_IN {role: 'subject'}]->(f)
MATCH (object:Entity)-[:TEMPORAL_PARTICIPATES_IN {role: 'object'}]->(f)
RETURN m.memory_id,
       subject.name,
       f.predicate,
       object.name,
       f.valid_from,
       f.valid_to,
       f.recorded_from,
       f.recorded_to
ORDER BY f.recorded_from;
```

Find current knowledge versions for one slot:

```cypher
MATCH (f:TemporalFact {slot_id: $slot_id})
WHERE f.recorded_to IS NULL
RETURN f
ORDER BY f.valid_from;
```

## Half-open interval reminder

A fact valid on `[2026-01-01, 2026-02-01)` is valid at midnight on January 1, but not at midnight on February 1. This avoids double-counting adjacent intervals.
