# Cross-store consistency and failure modes

## Why this is harder than one database

One logical memory is represented twice:

1. Qdrant point: vector + memory payload.
2. Neo4j subgraph: memory node + entity/fact nodes + provenance edges.

There is no shared transaction manager across these backends in this project.

## v4 write protocol

1. Generate one memory ID and embedding.
2. Upsert Qdrant.
3. Upsert the Neo4j memory/entity/fact structure in one Neo4j managed transaction.
4. If step 3 fails, attempt to delete the Qdrant point.
5. If compensation fails, raise `HybridWriteError` with the memory ID.

This reduces the chance of one-sided data, but it is not full atomicity. The Neo4j callback is kept idempotent (`MERGE` and deterministic keys) because Neo4j managed transaction callbacks can be retried after transient failures.

## Delete protocol

`forget()` deletes the graph memory first, then the Qdrant point. If only one side reports deletion, or a backend errors, the engine raises `HybridConsistencyError`. Do not treat a mismatch as success.

## Reconciliation checklist

A production reconciliation job could:

- scan Qdrant `memory_id` payloads and Neo4j `Memory.memory_id` values;
- find IDs present in only one store;
- verify user ownership and source metadata;
- retry an idempotent upsert or delete according to a durable write-intent record;
- emit metrics and an audit record for every repair.

## Security

- Always derive `user_id` from authenticated server-side identity, not an arbitrary client field.
- Keep all Cypher values parameterized.
- Apply tenant filters in Qdrant and user-scoped graph patterns in Neo4j.
- Re-check ownership when merging candidates from independent stores.
- Use database credentials from secrets/environment; the Compose password is for local learning only.
