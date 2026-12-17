# MiniMemory v4 — Hybrid Memory Architecture

## What hybrid means in this project

v4 combines two independently useful retrieval views over the same logical memories:

- **Qdrant / vector retrieval:** finds memories whose embedding is close to the query embedding.
- **Neo4j / graph retrieval:** starts from explicitly supplied query entities, follows fact relationships, and returns memories that mention those entities or support connected facts.
- **Python / fusion:** combines the two ranked lists and prepares an evidence-bearing context string.

This is application-level hybrid retrieval across a vector database and a knowledge graph. It is different from Qdrant's own dense+sparse/BM25 hybrid queries: our two retrieval channels live in different databases and retrieve different kinds of evidence.

## Write path

```text
New experience
     |
     v
Memory formation (v4 receives normalized text + typed entities/facts)
     |
     +----------------------------+
     |                            |
     v                            v
Generate embedding           Prepare graph facts
     |                            |
     v                            v
Qdrant upsert                Neo4j transaction
     |                            |
     +-------------+--------------+
                   |
             same memory_id
```

A memory has one application `memory_id`, reused in both stores. Qdrant stores the vector and memory payload. Neo4j stores the memory node, mentioned entities, reified fact nodes, and evidence relationships.

### Why the write is not a distributed transaction

Qdrant and Neo4j do not share an ACID transaction. v4 writes the Qdrant point first, then writes Neo4j. If the graph write fails, it attempts a compensating Qdrant delete. If compensation also fails, `HybridWriteError` includes the memory ID for reconciliation. This is a small saga-like pattern, not a guarantee of atomic cross-database consistency.

Production systems often introduce an outbox, durable write intent, retries, idempotency keys, and a reconciliation worker. Those are beyond this learning build.

## Read path

```text
Query + authenticated user_id + query_entities
                 |
          +------+------+
          |             |
          v             v
    query embedding   graph seed entities
          |             |
          v             v
   Qdrant top-N      Neo4j direct entity lookup
   vector hits       + bounded graph traversal
          |             |
          +------+------+
                 |
           candidate union
                 |
       user ownership re-check
                 |
        reciprocal-rank fusion
                 |
       recency + importance blend
                 |
      top-k + graph provenance
                 |
         context formatting
```

## Why query entities are explicit

The API accepts `query_entities=[EntityInput(...)]`. v4 does not attempt automatic entity extraction. This is deliberate: it isolates the hybrid retrieval problem from the separate problems of entity extraction, canonicalization, and entity resolution. A later build can add an LLM or NER component that proposes seeds, with validation before graph traversal.

If `query_entities` is empty, v4 runs vector retrieval only.

## Candidate union and tenant checks

The engine unions memory IDs returned by both stores. Graph-only candidates are fetched from Qdrant with `get_many()` to obtain the canonical memory payload and embedding. The engine checks `memory.user_id == requested_user_id` even though Qdrant search and Neo4j queries are already scoped. This is defense in depth, not a replacement for API authentication and authorization.

Graph references that have no corresponding Qdrant memory are treated as consistency orphans and excluded from context. A production system should report and reconcile these rather than silently relying on them being rare.

## Output

Each `HybridRetrievalResult` contains:

- `memory`: canonical content and metadata from Qdrant;
- `vector_similarity` and `vector_rank`;
- `graph_score`, `graph_rank`, `graph_hops`, and `graph_evidence`;
- `sources`: `vector`, `graph`, or both;
- recency, importance, RRF score, and final score.

`build_context()` formats the top results. It does not call an LLM, and it does not claim that a graph edge is true merely because it exists; confidence and source evidence remain visible.

## Limitations

- Entities and facts are provided manually.
- No alias resolution, contradiction resolution, or automatic fact extraction.
- Qdrant and Neo4j have no shared transaction.
- Vector and graph retrieval quality still needs benchmark-based evaluation.
- The `user_id` supplied to the engine must come from trusted server-side authentication in a real application.
