# Hybrid retrieval walkthrough — follow one query end to end

This document follows one request through MiniMemory v5.

## Example knowledge

The graph has these facts, each supported by at least one memory:

```text
Project Atlas -[USES]-> Qdrant
Qdrant -[RETURNS_CANDIDATES_TO]-> Memory Orchestrator
Memory Orchestrator -[USES]-> Neo4j
```

The vector store contains the original memory text and embeddings for all three statements.

## User question

> Which components are involved in Project Atlas memory retrieval?

The call is:

```python
results = engine.retrieve(
    user_id="hybrid-demo-user",
    query="Which components are involved in Project Atlas memory retrieval?",
    query_entities=[EntityInput("Project Atlas", "project")],
    top_k=5,
    max_graph_hops=2,
)
```

### Step 1: vector retrieval

The query is embedded by the same encoder used when memories were written. Qdrant searches the `hybrid_memories` collection with both the query vector and a `user_id` payload filter.

It might return:

| Vector rank | Memory | Cosine score |
|---:|---|---:|
| 1 | Project Atlas uses Qdrant... | 0.84 |
| 2 | Qdrant returns candidates... | 0.79 |
| 3 | Orchestrator combines vector and graph evidence... | 0.75 |

The numbers above are illustrative; real values depend on the model and corpus.

### Step 2: graph retrieval

The explicit seed `Project Atlas` is converted into a deterministic, user-scoped entity key.

Neo4j performs:

1. Direct entity lookup: memories that `MENTION` Project Atlas.
2. Bounded relationship traversal: follow entity → fact → entity paths up to two fact-hops, then find memories that provide evidence for facts involving the reached entities.

A possible graph ranking is:

| Graph rank | Memory | Hops | Why it was found |
|---:|---|---:|---|
| 1 | Project Atlas uses Qdrant... | 0 | Direct mention of seed entity |
| 2 | Qdrant returns candidates... | 1 | Connected through Qdrant |
| 3 | Orchestrator combines... | 2 | Connected through Qdrant and Orchestrator |

### Step 3: candidate union

Use `memory_id` as the cross-database join key. The union is deduplicated by ID. A memory found by both retrievers appears once, with both source labels.

Graph-only memory IDs are fetched from Qdrant for the canonical memory payload and vector. The engine rechecks the `user_id`; if there is no matching Qdrant record, the graph reference is excluded and should be reconciled.

### Step 4: reciprocal rank fusion

Raw cosine similarities and graph path scores are different kinds of numbers. Instead of adding them, MiniMemory uses ranks:

\[
RRF(d)=\frac{w_v}{k+r_v(d)}+\frac{w_g}{k+r_g(d)}
\]

With `k=60` and equal weights:

- rank 1 in both lists: `1/61 + 1/61 = 0.03279`;
- rank 2 in vector only: `1/62 = 0.01613`;
- rank 2 in graph only: `1/62 = 0.01613`.

A candidate supported by both sources gets two votes. The engine normalizes by the best possible RRF value for sources that returned any candidates in the current query.

### Step 5: temporal/value blend

The normalized RRF value is blended with recency and importance:

\[
Final = 0.65RRF_{norm}+0.20Recency+0.15Importance
\]

Recency is exponential half-life decay. Importance is the memory's stored scalar. The coefficients are starter values for experimentation, not learned or universally optimal weights.

### Step 6: context construction

`build_context()` includes:

- source labels (`vector`, `graph`, or both);
- original memory content;
- graph facts with confidence and any available validity dates;
- a character budget.

The method prepares text only. A later agent layer can decide how this context is inserted into a model prompt and how the answer cites or qualifies evidence.

## What this design deliberately does not do

- It does not extract entities automatically from the natural-language query.
- It does not infer a fact merely because two entities are semantically close.
- It does not treat graph traversal as proof of truth.
- It does not use RRF as a calibrated confidence score.
- It does not guarantee a distributed atomic write across Qdrant and Neo4j.
