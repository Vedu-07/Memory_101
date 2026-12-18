# MiniMemory v5 — Bitemporal Hybrid Memory

MiniMemory v5 builds on v4's Qdrant + Neo4j hybrid retrieval and adds **bitemporal fact versioning**.

It distinguishes two independent time axes:

- **Valid time:** when a fact was true in the modeled world.
- **Recorded/transaction time:** when the system knew or stored that version of the fact.

This lets the engine answer both “What was true then, using today's knowledge?” and “What did the system believe then?”.

## What changed from v4?

- Neo4j `Fact` nodes now have `valid_from`, `valid_to`, `recorded_from`, and `recorded_to` temporal properties.
- Conflicting assertions on configured functional predicates close the previous knowledge-time version and create corrected snapshots.
- Finite corrections preserve unaffected left/right portions of an old interval.
- Non-overlapping assertions do not supersede one another.
- Graph traversal filters facts on both time dimensions.
- Vector candidates whose graph-backed facts are all inactive for the requested temporal snapshot are excluded; memories without temporal facts are considered timeless.
- `TemporalFactLedger` is a pure-Python reference implementation for learning and deterministic tests.

Read `docs/temporal_model.md` first, then `docs/temporal_conflicts.md` and `docs/temporal_queries.md`.

## Architecture

```text
                              Query
                                |
                  +-------------+-------------+
                  |                           |
             Query embedding              Query entities
                  |                           |
                  v                           v
               Qdrant                   Neo4j temporal graph
          semantic candidates          fact/path candidates
                  |                           |
                  +-------------+-------------+
                                |
                      Validate tenant ownership
                                |
                  Evaluate valid_at + known_at
                                |
                      Reciprocal Rank Fusion
                                |
                       Recency + importance
                                |
                          Top-k memories
                                |
                    Evidence + temporal context
```

## Temporal data model

| Field | Meaning |
|---|---|
| `valid_from` | Inclusive beginning of truth in the modeled world |
| `valid_to` | Exclusive end of truth in the modeled world |
| `recorded_from` | Inclusive beginning of this system-knowledge version |
| `recorded_to` | Exclusive end of this system-knowledge version |

All intervals use half-open semantics `[start, end)`. `None` means unbounded. Timestamps must be timezone-aware; comparisons are normalized to UTC.

When a conflicting value arrives for a configured functional predicate, the engine only revises old assertions whose valid intervals overlap the new assertion. It closes the old recorded-time version, creates current-knowledge snapshots for the portions of the old valid interval that remain true, and inserts the new assertion. The old knowledge-time version remains queryable.

Default functional predicates:

- `WORKS_AT`
- `LIVES_IN`
- `CURRENT_ROLE`
- `PRIMARY_DATABASE`
- `HAS_PRIMARY_LANGUAGE`
- `REPORTS_TO`

These defaults are a learning policy. Relations such as `LIKES_LANGUAGE`, `KNOWS`, or `USES_TOOL` may legitimately have multiple simultaneous objects and are not functional by default. Configure the set for your domain.

## Requirements

- Python 3.11+
- Docker Desktop / Docker Engine
- Qdrant and Neo4j (started with the included Compose file)
- Optional real embeddings: Sentence Transformers model weights are downloaded on the first real-encoder call unless cached.

## 1. Start both databases

From the project directory:

```powershell
Copy-Item .env.example .env
docker compose up -d
docker compose ps
```

The services are exposed at:

- Qdrant REST: http://localhost:6333
- Qdrant dashboard: http://localhost:6333/dashboard
- Neo4j Browser: http://localhost:7474
- Neo4j Bolt: bolt://localhost:7687

The Compose Neo4j password is for local learning only. Change it in `docker-compose.yml` and `.env` together before starting a fresh database. Do not reuse it in production.

## 2. Create the Python environment

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev,embeddings]"
```

For a no-model unit test run, install only the base dependencies and dev extra:

```powershell
python -m pip install -e ".[dev]"
```

The test suite injects deterministic embeddings and does not download a model.

## 3. Configure `.env`

```env
QDRANT_URL=http://localhost:6333
QDRANT_API_KEY=
QDRANT_COLLECTION=temporal_memories

NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=change-this-password
NEO4J_DATABASE=neo4j

EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
```

The password must match `NEO4J_AUTH` in `docker-compose.yml`.

## 4. Initialize and run

```powershell
python examples/hybrid_search.py
```

This exercises the v4-style vector + graph flow against the v5 temporal graph store.

For a database-independent demonstration of bitemporal corrections:

```powershell
python examples/bitemporal_demo.py
```

It demonstrates why valid time and recorded time are different, including a backdated change that the system only learns later.

## 5. Query at a point in time

```python
from datetime import datetime, timezone
from minimemory_temporal import EntityInput, HybridMemoryEngine

as_of = datetime(2026, 4, 1, tzinfo=timezone.utc)
known_at = datetime.now(timezone.utc)

with HybridMemoryEngine.from_env() as engine:
    engine.verify_connections()
    engine.initialize()

    results = engine.retrieve(
        user_id="user-123",
        query="Where did I work?",
        query_entities=[EntityInput("Vedant", "person")],
        as_of=as_of,
        known_at=known_at,
        top_k=5,
    )
    context = engine.build_context(results)
```

- `as_of`: when the fact should be true in the modeled world.
- `known_at`: what the system had recorded by that knowledge-time instant.
- If omitted, both default to the current UTC instant.
- Both must be timezone-aware.

### Recording a backdated fact

```python
from datetime import datetime, timezone
from minimemory_temporal import EntityInput, FactInput, HybridMemoryEngine, MemoryType

with HybridMemoryEngine.from_env() as engine:
    engine.initialize()
    engine.remember(
        user_id="user-123",
        content="I moved to Company B on April 1.",
        memory_type=MemoryType.SEMANTIC,
        importance=0.9,
        entities=[EntityInput("Vedant", "person"), EntityInput("Company B", "company")],
        facts=[FactInput(
            "Vedant", "WORKS_AT", "Company B", "person", "company",
            confidence=0.98,
            valid_from=datetime(2026, 4, 1, tzinfo=timezone.utc),
        )],
    )
```

When `valid_from` is omitted, the memory's creation time is used. In a production API, use the trusted server clock for recorded time; do not let an untrusted client choose the system's `recorded_from` timestamp. The engine's `now` argument is mainly a deterministic testing hook.

## 6. Run tests

```powershell
pytest -q
```

The unit suite uses fake stores and the pure-Python temporal reference ledger. It validates bitemporal interval behavior, functional-predicate conflict handling, interval splitting, temporal query parameterization, tenant scoping, and inherited hybrid retrieval behavior. It does not prove a live Neo4j/Qdrant deployment is configured correctly; run the example after starting Docker for that integration check.

## Core package layout

```text
src/minimemory_temporal/
  models.py                 # Memory, entities, facts and evidence models
  embeddings.py             # Embedding interface and local encoder
  qdrant_store.py           # Vector candidate and payload adapter
  graph_store.py            # Base Neo4j graph adapter
  temporal_graph_store.py   # Bitemporal Neo4j writes and time-aware graph queries
  temporal.py               # Pure-Python bitemporal reference ledger and interval math
  fusion.py                 # RRF + recency + importance
  engine.py                 # Hybrid retrieval with as_of / known_at
  keys.py                   # Tenant-scoped entity keys
  similarity.py             # Cosine diagnostics

examples/                   # Hybrid search and bitemporal demonstrations
tests/                      # Unit tests without live databases
docs/                       # Temporal model, conflict policy, query guide
```

## Important limitations

- Entity and fact extraction are still explicit/manual; v5 does not infer `valid_from` from prose.
- The functional-predicate list is domain-specific and must be reviewed.
- Temporal filtering happens after Qdrant candidate generation. A production implementation should evaluate candidate over-fetching or a richer memory/fact indexing strategy so stale semantic candidates do not crowd out active ones.
- There is no general truth-maintenance system, source-reliability adjudication, or automatic contradiction model for arbitrary predicates.
- Qdrant and Neo4j still do not share a distributed ACID transaction. The v4 compensating action remains; durable reconciliation is future work.
- `user_id` must come from trusted authentication in a real API. Database filters are not authentication.
- The engine does not call an LLM. It returns evidence-bearing context for a future agent layer.
- Temporal filtering is memory-level for vector candidates. Keep each stored memory temporally atomic (ideally one independently changing assertion per memory). If one raw memory bundles several facts with different validity periods, the current status check can retain the memory when at least one fact is active; the original text may still mention a fact that is inactive at the requested snapshot. Split such content into separate memory records until fact-level context rendering is implemented.

## References

- [Neo4j temporal values](https://neo4j.com/docs/cypher-manual/current/values-and-types/temporal/)
- [Qdrant payloads](https://qdrant.tech/documentation/concepts/payload/)
- [Qdrant filtering](https://qdrant.tech/documentation/search/filtering/)
