# MiniMemory v4 — Hybrid Memory

MiniMemory v4 combines **Qdrant semantic retrieval** with **Neo4j graph retrieval** and fuses their ranked candidate lists in Python.

- Qdrant finds semantically similar memories from embeddings.
- Neo4j finds memories linked to explicit query entities through graph facts.
- Reciprocal Rank Fusion (RRF) combines the two result lists without adding incomparable raw scores.
- Recency and importance contribute to the final ranking.
- The engine formats provenance-bearing context for a future LLM call; it does not invoke an LLM itself.

## Architecture

```text
                         Query
                           |
              +------------+------------+
              |                         |
         Query embedding           Query entities
              |                         |
              v                         v
          Qdrant                  Neo4j graph traversal
       vector candidates            graph candidates
              |                         |
              +------------+------------+
                           |
                     Candidate union
                           |
                 Verify tenant ownership
                           |
                   Reciprocal Rank Fusion
                           |
                Recency + importance blend
                           |
                    Top-k memories
                           |
                   Evidence context
```

Read `docs/hybrid_architecture.md`, `docs/rrf_and_fusion.md`, and `docs/consistency_and_failure_modes.md` before treating this as a production pattern.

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

The Compose file pins Qdrant to `v1.20.0` and Neo4j Community to `2026.10.1-community`. The local services are exposed at:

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

For a no-model test run, install only the base dependencies and dev extra:

```powershell
python -m pip install -e ".[dev]"
```

The package uses `SentenceTransformerEncoder` by default. The first real call loads `sentence-transformers/all-MiniLM-L6-v2` and may download weights. The test suite injects a deterministic mapping encoder and does not download a model.

## 3. Configure `.env`

```env
QDRANT_URL=http://localhost:6333
QDRANT_API_KEY=
QDRANT_COLLECTION=hybrid_memories

NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=change-this-password
NEO4J_DATABASE=neo4j

EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
```

The password must match `NEO4J_AUTH` in `docker-compose.yml`.

## 4. Run the example

```powershell
python examples/hybrid_search.py
```

The example writes three sample memories to both databases. It then searches by text in Qdrant and expands from `Project Atlas` in Neo4j. It prints source labels, ranks, graph evidence and a context string that could later be inserted into an LLM prompt.

The example uses explicit entity/fact inputs on purpose. Automatic entity extraction and entity resolution are separate problems and are not part of v4.

## 5. Run tests

```powershell
pytest -q
```

The 24 unit tests use fake repositories and deterministic embeddings. They validate orchestration, candidate union, RRF, context formatting, rollback behavior, tenant checks and Cypher contracts without requiring running databases. They do **not** prove that a live Qdrant/Neo4j deployment is configured correctly; use the example for that integration check.

## Public API sketch

```python
from minimemory_hybrid import (
    EntityInput,
    FactInput,
    HybridMemoryEngine,
    MemoryType,
)

with HybridMemoryEngine.from_env() as engine:
    engine.verify_connections()
    engine.initialize()

    memory = engine.remember(
        user_id="user-123",
        content="Project Atlas uses Qdrant for vector retrieval.",
        memory_type=MemoryType.SEMANTIC,
        importance=0.9,
        entities=[
            EntityInput("Project Atlas", "project"),
            EntityInput("Qdrant", "database"),
        ],
        facts=[
            FactInput(
                "Project Atlas", "USES", "Qdrant",
                "project", "database", confidence=0.99,
            )
        ],
    )

    results = engine.retrieve(
        user_id="user-123",
        query="Which database supports Project Atlas retrieval?",
        query_entities=[EntityInput("Project Atlas", "project")],
        top_k=5,
        max_graph_hops=2,
    )

    prompt_context = engine.build_context(results)
```

## Important design decisions

1. A shared `memory_id` links the vector point and graph memory.
2. Qdrant stores the canonical memory text/payload and vector; Neo4j stores entity/fact structure and provenance.
3. Query entities are explicit; v4 does not silently invent an LLM extraction stage.
4. A graph-only candidate must still resolve to a Qdrant memory with the same tenant before it enters context.
5. RRF fuses ranks, not raw cosine and graph path scores.
6. Cross-database writes are not atomic. v4 uses a compensating delete and surfaces consistency failures; production needs durable reconciliation.
7. `user_id` must be obtained from trusted authentication in a real API. A query filter is not authentication.

## Project layout

```text
src/minimemory_hybrid/
  models.py          # Memory, entity, fact and retrieval result models
  embeddings.py      # Embedding interface and local encoder
  qdrant_store.py    # Qdrant vector adapter
  graph_store.py     # Neo4j graph adapter and Cypher statements
  fusion.py          # Reciprocal Rank Fusion + temporal/value score
  engine.py          # Cross-store orchestration and context assembly
  keys.py            # Deterministic tenant-scoped entity/fact keys
  similarity.py      # Cosine diagnostic for graph-only candidates

tests/               # Unit tests without live DBs
examples/            # Seed, hybrid retrieval and inspection queries
docs/                # Architecture, RRF, consistency/failure modes
```

## Current limitations

- Manual entity and fact extraction.
- No alias/entity resolution.
- No contradiction detection or temporal memory evolution.
- No shared distributed transaction between Qdrant and Neo4j.
- No automatic LLM invocation or evaluation benchmark yet.

Those are intentional next milestones, not hidden capabilities.
