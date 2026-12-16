# MiniMemory v2 — Persistent Vector Memory with Qdrant

MiniMemory v2 carries forward v1's semantic retrieval and replaces the in-process dictionary with persistent Qdrant vector storage.

This is an educational project, not production-ready multi-tenant infrastructure. The default is Qdrant's embedded local mode persisted under `data/qdrant`. An optional Docker server mode is included.

## What you'll learn

- What a vector database stores: vectors plus payload.
- Collections, vector dimensions, cosine distance, points and upserts.
- Metadata/payload filtering and why user scoping must happen inside the vector query.
- Candidate generation vs application-level reranking.
- The difference between local persistent mode and a Qdrant server.
- Why memory policies (formation, evolution, forgetting) should remain outside the vector DB.

## Architecture

```text
                   MemoryEngine
                        |
          +-------------+-------------+
          |             |             |
      Formation      Retrieval     Evolution
          |             |             |
          +-------------+-------------+
                        |
                   Qdrant adapter
                        |
          +-------------+-------------+
          |                           |
      Vector                       Payload
    (embedding)       (user, content, type, time, importance)
          |
       ANN / vector candidate search
          |
       user_id payload filter
          |
    similarity + recency + importance reranker
```

Qdrant is a retrieval/storage component, not the entire memory system. The application still decides what to store, how to evolve it, and what to inject into context.

## Setup

Python 3.11+ is recommended.

```bash
python -m venv .venv
```

Activate it:

- Windows PowerShell: `.venv\\Scripts\\Activate.ps1`
- macOS/Linux: `source .venv/bin/activate`

Install:

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[dev,embeddings]"
```

This installs `qdrant-client`, `pytest`, and Sentence Transformers. The first real embedding call may download `sentence-transformers/all-MiniLM-L6-v2` from Hugging Face. It creates 384-dimensional embeddings. For tests and the offline demo, a deterministic fake encoder is used instead.

## Run the offline demo

This uses a small fake encoder to teach Qdrant operations without downloading a model:

```bash
python examples/basic_usage.py
```

By default, Qdrant local mode persists its files under `data/qdrant`. Run the example again and you'll see the existing collection reused. The demo inserts the same memory each time with a generated ID, so repeated runs will add new records; clear `data/qdrant` to reset the local database when the client is closed.

## Use real embeddings

```bash
python examples/real_embeddings.py
```

Or in your own code:

```python
from minimemory import MemoryEngine, MemoryType

engine = MemoryEngine()  # persistent Qdrant at ./data/qdrant
try:
    engine.remember(
        user_id="user-123",
        content="User prefers Python for backend development.",
        memory_type=MemoryType.SEMANTIC,
        importance=0.9,
    )

    results = engine.retrieve(
        user_id="user-123",
        query="Which language does this user like for server-side work?",
        top_k=5,
        min_similarity=0.25,
    )

    for result in results:
        print(result.memory.content, result.similarity, result.score)
finally:
    engine.close()
```

## Docker server mode

For a client/server deployment, start Qdrant:

```bash
docker compose up -d
```

Then set the URL before running the example or constructing the engine:

```bash
# macOS/Linux
export QDRANT_URL=http://localhost:6333

# Windows PowerShell
$env:QDRANT_URL="http://localhost:6333"
```

```python
import os
from minimemory import MemoryEngine

engine = MemoryEngine(
    qdrant_url=os.environ["QDRANT_URL"],
    qdrant_api_key=os.getenv("QDRANT_API_KEY"),
)
```

Qdrant REST API: `http://localhost:6333`  
Dashboard: `http://localhost:6333/dashboard`  
The Docker volume stores data in `./qdrant_storage`.

The included Docker setup is for local development. It has no authentication enabled; do not expose it publicly without securing it.

## Important design details

1. **Collection dimension:** the collection is created on the first vector write/search. Its dimension is inferred from the encoder output. Existing collections are checked for a dimension mismatch.
2. **Point IDs:** Qdrant accepts integer or UUID point IDs. MiniMemory supports arbitrary application memory IDs by mapping each one to a stable UUID5 point ID and storing the original ID in payload.
3. **Payload:** stores metadata including the original `memory_id`, `user_id`, content, memory type, importance, timestamps, and access count.
4. **User filter:** Qdrant candidate search includes `user_id == requested_user_id` in the vector query. This is an important isolation boundary, but real applications still need authentication and authorization.
5. **Reranking:** Qdrant returns semantic candidates. MiniMemory reranks them using `0.40 * max(0, similarity) + 0.35 * recency + 0.25 * importance`. These weights are starter heuristics; tune them on labelled evaluation data.
6. **Candidate pool:** `candidate_limit` defaults to 100 and should generally exceed `top_k`, giving the application room to rerank.
7. **Update:** changing memory text recomputes its embedding and upserts the new vector and payload together.
8. **Consolidation:** still a teaching heuristic. High similarity does not prove two statements are equivalent; do not use it as an unattended production merge policy.

## Tests

```bash
pytest
```

The application-layer tests use a deterministic encoder and repository fake. Qdrant integration tests use the Qdrant client's embedded `:memory:` mode and persistent path mode. They run when `qdrant-client` is installed.

## Project layout

```text
mini-memory-v2/
├── docker-compose.yml
├── examples/
│   ├── basic_usage.py
│   └── real_embeddings.py
├── docs/
│   └── qdrant_fundamentals.md
├── src/minimemory/
│   ├── embeddings.py
│   ├── engine.py
│   ├── evolution.py
│   ├── formation.py
│   ├── models.py
│   ├── qdrant_store.py
│   ├── retrieval.py
│   └── similarity.py
└── tests/
```

## Known limitations

- Manual memory formation; no LLM extraction from conversation yet.
- The default local persistent mode is for a single process; use server mode for a client/server setup.
- No API, authentication, authorization, observability, background workers, or backup strategy.
- No labelled retrieval evaluation dataset or learned reranker.
- The example weighted score and consolidation policy are educational heuristics.

## Next

MiniMemory v3 will introduce graph memory: entities, relationships, provenance, time-aware edges, graph traversal, and hybrid vector + graph retrieval.
