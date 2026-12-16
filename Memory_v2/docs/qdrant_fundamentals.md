# Qdrant fundamentals — MiniMemory v2

## 1. What changed from v1?

MiniMemory v1 stored every memory and its embedding in a Python dictionary. Retrieval encoded the query and scanned every memory for that user. That is exact, simple, and O(N) in the number of that user's stored memories.

MiniMemory v2 moves vector storage and candidate generation to Qdrant:

```text
Memory text -> embedding model -> vector + payload -> Qdrant collection

Query text -> embedding model -> query vector
                              -> Qdrant user-filtered vector search
                              -> top candidate memories
                              -> application reranking
                              -> context
```

Qdrant is not the memory policy. It stores points and finds nearby vectors. Formation, importance, recency, forgetting, consolidation, and final ranking remain application responsibilities.

## 2. Core Qdrant vocabulary

### Collection

A collection is a named group of points that share a vector configuration. Our project uses one collection named `memories` and one unnamed dense vector per point.

The collection is configured with:

- vector size: inferred from the first embedding (384 for `all-MiniLM-L6-v2`)
- distance: cosine

All vectors in a collection must match the configured dimension. The application validates this when it opens an existing collection.

### Point

A point is Qdrant's basic stored record. In our project, each point has:

- a vector: the text embedding
- a payload: JSON metadata such as `memory_id`, `user_id`, content, type, importance, timestamps and access count

Do not confuse the vector with the payload. The vector is for similarity; payload contains the structured fields used by the application and filters.

Qdrant point IDs support integers or UUIDs. Our public memory IDs may be arbitrary strings, so the adapter derives a stable UUID5 point ID and stores the original memory ID in the payload.

### Upsert

`upsert` inserts a point or replaces the point with the same ID. MiniMemory calls it both when creating a memory and when updating its content, vector, importance, or access count.

Changing the text invalidates the old embedding. The engine therefore embeds the updated text and upserts the new vector together with the updated payload.

### Payload filtering

Vector similarity alone is not sufficient for multi-user memory. The query must be scoped to the current user. MiniMemory sends a `user_id == requested_user_id` filter as part of the Qdrant query, so another user's points are excluded during candidate generation, not merely hidden after results are returned.

We create keyword payload indexes for `user_id` and `memory_type`. These are metadata indexes, not vector indexes.

### Query points

`query_points` asks Qdrant for the nearest stored vectors to a query vector. We request the payload and vector so the application can reconstruct a complete Memory object and run its own ranking policy.

## 3. Why do we retrieve candidates and rerank?

Qdrant is responsible for semantic candidate generation. Our application then uses:

```text
final_score = 0.40 * max(0, cosine_similarity)
           + 0.35 * recency
           + 0.25 * importance
```

This is a teaching heuristic carried forward from earlier versions, not a universal or research-validated weighting. Since recency and importance can elevate a weak semantic match, the API supports `min_similarity` as a guardrail.

`candidate_limit` controls how many nearest candidates are fetched before reranking. It should generally be larger than `top_k`; otherwise the application has too few candidates to reorder. Larger candidate pools improve reranking opportunities but cost more network transfer and application work.

## 4. Local persistent mode vs server mode

### Local persistent mode (default)

```python
from qdrant_client import QdrantClient
client = QdrantClient(path="data/qdrant")
```

The Python client runs Qdrant locally and persists its state on disk. It is excellent for learning, tests, prototyping, and a single process. Do not open the same persistent path from multiple independent processes at the same time.

### Server mode (Docker)

Start the service:

```bash
docker compose up -d
```

Then configure:

```bash
# macOS/Linux
export QDRANT_URL=http://localhost:6333

# Windows PowerShell
$env:QDRANT_URL="http://localhost:6333"
```

The same `QdrantMemoryStore` adapter can connect to the server. Docker persists data in `./qdrant_storage` through a volume. The REST dashboard is available at `http://localhost:6333/dashboard`.

Local mode and server mode are alternatives. Do not point the same project at both and expect them to share data automatically.

## 5. What is still not production-ready?

- The default persistent local mode is intended for a single process, not horizontally scaled workers.
- The sample server has no authentication or API key configured. Do not expose it publicly as-is.
- The project has no application authentication/authorization layer. A `user_id` filter is not a substitute for proving that the caller is entitled to that user ID.
- `candidate_limit` and reranking weights need evaluation against a labelled dataset.
- Formation is still explicit/manual; raw conversation extraction is not included.
- Similarity-based consolidation can merge contradictory or temporally different statements. Treat it as an experiment, not an automatic production policy.
- Deleting Qdrant points is not the same as a complete privacy/deletion workflow across logs, backups, caches, and downstream stores.

## 6. Experiments

1. Add 100 memories for one user, then 100 for another. Confirm queries only return the requested user's memories.
2. Set `candidate_limit=5` and then `candidate_limit=50`. Compare final reranked results.
3. Change a memory's text. Confirm its embedding changes and its new content is returned after reopening the store.
4. Stop and restart the Python process. Confirm persisted memories remain.
5. Run `docker compose up -d`, set `QDRANT_URL`, and repeat the same example against server mode.
6. Change the embedding model and try querying an existing collection. Observe why different embedding dimensions or vector spaces require a separate collection or full re-embedding migration.
