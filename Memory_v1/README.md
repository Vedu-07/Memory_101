# MiniMemory v1 — Semantic Retrieval with Embeddings

MiniMemory v1 upgrades the v0 learning engine from lexical overlap (Jaccard similarity) to embedding-based semantic retrieval.

The project is intentionally small and educational. It is **not production-ready memory infrastructure**: records and vectors live in process memory, there is no authentication/API, and memory extraction from raw conversations is still manual.

## What you will learn

- What an embedding is and how it represents a piece of text as a numeric vector.
- Why vectors can represent similarity beyond exact word overlap.
- How cosine similarity compares vectors independently of their magnitude.
- How to combine semantic similarity with recency and importance.
- Why an application should filter memories by user before ranking.
- Why changing a memory's text requires recomputing its embedding.
- Why semantic retrieval still needs thresholds, evaluation, and good memory-formation policies.

## Architecture

```text
User / Agent
    |
    v
MemoryEngine.remember(text)
    |
    +--> EmbeddingEncoder.encode(text)
    |
    v
Memory record {user, text, type, importance, timestamps, vector}
    |
    v
MemoryStore (in-process dictionary)

Query
    |
    v
EmbeddingEncoder.encode(query)
    |
    v
Filter records by user_id
    |
    v
Cosine similarity + recency + importance
    |
    v
Ranked top-k results
```

`EmbeddingEncoder` is a boundary/interface. `SentenceTransformerEncoder` is the real local implementation; tests use a deterministic fake encoder so they do not need to download a model.

## Setup

Python 3.11+ is recommended.

```bash
python -m venv .venv
```

Activate it:

- Windows PowerShell: `\.venv\Scripts\Activate.ps1`
- macOS/Linux: `source .venv/bin/activate`

Install the project, test dependency, and local embedding model library:

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[dev,embeddings]"
```

The first real embedding call downloads `sentence-transformers/all-MiniLM-L6-v2` from Hugging Face unless it is already cached. This model generates 384-dimensional text embeddings and is intended for sentence similarity and semantic search. It is an English-focused, general-purpose baseline, not the best model for every workload.

If you only want to run the unit tests, install the project and test extras without the model dependency:

```bash
python -m pip install -e ".[dev]"
pytest
```

The test suite uses a fake encoder. This deliberately tests memory-engine behavior independently of model downloads or nondeterministic semantic scores.

## Run the examples

```bash
python examples/basic_usage.py
python examples/retrieval_comparison.py
```

The comparison example displays Jaccard overlap and embedding similarity for paraphrased queries. Exact scores and ordering depend on the model; they should not be treated as probabilities that a memory is relevant.

## Use it in your own code

```python
from minimemory import MemoryEngine, MemoryType

engine = MemoryEngine()

engine.remember(
    user_id="user-123",
    content="User prefers Python for backend development.",
    memory_type=MemoryType.SEMANTIC,
    importance=0.9,
)

results = engine.retrieve(
    user_id="user-123",
    query="Which programming language does this user enjoy for server-side work?",
    top_k=5,
    min_similarity=0.25,
)

for result in results:
    print(result.memory.content, result.similarity, result.score)
```

### The score

The initial ranking formula is retained from v0's teaching design:

```text
final_score = 0.40 * relevance + 0.35 * recency + 0.25 * importance
```

- `similarity` displayed in a result is the **raw cosine similarity**, approximately in `[-1, 1]`.
- `relevance` in the weighted score is `max(0, cosine_similarity)`, so negative matches do not contribute positively.
- `recency` uses exponential half-life decay. The default half-life is 30 days.
- `importance` is a user-supplied value clamped to `[0, 1]`.

These are starter weights, not research-backed universal constants. Since recency and importance can give a weak match a nontrivial final score, `min_similarity` is provided as an optional semantic filter. Tune the threshold and weights on a labelled evaluation set for any serious system.

## Study notes

For a deeper explanation of embedding geometry, cosine similarity, score calibration, context limits, and hands-on exercises, read [`docs/embeddings_and_cosine.md`](docs/embeddings_and_cosine.md).

## Important implementation details

### 1. Embeddings are not memory by themselves

An embedding is a numeric representation used to compare text. The memory policy still needs to decide what information is stored, which user it belongs to, how important it is, how it changes, and when it should be retrieved or forgotten.

### 2. Same model for stored memories and queries

Stored memories and queries must be embedded in a compatible vector space. Don't create memory vectors with one model and query vectors with another unrelated model. If you change models, plan to re-embed old memories.

### 3. User scoping happens before ranking

`MemoryEngine.retrieve()` obtains candidates for the requested `user_id` before semantic ranking. This is an essential data-isolation invariant, not an optimization.

### 4. Updating text invalidates its old embedding

The engine recomputes the embedding when `update(..., content=...)` changes the content. Otherwise the vector would describe the old text while the record displays the new text.

### 5. Cosine similarity is not a relevance probability

A score of `0.7` does not mean there is a 70% chance the memory is relevant. Similarity ranges vary by model, query, domain, and text length. Evaluate behavior with real queries and known relevant memories.

### 6. Consolidation is only a teaching heuristic

The current greedy consolidation merges highly similar memories of the same type. High vector similarity does not prove two facts are equivalent; negation, temporal qualifiers, and conflicting preferences can make blind merging harmful. This needs stronger policies before production use.

## Project layout

```text
mini-memory-v1/
├── examples/
│   ├── basic_usage.py
│   └── retrieval_comparison.py
├── src/minimemory/
│   ├── embeddings.py
│   ├── engine.py
│   ├── evolution.py
│   ├── formation.py
│   ├── models.py
│   ├── retrieval.py
│   ├── similarity.py
│   └── store.py
├── tests/
└── pyproject.toml
```

## Current limitations and next steps

- In-memory storage: restart the process and memories disappear.
- Exact O(N) ranking: every memory for the user is scanned; there is no vector index yet.
- Manual formation: a caller supplies the memory candidate and importance.
- Simple fixed weights: no learned reranker or evaluation-driven calibration.
- Greedy consolidation: semantic similarity can wrongly merge distinct memories.
- No authorization, API, observability, concurrency control, or tenant-safe persistence layer.

**Next learning steps:** inspect the generated vectors, compare lexical vs semantic retrieval, create a small labelled retrieval dataset, then move the same concepts into a persistent vector store such as Qdrant or PostgreSQL with pgvector. Graph memory comes after we have entities and relationships worth traversing.
