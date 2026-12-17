# MiniMemory v3 — Graph Memory with Neo4j

MiniMemory v3 adds an explicit knowledge-graph layer to the memory engine. It teaches nodes, relationships, properties, Cypher, graph traversal, provenance, and user-scoped graph retrieval.

> This is a learning project, not a production-ready multi-tenant memory service. It uses an intentionally small schema and hand-supplied entities/facts so the graph mechanics stay visible. It does not include an LLM entity/fact extraction pipeline, automated contradiction resolution, or vector search.

## What changed from v2?

- **v0:** Pure Python memory objects, basic scoring, and memory lifecycle operations.
- **v1:** Text embeddings and semantic similarity.
- **v2:** Persistent vector storage and vector candidate search with Qdrant.
- **v3:** Entity/relationship modeling and multi-hop graph retrieval with Neo4j.

A vector store answers: "Which stored passages are semantically similar to this query?"
A knowledge graph answers: "Which entities are connected, through which relationships, and what evidence supports those relationships?"

## Graph model

```text
(:User)-[:OWNS]->(:Memory)
(:Memory)-[:MENTIONS]->(:Entity)
(:Entity)-[:PARTICIPATES_IN {role: 'subject'}]->(:Fact)<-[:PARTICIPATES_IN {role: 'object'}]-(:Entity)
(:Memory)-[:EVIDENCE_FOR]->(:Fact)
```

A `Fact` is deliberately modeled as a node rather than only as a direct edge. This is called **reification**: it lets us attach properties such as predicate, confidence, validity interval, and provenance/evidence to a relationship assertion.

Example:

```text
(:Entity {name: "MiniMemory", entity_type: "project"})
  -[:PARTICIPATES_IN {role: 'subject'}]->
(:Fact {predicate: "USES", confidence: 0.99})
  <-[:PARTICIPATES_IN {role: 'object'}]-
(:Entity {name: "Qdrant", entity_type: "database"})

(:Memory)-[:EVIDENCE_FOR]->(:Fact)
```

The user-specific `entity_key` and `fact_id` are deterministic SHA-256 identifiers derived from the user scope and normalized names. This prevents the same named entity belonging to two users from becoming one shared graph node in this learning schema.

## Requirements

- Python 3.10+
- Docker Desktop (recommended for local Neo4j server)
- A Neo4j server. The provided Compose file uses the official `neo4j:2026.10.1` Community image.

## Setup on Windows PowerShell

1. Extract this ZIP and open the `mini-memory-v3-graph` folder in VS Code.
2. Create and activate a virtual environment:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

3. Install the package:

```powershell
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

4. Create your local environment file:

```powershell
Copy-Item .env.example .env
```

5. Edit `.env` and set a password you control. The password must be at least eight characters for the standard Neo4j Docker configuration.

6. Start Neo4j:

```powershell
docker compose up -d
```

7. Open Neo4j Browser at <http://localhost:7474>. Sign in with username `neo4j` and the password from `.env`. Bolt connections use `bolt://localhost:7687`.

8. Load the environment and run the example:

```powershell
python examples/seed_graph.py
```

The example creates two small memories for `vedant-demo`, then demonstrates direct entity lookup and relationship-based retrieval. Running it more than once creates additional demonstration memories because each call generates a new memory ID.

## Run tests

```powershell
pytest
```

The unit tests use a fake driver/transaction and do not need Neo4j. Two live integration tests are skipped unless `NEO4J_URI` and `NEO4J_PASSWORD` are set in the environment.

For PowerShell, you can set them for the current terminal session:

```powershell
$env:NEO4J_URI = "bolt://localhost:7687"
$env:NEO4J_USERNAME = "neo4j"
$env:NEO4J_PASSWORD = "your-password"
$env:NEO4J_DATABASE = "neo4j"
pytest
```

## Inspect the graph

Open `examples/query_patterns.cypher`, copy each statement into Neo4j Browser, and run it. The visual query returns nodes and relationships that Browser can render.

## Main API

```python
with GraphMemoryEngine(
    uri="bolt://localhost:7687",
    username="neo4j",
    password="your-password",
) as engine:
    engine.verify_connection()
    engine.initialize()

    engine.remember(
        user_id="vedant",
        content="MiniMemory uses Neo4j for relationship-aware retrieval.",
        memory_type=MemoryType.SEMANTIC,
        importance=0.9,
        entities=[
            EntityInput("MiniMemory", "project"),
            EntityInput("Neo4j", "database"),
        ],
        facts=[
            FactInput(
                "MiniMemory", "USES", "Neo4j",
                subject_type="project",
                object_type="database",
                confidence=0.99,
            )
        ],
    )

    direct = engine.retrieve_about(
        user_id="vedant",
        entity="Neo4j",
        entity_type="database",
    )

    related = engine.retrieve_related(
        user_id="vedant",
        entity="MiniMemory",
        entity_type="project",
        max_hops=2,
    )
```

## Important implementation notes

- User text, entity names, and predicates are passed as Cypher parameters. They are never interpolated into query strings.
- Writes use `session.execute_write()` so the memory, entity, and fact records are committed atomically. The write operations use deterministic keys and `MERGE` so the transaction callback is safe to retry.
- Reads and deletes scope through `(:User {user_id})-[:OWNS]->(:Memory)` and use user-scoped entity identifiers. This is an application-level isolation design, not a replacement for authentication, authorization, or database-level security review.
- `max_hops` is restricted to 1–3. The Cypher path is capped at six graph relationships to avoid unbounded traversals.
- The graph API accepts already-extracted entities/facts. An LLM extraction/normalization pipeline is a future build, not silently hidden inside this version.
- This version does not yet synchronize vectors from v2 into Neo4j, nor implement graph+vector hybrid retrieval. Those come after we understand each retrieval substrate independently.

## Learning material

Read these in order:

1. `docs/graph_fundamentals.md` — nodes, edges, properties, paths, traversal, and graph-vs-vector distinctions.
2. `docs/graph_data_model.md` — why this schema uses `User`, `Memory`, `Entity`, and `Fact` nodes.
3. `docs/cypher_walkthrough.md` — the Cypher queries and Python transaction flow.

## References

- [Neo4j Python Driver Manual](https://neo4j.com/docs/python-manual/current/)
- [Neo4j Python Driver Transactions](https://neo4j.com/docs/python-manual/current/transactions/)
- [Neo4j Docker introduction](https://neo4j.com/docs/operations-manual/current/docker/introduction/)
