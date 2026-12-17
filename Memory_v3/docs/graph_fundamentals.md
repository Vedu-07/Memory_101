# Graph Database Fundamentals — from first principles

## 1. Why a graph?

A relational database is excellent when the data is naturally described by rows, columns, and joins. A document store is useful when records are naturally document-shaped. A graph database is especially useful when **relationships are first-class data** and questions require following those relationships.

Consider these facts:

- Vedant is building MiniMemory.
- MiniMemory uses Qdrant.
- Qdrant performs vector search.
- A retrieval service queries Qdrant.
- The retrieval service also applies recency ranking.

A table can represent these facts, but a graph makes the connected structure explicit. A question such as "What is connected to MiniMemory through Qdrant?" becomes a graph traversal.

## 2. The property graph model

Neo4j uses a property graph model. Its core pieces are:

### Nodes

Nodes represent entities or concepts. Examples: `User`, `Memory`, `Project`, `Database`, `Person`, `Incident`.

A node can have one or more labels:

```cypher
CREATE (:Entity:Technology {name: 'Qdrant', category: 'vector database'});
```

Labels classify nodes; properties describe an individual node.

### Relationships

Relationships connect nodes. They have a direction and a type:

```cypher
(:Project)-[:USES]->(:Technology)
```

The direction is meaningful. `USES` is not automatically the same as `USED_BY`, although a query can traverse a relationship in either direction when it explicitly asks to.

Relationships can also carry properties:

```cypher
(:Person)-[:WORKS_ON {since: '2026-01-01'}]->(:Project)
```

### Properties

Properties are key/value attributes on nodes or relationships. Neo4j's property graph is not a strict SQL-style table schema, but we still design a disciplined schema for our application.

## 3. Path and traversal

A path is an ordered sequence of nodes and relationships.

```text
MiniMemory --USES--> Qdrant <--QUERIES-- RetrievalService
```

Starting at `MiniMemory`, a one-hop traversal reaches `Qdrant`. A two-hop traversal can reach `RetrievalService`.

This is the important distinction between lookup and traversal:

- Lookup: find the node named `Qdrant`.
- Traversal: start at `MiniMemory`, follow relationships, and discover connected entities.

## 4. Why a graph database helps memory

Vector retrieval is good at finding memories whose text has a similar meaning to a query. Graph retrieval is good at following explicit relationships between entities and facts.

Example question:

> Which component is connected to the MiniMemory project through Qdrant, and what did we learn about it?

A vector search may find text about MiniMemory or Qdrant. A graph traversal can follow the explicit path:

```text
MiniMemory -> Qdrant <- Retrieval Service
```

Then it can return the memory that supplied the relationship involving `Retrieval Service`.

Graph search does not automatically understand natural language. It needs entity linking (turning "the vector DB" into the Qdrant entity) and graph facts to have been extracted correctly. This v3 build supplies entities/facts explicitly so we can focus on graph mechanics.

## 5. Knowledge graph vs the graph inside HNSW

Do not confuse these two uses of a graph.

**HNSW/vector-index graph:** internal navigation structure used to find nearby vectors efficiently. Nodes largely represent vectors and links help approximate nearest-neighbor search.

**Knowledge graph:** application-level model of real concepts and relationships: a project uses a database, an incident was caused by a deployment, a user prefers a language.

Both use graph structures, but their nodes, edges, semantics, and goals differ.

## 6. Reifying a relationship as a Fact node

A simple graph could store:

```text
(:Project)-[:USES]->(:Database)
```

But memory systems need to answer additional questions:

- Which memory supports this assertion?
- How confident are we?
- When was the statement valid?
- Which later memory corrected it?

A relationship itself can have properties, but attaching source-memory provenance to that relationship is awkward. We therefore represent the assertion as a node:

```text
(Project)-[:PARTICIPATES_IN {role: 'subject'}]->(Fact {predicate: 'USES'})<-[:PARTICIPATES_IN {role: 'object'}]-(Database)
(Memory)-[:EVIDENCE_FOR]->(Fact)
```

This is called **reification**. It turns a relationship assertion into a first-class object that can connect to provenance and lifecycle metadata.

The trade-off: the graph gains more nodes and relationships, and queries become more verbose. The benefit: facts can have confidence, valid time, evidence, and future review status.

## 7. Graph databases are not automatically memory

Neo4j stores and traverses the graph. It does not decide by itself:

- Which conversation statements should become memories.
- Whether an entity extraction is correct.
- Whether two facts contradict.
- Whether a memory is important or stale.
- Which memories should be inserted into an LLM prompt.

Those are memory-engine responsibilities. The database provides a representation and query mechanism.

## 8. Practical query patterns

Create a node:

```cypher
CREATE (:Entity {name: 'Redis', entity_type: 'database'});
```

Match a node:

```cypher
MATCH (e:Entity {name: 'Redis'})
RETURN e;
```

Create a relationship:

```cypher
MATCH (p:Entity {name: 'MiniMemory'})
MATCH (d:Entity {name: 'Qdrant'})
MERGE (p)-[:RELATED_TO {predicate: 'USES'}]->(d);
```

Traverse a path:

```cypher
MATCH path = (p:Entity {name: 'MiniMemory'})-[*1..3]-(connected)
RETURN path
LIMIT 25;
```

Count nodes by label:

```cypher
MATCH (n)
UNWIND labels(n) AS label
RETURN label, count(*) AS node_count
ORDER BY node_count DESC;
```

Always scope application reads by the authenticated user. Avoid broad unscoped traversal in a multi-tenant application.
