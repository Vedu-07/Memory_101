# Cypher and Python Walkthrough

## 1. Cypher is the graph query language

Cypher describes patterns using ASCII-art-like syntax:

```cypher
MATCH (user:User {user_id: $user_id})-[:OWNS]->(memory:Memory)
RETURN memory.content;
```

Read it left-to-right:

- `(user:User {user_id: $user_id})`: match a User node with a parameterized property.
- `-[:OWNS]->`: follow an outgoing OWNS relationship.
- `(memory:Memory)`: reach a Memory node.
- `RETURN`: choose what comes back.

`$user_id` is a parameter. Do not build Cypher by concatenating user-provided strings.

## 2. CREATE vs MERGE

- `CREATE` always creates a new node or relationship.
- `MERGE` matches an existing pattern or creates it if absent.

We use deterministic IDs plus `MERGE` for entities and facts so retrying a write does not create duplicate entity/fact identities.

The memory ID is generated once in Python and passed as a parameter. The memory is also merged by that ID.

## 3. Atomic writes

Adding one memory is logically one operation:

1. Create or match the User and Memory.
2. Upsert Entity nodes and connect `MENTIONS`.
3. Upsert Fact nodes and connect subject/object/evidence.

These statements run inside `session.execute_write()`. If a later statement fails, the transaction rolls back rather than leaving a half-written memory graph. Neo4j managed transaction callbacks can be retried, so callbacks should be idempotent; our IDs and `MERGE` patterns support that.

## 4. Why use execute_read / execute_write?

The Python driver separates a `Driver` (connection pool) from short-lived `Session` objects and transactions. In this project:

- `execute_write()` groups graph formation writes atomically.
- `execute_read()` executes retrieval work in a read transaction.
- sessions are used with a context manager so they close reliably.

A Driver can be shared by the application, but sessions should not be shared concurrently between threads/tasks.

## 5. Direct entity retrieval

The direct query finds memories that explicitly mention an entity:

```cypher
MATCH (u:User {user_id: $user_id})-[:OWNS]->(m:Memory)-[:MENTIONS]->
      (e:Entity {entity_key: $entity_key})
RETURN DISTINCT m.content, e.name;
```

This is graph-aware filtering, but not multi-hop reasoning yet.

## 6. Multi-hop retrieval

The graph path alternates Entity → Fact → Entity:

```text
Entity A -[:PARTICIPATES_IN {role: 'subject'}]-> Fact <-[:PARTICIPATES_IN {role: 'object'}]- Entity B
```

A two-fact-hop path is therefore four relationship traversals:

```text
Entity A → Fact 1 → Entity B → Fact 2 → Entity C
```

The query starts at a user-scoped entity key, traverses up to three facts, then finds user-owned memories that support facts on that path. It returns the evidence text, connected entity, and hop count.

This is a simple, bounded traversal for teaching. Production retrieval would need stronger relevance ranking, explicit relation-direction rules, cycle control, query budgets, and possibly graph algorithms or precomputed neighborhoods.

## 7. Parameterization and injection safety

Good:

```python
session.run(
    "MATCH (e:Entity {normalized_name: $name}) RETURN e",
    name=user_supplied_name,
)
```

Bad:

```python
query = f"MATCH (e:Entity {{name: '{user_supplied_name}'}}) RETURN e"
```

The second version lets user input alter the query string. Our app keeps Cypher templates fixed and passes all text as parameters.

## 8. Run the queries manually

Use `examples/query_patterns.cypher` in Neo4j Browser. Start with node counts, then graph visualization, then direct entity memory lookup, then Fact/Evidence inspection.
