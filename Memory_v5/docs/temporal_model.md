# Temporal memory: valid time and recorded time

MiniMemory v5 adds **bitemporal fact history** to the v4 hybrid retrieval architecture.

## Why time needs two dimensions

A fact can be true in the modeled world before the system learns it.

Example:

- January 2: the system records `Vedant WORKS_AT Company A`.
- January 10: the system learns that Vedant actually moved to Company B on January 5.

Two different questions now exist:

1. **Valid-time question:** Who did Vedant work for on January 8?
2. **Knowledge-time question:** What did the system believe on January 8, based on what it had recorded by then?

One timestamp cannot answer both questions correctly.

## The two axes

| Field | Meaning | Question |
|---|---|---|
| `valid_from` | Start of the period the fact is true in the modeled world | When did it become true? |
| `valid_to` | End of that valid period | When did it stop being true? |
| `recorded_from` | Start of the period this version was in the system's knowledge | When did we start believing/recording it? |
| `recorded_to` | End of that knowledge period | When did this version stop being the system's current belief? |

All intervals use **half-open semantics**: `[start, end)`. The start is included; the end is excluded. `None` represents an unbounded endpoint.

Neo4j supports temporal values such as `DATE`, `LOCAL DATETIME`, and timezone-aware `ZONED DATETIME` as properties on nodes and relationships. MiniMemory stores fact boundaries as Neo4j temporal values, not opaque display strings. See the [Neo4j temporal values documentation](https://neo4j.com/docs/cypher-manual/current/values-and-types/temporal/).

## Worked bitemporal example

The system records:

```text
Fact A: Vedant WORKS_AT Company A
valid:    [Jan 1, infinity)
recorded: [Jan 2, Jan 10)
```

On Jan 10, it learns that the move to Company B happened on Jan 5. The system preserves the old belief for historical knowledge-time queries, then creates a corrected snapshot:

```text
Old belief (what the system believed before Jan 10):
Fact A: Company A
valid:    [Jan 1, infinity)
recorded: [Jan 2, Jan 10)

Corrected current knowledge:
Fact A snapshot: Company A
valid:    [Jan 1, Jan 5)
recorded: [Jan 10, infinity)

New fact:
Fact B: Company B
valid:    [Jan 5, infinity)
recorded: [Jan 10, infinity)
```

Therefore:

- `valid_at=Jan 8, known_at=Jan 4` returns Company A: that was the system's belief at the time.
- `valid_at=Jan 3, known_at=Jan 11` returns Company A: current knowledge says Company A was still true then.
- `valid_at=Jan 8, known_at=Jan 11` returns Company B.

Run `python examples/bitemporal_demo.py` to see this with the pure-Python reference ledger.

## Functional versus non-functional predicates

Some predicates usually have one value per subject at a time:

- `WORKS_AT`
- `LIVES_IN`
- `CURRENT_ROLE`
- `PRIMARY_DATABASE`
- `HAS_PRIMARY_LANGUAGE`
- `REPORTS_TO`

These are configured as **functional predicates** by default. A conflicting assertion only supersedes an existing assertion when their valid-time intervals overlap.

Other predicates can naturally have multiple values:

- `LIKES_LANGUAGE`
- `KNOWS`
- `USES_TOOL`

These are not functional by default. A user can like Python and Go simultaneously.

The default set is a learning policy, not a universal ontology. Pass a different `functional_predicates` set to `TemporalNeo4jGraphStore` when creating the adapter.

## Interval replacement, including finite corrections

Suppose the old fact is valid on `[Jan 1, Jan 31)` and a new conflicting fact is valid on `[Jan 5, Jan 10)`. The old fact remains true before and after that temporary interval. MiniMemory creates two current-knowledge snapshots:

```text
Old value: [Jan 1, Jan 5)
New value: [Jan 5, Jan 10)
Old value: [Jan 10, Jan 31)
```

If the intervals do not overlap, both facts remain unchanged. This prevents a future or historical assertion from incorrectly erasing a non-overlapping fact.

## How MiniMemory applies the temporal filter

`HybridMemoryEngine.retrieve()` accepts:

```python
results = engine.retrieve(
    user_id="user-123",
    query="Where did I work?",
    query_entities=[EntityInput("Vedant", "person")],
    as_of=datetime(...),
    known_at=datetime(...),
)
```

- `as_of` is the valid-time instant: when the fact should be true in the modeled world.
- `known_at` is the knowledge-time instant: what the system had recorded by then.
- Both must be timezone-aware. UTC is used internally for comparisons.
- If omitted, both default to the current UTC instant.

Graph traversal filters fact nodes on both temporal axes. Qdrant may return a semantically relevant old memory; the engine asks Neo4j to classify its temporal status and removes memories whose temporal facts are all inactive for the requested snapshot. Memories without graph facts are treated as `timeless` and remain eligible.

## Important limitations

- Automatic extraction of `valid_from` from natural language is not included. The caller supplies it.
- When `valid_from` is omitted, the memory's creation time is used as a conservative default.
- The system uses configured functional predicates; it does not infer ontology cardinality automatically.
- The implementation handles overlapping interval replacement by preserving up to two unaffected fragments. More complex multi-source conflict adjudication and confidence-based belief revision are future work.
- Qdrant's candidate search is not itself bitemporal. The engine checks temporal status after vector candidate generation; use candidate over-fetching and evaluate recall when a user has many superseded memories.
- Cross-database consistency is still handled with compensating actions, not a distributed ACID transaction.

## Recommended mental model

```text
valid time    = when the fact was true in the world
recorded time = when the system knew/recorded this version
```

These axes are independent. A memory system that stores only `created_at` cannot reliably answer both kinds of historical question.

## Graph namespace isolation

v5 stores temporal assertions as `:TemporalFact` nodes rather than reusing v4's `:Fact` label. The `:User`, `:Memory`, and `:Entity` nodes remain compatible with the shared hybrid structure, but fact versions are isolated so a v5 query does not accidentally read v4 facts that lack recorded-time fields. The Qdrant collection defaults to `temporal_memories` to keep the vector records separate from v4's default collection.
