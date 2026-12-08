# Lesson: Embeddings, Cosine Similarity, and Semantic Memory

This lesson is paired with MiniMemory v1. Read the concepts, then inspect `src/minimemory/embeddings.py`, `similarity.py`, and `retrieval.py`.

## 1. Why lexical overlap fails

Suppose we store this memory:

> User prefers Python for backend development.

Then receive this query:

> Which programming language does the user enjoy using for server-side work?

A keyword-based algorithm sees few shared words. A human sees a likely paraphrase:

- `prefers` is close in meaning to `enjoys`
- `backend` is often used in a similar context to `server-side`
- the query asks for a programming language, and the memory names Python

The limitation is not that keyword search is always bad. It is that exact-token overlap is a weak approximation of meaning. Lexical methods can be valuable when exact terms, identifiers, names, or rare domain words matter.

## 2. What is an embedding?

An embedding model maps an input into a fixed-length list of numbers:

```text
"User prefers Python for backend development."
                     |
                     v
              embedding model
                     |
                     v
[0.012, -0.081, 0.144, ..., 0.027]
```

For the default `sentence-transformers/all-MiniLM-L6-v2` model, the output has 384 dimensions. Each coordinate is not a human-readable label such as `python_score` or `backend_score`. The representation is distributed across the dimensions. The model has learned statistical patterns that make vector comparisons useful for tasks such as sentence similarity and semantic search.

A vector on its own is not a memory system. It doesn't tell us whether to store something, whose memory it is, whether the fact is current, or whether it is important. It is a representation used by one component of the memory system.

## 3. Geometry intuition

Picture a simplified two-dimensional space. Real embedding spaces typically have hundreds or more dimensions, so this is just an analogy:

```text
                 y
                 ^
                 |      A: "User enjoys Python"
                 |     /
                 |    /   B: "User prefers Python"
                 |   /  (nearby directions)
                 |
                 +--------------------------> x
                               C: "Italian recipes"
```

If two sentences are related in the way a model learned to represent, their vectors may point in similar directions. Unrelated sentences may point in different directions. This is a learned tendency, not a guarantee: the model can still rank the wrong item first.

## 4. Cosine similarity

Cosine similarity compares the angle between two vectors:

\[
\operatorname{cos}(A,B)=\frac{A\cdot B}{\|A\|\|B\|}
\]

Where:

- `A · B` is the dot product.
- `||A||` is the magnitude (Euclidean norm) of vector `A`.
- The result is between `-1` and `1` for non-zero real vectors.

Common interpretations:

- `1`: same direction.
- `0`: orthogonal directions.
- `-1`: opposite directions.

Text embedding models are not guaranteed to use the whole range uniformly. A cosine value is not a probability. A value of `0.72` does **not** mean “72% likely to be relevant.” Thresholds must be calibrated for the model and task.

The implementation in `similarity.py` calculates the dot product, both vector norms, validates dimensions, and returns zero for a zero vector. The normal model encoder emits normalized embeddings; cosine is still computed defensively so tests and future encoders work correctly.

## 5. Query-time retrieval step by step

For a request such as `"What language do I like for backend work?"`, MiniMemory v1:

1. Normalizes and embeds the query.
2. Gets candidate memories for the requested `user_id` only.
3. Compares the query vector to each candidate's stored vector using cosine similarity.
4. Calculates a recency signal from the memory's update timestamp.
5. Combines semantic relevance, recency, and importance into a ranking score.
6. Sorts by score and returns the top `k` items.

```text
query text -> query vector
                    |
                    v
       candidates for this user only
                    |
                    v
       cosine(query, memory_vector)
                    |
                    +---- recency
                    +---- importance
                    |
                    v
              ranking score
                    |
                    v
               top-k results
```

This is still an exact linear scan. With `N` memories, scoring requires comparing the query with each of the user's `N` vectors. That's fine for learning and small collections; a vector index becomes useful as the collection grows.

## 6. Why do we still use recency and importance?

Semantic similarity answers:

> Is this memory close in meaning to the current query?

It doesn't answer:

- Is the memory still current?
- Was it important?
- Is it worth spending context tokens on?

The starter formula is:

```text
final_score = 0.40 * max(0, cosine) + 0.35 * recency + 0.25 * importance
```

The `max(0, cosine)` portion prevents negative similarity from contributing positively. The raw cosine remains in each result so the signal can be inspected. Recency follows a half-life curve: with a 30-day half-life, the recency score is 1.0 at age zero, 0.5 after 30 days, and 0.25 after 60 days.

These weights are a teaching baseline, not universal optimums. They can cause an old or weakly matched memory to rank poorly—or an important recent memory to rank highly even when it is only loosely related. `min_similarity` is an optional filter to exclude semantically weak matches; its threshold should be calibrated from labelled examples.

## 7. Important operations and failure modes

### Store and query with the same model

Vectors are meaningful relative to the embedding model that produced them. If stored memories were embedded with model A and a query is embedded with unrelated model B, their coordinates are not safely comparable. Changing embedding models generally requires re-embedding all stored text.

### Re-embed after changing text

The vector is derived from the text. If the content changes but the old vector remains, retrieval uses stale semantics. `MemoryEngine.update(..., content=...)` therefore creates a new vector before changing the record.

### Model context limits

Embedding models process finite input lengths. The default MiniLM model card states that inputs longer than 256 word pieces are truncated. Long conversations or documents should be converted into appropriately sized memories or summaries instead of blindly embedding everything as one long string.

### Similarity is not truth

Two memories can be semantically close yet conflict:

- “User prefers Python.”
- “User no longer prefers Python.”

A similarity-based consolidation rule might merge them even though the negation flips the meaning. That's why the v1 consolidation function is explicitly a heuristic, and why later evolution needs contradiction detection, time awareness, and stronger policies.

### Embeddings don't automatically solve retrieval

Retrieval quality still depends on the model, memory quality, user scoping, filtering, ranking, and evaluation data. For more challenging systems, a common pattern is a fast semantic retrieval stage followed by a separate reranker that examines query-candidate pairs more carefully.

## 8. Exercises

1. Run `python examples/retrieval_comparison.py`. Which query/memory pairs have low lexical overlap but potentially high semantic similarity?
2. Change the query into a different paraphrase. Does the top result change?
3. Change `min_similarity` from `0.2` to `0.4` and then `0.6`. What relevant items disappear? What irrelevant ones are filtered out?
4. Give two memories different importance values while keeping their semantic similarities close. Watch how the weighted score changes.
5. Alter the half-life from 30 days to 7 days. How quickly do older memories lose rank?
6. Try a negated memory pair and inspect consolidation. Why is cosine similarity not enough to safely merge facts?
7. Make a tiny labelled test set of 10 queries and mark which memories should be retrieved. Compare top-1 accuracy and recall at 3 before changing the weights.

## References

- [Sentence Transformers quickstart](https://www.sbert.net/docs/quickstart.html)
- [Semantic textual similarity documentation](https://sbert.net/docs/sentence_transformer/usage/semantic_textual_similarity.html)
- [all-MiniLM-L6-v2 model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
