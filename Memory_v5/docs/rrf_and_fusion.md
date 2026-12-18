# Reciprocal Rank Fusion (RRF) and hybrid scoring

## The score-scale problem

Qdrant may return cosine similarities such as `0.83`, while Neo4j graph retrieval may rank by hop count, fact confidence, or a hand-designed path score. Those values do not share a calibrated scale. Adding them directly (`0.83 + 0.75`) assumes they mean the same thing. They do not.

## Rank fusion

RRF uses each retriever's position rather than comparing raw scores:

\[
RRF(d) = \sum_{r \in retrievers} \frac{w_r}{k + rank_r(d)}
\]

- `d`: a memory candidate;
- `r`: vector or graph retriever;
- `rank_r(d)`: 1-based rank returned by that retriever;
- `w_r`: source weight;
- `k`: smoothing constant (v4 defaults to 60).

A document ranked first by both retrieval channels receives contributions from both. A document found by only one channel receives one contribution.

## Small example

Use equal source weights and `k = 60`:

| Memory | Vector rank | Graph rank | RRF (approx.) |
|---|---:|---:|---:|
| A | 1 | 1 | 0.03279 |
| B | 2 | — | 0.01613 |
| C | — | 2 | 0.01613 |

A is supported by both retrieval channels and receives the largest fusion score. B and C each appear in only one channel.

v4 normalizes RRF to `[0, 1]` using the best possible rank from the retrieval sources that returned candidates for this query. This makes it easier to blend with bounded recency and importance signals. It does not make the score a calibrated probability.

## Final score

The normalized RRF relevance is blended with recency and importance:

\[
Final = 0.65 \cdot RRF_{norm} + 0.20 \cdot Recency + 0.15 \cdot Importance
\]

Recency uses exponential half-life decay:

\[
Recency = 2^{-age\_days / half\_life\_days}
\]

The defaults are learning parameters, not universal constants. Tune them against a labeled retrieval set and measure metrics such as Precision@K, Recall@K, MRR, nDCG, latency, and token budget.

## Important diagnostic distinction

A graph-only candidate can have a cosine similarity calculated from its stored embedding for inspection. It does **not** receive a vector rank unless Qdrant's vector search actually returned it in the vector candidate list. This keeps the `sources` and RRF interpretation honest.
