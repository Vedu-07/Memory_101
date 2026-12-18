"""Run the fusion algorithm without installing Qdrant, Neo4j or an embedding model."""
from datetime import datetime, timezone

from minimemory_temporal import MemoryType, ReciprocalRankFusion
from minimemory_temporal.models import GraphEvidence, GraphHit, Memory

now = datetime.now(timezone.utc)
memories = {
    "m-a": Memory("m-a", "u1", "Memory A appears in both lists", MemoryType.SEMANTIC, 0.9, now, now),
    "m-b": Memory("m-b", "u1", "Memory B appears only in vector results", MemoryType.EPISODIC, 0.7, now, now),
    "m-c": Memory("m-c", "u1", "Memory C appears only in graph results", MemoryType.SEMANTIC, 0.8, now, now),
}
vector_ranks = {"m-a": 1, "m-b": 2}
graph_hits = {
    "m-a": GraphHit(
        memory_id="m-a", matched_entity="Project Atlas",
        related_entity_type="project", hops=0, graph_score=1.0,
        evidence=(GraphEvidence("USES", 0.99, "Project Atlas", "Qdrant"),), rank=1,
    ),
    "m-c": GraphHit(
        memory_id="m-c", matched_entity="Qdrant",
        related_entity_type="database", hops=1, graph_score=0.66,
        evidence=(GraphEvidence("RETURNS_CANDIDATES_TO", 0.95, "Qdrant", "Orchestrator"),), rank=2,
    ),
}
vector_similarities = {"m-a": 0.89, "m-b": 0.82, "m-c": 0.61}

results = ReciprocalRankFusion(rrf_k=60).fuse(
    memories, vector_ranks, graph_hits, vector_similarities, top_k=10, now=now
)

for result in results:
    print(
        f"{result.memory.id}: score={result.score:.4f}; "
        f"rrf={result.rrf_score:.4f}; sources={'+'.join(result.sources)}"
    )
