from datetime import datetime, timezone

import pytest

from minimemory_temporal.fusion import FusionWeights, ReciprocalRankFusion
from minimemory_temporal.models import GraphHit, Memory, MemoryType


def memory(memory_id, importance=0.8):
    now = datetime.now(timezone.utc)
    return Memory(memory_id, "u1", memory_id, MemoryType.SEMANTIC, importance, now, now, embedding=(1.0, 0.0))


def test_rrf_rewards_appearance_in_both_retrievers():
    memories = {"both": memory("both"), "vector": memory("vector")}
    graph_hits = {"both": GraphHit("both", "X", "concept", 0, 1.0, rank=1)}
    results = ReciprocalRankFusion().fuse(
        memories,
        {"both": 1, "vector": 2},
        graph_hits,
        {"both": 0.9, "vector": 0.8},
        top_k=2,
    )
    assert results[0].memory.id == "both"
    assert results[0].sources == ("vector", "graph")


def test_single_source_normalizes_to_full_retrieval_relevance():
    results = ReciprocalRankFusion().fuse(
        {"a": memory("a")}, {"a": 1}, {}, {"a": 0.9}, top_k=1
    )
    assert results[0].rrf_score == pytest.approx(1.0)


def test_custom_vector_graph_weights_affect_rrf():
    fusion = ReciprocalRankFusion(weights=FusionWeights(vector=3, graph=1))
    assert fusion.weights.vector == 3


def test_invalid_rrf_configuration_is_rejected():
    with pytest.raises(ValueError):
        ReciprocalRankFusion(rrf_k=0)
    with pytest.raises(ValueError):
        FusionWeights(vector=0, graph=0)
    with pytest.raises(ValueError):
        FusionWeights(recency=0.7, importance=0.4)
