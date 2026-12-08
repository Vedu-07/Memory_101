import math
import pytest

from minimemory.similarity import cosine_similarity, jaccard_similarity


def test_cosine_similarity_identical_direction_is_one():
    assert cosine_similarity((3.0, 4.0), (6.0, 8.0)) == pytest.approx(1.0)


def test_cosine_similarity_orthogonal_vectors_is_zero():
    assert cosine_similarity((1.0, 0.0), (0.0, 1.0)) == pytest.approx(0.0)


def test_cosine_similarity_opposite_direction_is_minus_one():
    assert cosine_similarity((1.0, 0.0), (-1.0, 0.0)) == pytest.approx(-1.0)


def test_cosine_similarity_rejects_dimension_mismatch():
    with pytest.raises(ValueError, match="dimensions differ"):
        cosine_similarity((1.0, 0.0), (1.0, 0.0, 0.0))


def test_cosine_similarity_zero_vector_returns_zero():
    assert cosine_similarity((0.0, 0.0), (1.0, 2.0)) == 0.0


def test_jaccard_baseline_is_available_for_comparison():
    score = jaccard_similarity(
        "What programming language does the user enjoy for server-side work?",
        "User prefers Python for backend development.",
    )
    assert 0.0 <= score <= 1.0
