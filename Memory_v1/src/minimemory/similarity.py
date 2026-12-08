from __future__ import annotations

import math
import re


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by",
    "for", "from", "how", "i", "in", "is", "it", "of", "on",
    "or", "the", "to", "was", "what", "when", "where", "which",
    "who", "why", "with", "do", "does", "did", "this", "that",
    "user",
}


def tokenize(text: str) -> set[str]:
    words = re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())
    return {word for word in words if word not in STOPWORDS}


def jaccard_similarity(text_a: str, text_b: str) -> float:
    """Simple lexical baseline retained for teaching and comparisons."""
    a = tokenize(text_a)
    b = tokenize(text_b)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def cosine_similarity(vector_a: tuple[float, ...], vector_b: tuple[float, ...]) -> float:
    """Cosine similarity between two vectors, with defensive validation."""
    if len(vector_a) != len(vector_b):
        raise ValueError(
            f"Vector dimensions differ: {len(vector_a)} != {len(vector_b)}"
        )
    if not vector_a:
        return 0.0

    dot = sum(a * b for a, b in zip(vector_a, vector_b))
    norm_a = math.sqrt(sum(value * value for value in vector_a))
    norm_b = math.sqrt(sum(value * value for value in vector_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    # Numerical errors can put the result infinitesimally outside [-1, 1].
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))
