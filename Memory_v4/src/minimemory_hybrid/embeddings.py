from __future__ import annotations

from typing import Protocol, Sequence

Vector = tuple[float, ...]


class EmbeddingEncoder(Protocol):
    def encode(self, texts: Sequence[str]) -> list[Vector]:
        """Return one fixed-dimensional vector for each input text."""
        ...


class SentenceTransformerEncoder:
    """Lazy local embedding encoder. The first call may download model weights."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model = None

    def _load_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError(
                    'Install embeddings with: python -m pip install -e ".[embeddings]"'
                ) from exc
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode(self, texts: Sequence[str]) -> list[Vector]:
        if not texts:
            return []
        encoded = self._load_model().encode(
            list(texts), normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False,
        )
        return [tuple(float(value) for value in row) for row in encoded]


class DeterministicDemoEncoder:
    """Stable feature-hashing encoder for plumbing demos only, NOT semantic search.

    This lets tests and the first demo run without downloading a model. It does
    not understand paraphrases; use SentenceTransformerEncoder for real retrieval.
    """

    def __init__(self, dimensions: int = 128) -> None:
        if dimensions < 8:
            raise ValueError("dimensions must be at least 8")
        self.dimensions = dimensions

    def encode(self, texts: Sequence[str]) -> list[Vector]:
        import hashlib
        import math
        import re

        vectors: list[Vector] = []
        for text in texts:
            values = [0.0] * self.dimensions
            tokens = re.findall(r"[a-z0-9_]+", text.casefold())
            for token in tokens:
                digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
                number = int.from_bytes(digest, "big")
                index = number % self.dimensions
                sign = 1.0 if (number >> 8) & 1 else -1.0
                values[index] += sign
            norm = math.sqrt(sum(value * value for value in values))
            if norm:
                values = [value / norm for value in values]
            vectors.append(tuple(values))
        return vectors
