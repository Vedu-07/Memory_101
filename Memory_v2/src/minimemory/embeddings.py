from __future__ import annotations

from typing import Protocol, Sequence


Vector = tuple[float, ...]


class EmbeddingEncoder(Protocol):
    """Small interface that any embedding provider can implement."""

    def encode(self, texts: Sequence[str]) -> list[Vector]:
        """Encode each text into a same-dimensional numeric vector."""
        ...


class SentenceTransformerEncoder:
    """Local sentence embeddings backed by Sentence Transformers.

    The model is loaded lazily, so importing MiniMemory does not require the
    optional dependency or download model weights. The first encode call needs
    internet access unless the model is already cached locally.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        self.model_name = model_name
        self._model = None

    def _load_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError(
                    "Sentence Transformers is optional. Install it with "
                    '`pip install -e ".[embeddings]"`'
                ) from exc
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode(self, texts: Sequence[str]) -> list[Vector]:
        if not texts:
            return []

        model = self._load_model()
        encoded = model.encode(
            list(texts),
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [tuple(float(value) for value in row) for row in encoded]
