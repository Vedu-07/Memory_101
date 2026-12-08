from __future__ import annotations

import pytest


class MappingEncoder:
    """Deterministic fake encoder: tests mechanics, not language semantics."""

    def __init__(self, mapping: dict[str, tuple[float, ...]]) -> None:
        self.mapping = mapping

    def encode(self, texts):
        return [self.mapping.get(text, (0.0, 0.0, 1.0)) for text in texts]


@pytest.fixture
def mapping_encoder():
    return MappingEncoder(
        {
            "User prefers Python for backend development.": (1.0, 0.0, 0.0),
            "Which programming language does the user enjoy for server-side work?": (0.98, 0.2, 0.0),
            "User loves cooking Italian food.": (0.0, 1.0, 0.0),
            "I enjoy preparing pasta and Italian meals.": (0.0, 0.95, 0.1),
            "User prefers Go for backend development.": (0.96, 0.25, 0.0),
            "User likes Go for server-side projects.": (0.95, 0.28, 0.0),
            "What should I cook for dinner?": (0.0, 0.9, 0.2),
            "An unrelated memory about travel.": (-1.0, 0.0, 0.0),
            "User uses a database.": (0.2, 0.2, 0.9),
        }
    )
