"""Deterministic, tenant-scoped graph identifiers."""

from __future__ import annotations

import hashlib
import re
import unicodedata


def normalize_name(value: str) -> str:
    """Normalize an entity name for matching without changing display text."""
    if not value or not value.strip():
        raise ValueError("Entity names and predicates must not be empty")
    normalized = unicodedata.normalize("NFKC", value)
    normalized = re.sub(r"\s+", " ", normalized).strip().casefold()
    return normalized


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def entity_key(user_id: str, name: str, entity_type: str) -> str:
    """Make an entity key unique within a user's graph."""
    return _digest(
        "|".join((user_id, normalize_name(entity_type), normalize_name(name)))
    )


def fact_key(user_id: str, subject_key: str, predicate: str, object_key: str) -> str:
    """Deterministic ID for a user-scoped subject-predicate-object fact."""
    return _digest(
        "|".join((user_id, subject_key, normalize_name(predicate), object_key))
    )
