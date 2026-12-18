from __future__ import annotations

import hashlib
import re
import unicodedata


def normalize_name(value: str) -> str:
    if not value or not value.strip():
        raise ValueError("Entity names and predicates must not be empty.")
    value = unicodedata.normalize("NFKC", value)
    return re.sub(r"\s+", " ", value).strip().casefold()


def entity_key(user_id: str, name: str, entity_type: str) -> str:
    raw = "|".join((user_id, normalize_name(entity_type), normalize_name(name)))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def fact_key(user_id: str, subject_key: str, predicate: str, object_key: str) -> str:
    raw = "|".join((user_id, subject_key, normalize_name(predicate), object_key))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()
