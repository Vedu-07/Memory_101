from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

from .keys import entity_key, fact_key, normalize_name
from .models import GraphMemory


@dataclass(frozen=True, slots=True)
class PreparedMemory:
    memory: dict[str, Any]
    entities: tuple[dict[str, Any], ...]
    facts: tuple[dict[str, Any], ...]


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value else None


def prepare_memory(memory: GraphMemory) -> PreparedMemory:
    """Validate and expand input into parameter maps safe for fixed Cypher."""
    by_identity: dict[tuple[str, str], dict[str, Any]] = {}

    def add_entity(name: str, entity_type: str = "concept") -> dict[str, Any]:
        display_name = " ".join(name.split()).strip()
        display_type = " ".join(entity_type.split()).strip() or "concept"
        key = (normalize_name(display_name), normalize_name(display_type))
        if key not in by_identity:
            by_identity[key] = {
                "entity_key": entity_key(memory.user_id, display_name, display_type),
                "name": display_name,
                "normalized_name": key[0],
                "entity_type": display_type,
            }
        return by_identity[key]

    for item in memory.entities:
        add_entity(item.name, item.entity_type)

    prepared_facts: list[dict[str, Any]] = []
    seen_fact_ids: set[str] = set()
    for fact in memory.facts:
        subject = add_entity(fact.subject, fact.subject_type)
        obj = add_entity(fact.object, fact.object_type)
        predicate = " ".join(fact.predicate.split()).strip()
        normalized_predicate = normalize_name(predicate)
        if not 0.0 <= fact.confidence <= 1.0:
            raise ValueError("fact confidence must be between 0.0 and 1.0")
        if fact.valid_from and fact.valid_from.tzinfo is None:
            raise ValueError("fact.valid_from must be timezone-aware")
        if fact.valid_to and fact.valid_to.tzinfo is None:
            raise ValueError("fact.valid_to must be timezone-aware")

        identifier = fact_key(
            memory.user_id,
            subject["entity_key"],
            normalized_predicate,
            obj["entity_key"],
        )
        if identifier in seen_fact_ids:
            continue
        seen_fact_ids.add(identifier)
        prepared_facts.append(
            {
                "fact_id": identifier,
                "predicate": predicate,
                "normalized_predicate": normalized_predicate,
                "confidence": fact.confidence,
                "valid_from": _iso(fact.valid_from),
                "valid_to": _iso(fact.valid_to),
                "subject_key": subject["entity_key"],
                "object_key": obj["entity_key"],
            }
        )

    return PreparedMemory(
        memory={
            "memory_id": memory.memory_id,
            "user_id": memory.user_id,
            "content": memory.content,
            "memory_type": memory.memory_type.value,
            "importance": memory.importance,
            "created_at": _iso(memory.created_at),
            "updated_at": _iso(memory.updated_at),
        },
        entities=tuple(by_identity.values()),
        facts=tuple(prepared_facts),
    )
