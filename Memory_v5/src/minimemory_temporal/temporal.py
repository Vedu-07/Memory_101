"""Bitemporal fact model and reference ledger used by MiniMemory v5.

Valid time answers: when was the fact true in the world?
Transaction/recorded time answers: when did this system believe/record it?
Intervals are half-open: [start, end).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Iterable
from uuid import uuid4


def ensure_aware(value: datetime, field_name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware")
    return value.astimezone(timezone.utc)


def normalize_predicate(value: str) -> str:
    normalized = "_".join(value.strip().upper().replace("-", " ").split())
    if not normalized:
        raise ValueError("predicate cannot be empty")
    return normalized


def intervals_overlap(
    left_start: datetime | None,
    left_end: datetime | None,
    right_start: datetime | None,
    right_end: datetime | None,
) -> bool:
    """Return whether two half-open intervals overlap; None means unbounded."""
    left_start = ensure_aware(left_start, "left_start") if left_start else None
    left_end = ensure_aware(left_end, "left_end") if left_end else None
    right_start = ensure_aware(right_start, "right_start") if right_start else None
    right_end = ensure_aware(right_end, "right_end") if right_end else None
    if left_end is not None and right_start is not None and left_end <= right_start:
        return False
    if right_end is not None and left_start is not None and right_end <= left_start:
        return False
    return True


def subtract_interval(
    old_start: datetime | None,
    old_end: datetime | None,
    new_start: datetime,
    new_end: datetime | None,
) -> tuple[tuple[datetime | None, datetime | None], ...]:
    """Return portions of [old_start, old_end) outside [new_start, new_end).

    None means an unbounded endpoint. The incoming assertion only replaces the
    overlapping portion of the old functional fact.
    """
    new_start = ensure_aware(new_start, "new_start")
    old_start = ensure_aware(old_start, "old_start") if old_start else None
    old_end = ensure_aware(old_end, "old_end") if old_end else None
    new_end = ensure_aware(new_end, "new_end") if new_end else None
    if old_start is not None and old_end is not None and old_end <= old_start:
        return ()
    if new_end is not None and new_end <= new_start:
        raise ValueError("new_end must be later than new_start")

    overlaps_left = new_end is None or old_start is None or old_start < new_end
    overlaps_right = old_end is None or old_end > new_start
    if not (overlaps_left and overlaps_right):
        return ((old_start, old_end),)

    fragments: list[tuple[datetime | None, datetime | None]] = []
    # Preserve the old fact before the new interval begins.
    if old_start is None or old_start < new_start:
        left_end = new_start if old_end is None or old_end > new_start else old_end
        if old_start is None or left_end > old_start:
            fragments.append((old_start, left_end))

    # Preserve the old fact after a finite new interval ends.
    if new_end is not None and (old_end is None or old_end > new_end):
        right_start = new_end if old_start is None or old_start < new_end else old_start
        if old_end is None or old_end > right_start:
            fragments.append((right_start, old_end))

    return tuple(fragments)


@dataclass(frozen=True, slots=True)
class TemporalFactVersion:
    """One bitemporal version of a subject-predicate-object assertion."""

    fact_id: str
    user_id: str
    subject: str
    predicate: str
    object: str
    valid_from: datetime | None
    valid_to: datetime | None
    recorded_from: datetime
    recorded_to: datetime | None
    confidence: float
    source_memory_id: str
    supersedes_fact_id: str | None = None

    def __post_init__(self) -> None:
        if not self.user_id.strip():
            raise ValueError("user_id cannot be empty")
        if not self.subject.strip() or not self.object.strip():
            raise ValueError("subject and object cannot be empty")
        if not self.source_memory_id.strip():
            raise ValueError("source_memory_id cannot be empty")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")
        object.__setattr__(self, "predicate", normalize_predicate(self.predicate))
        for name in ("valid_from", "valid_to", "recorded_from", "recorded_to"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, ensure_aware(value, name))
        if self.valid_from and self.valid_to and self.valid_to <= self.valid_from:
            raise ValueError("valid_to must be later than valid_from")
        if self.recorded_to and self.recorded_to <= self.recorded_from:
            raise ValueError("recorded_to must be later than recorded_from")

    def is_valid_at(self, instant: datetime) -> bool:
        instant = ensure_aware(instant, "valid_at")
        return (self.valid_from is None or self.valid_from <= instant) and (
            self.valid_to is None or instant < self.valid_to
        )

    def was_known_at(self, instant: datetime) -> bool:
        instant = ensure_aware(instant, "known_at")
        return self.recorded_from <= instant and (
            self.recorded_to is None or instant < self.recorded_to
        )

    def matches(self, *, valid_at: datetime, known_at: datetime) -> bool:
        return self.is_valid_at(valid_at) and self.was_known_at(known_at)


@dataclass(frozen=True, slots=True)
class TemporalAssertionResult:
    inserted: TemporalFactVersion
    closed_versions: tuple[TemporalFactVersion, ...]
    corrected_snapshots: tuple[TemporalFactVersion, ...]


class TemporalFactLedger:
    """Small in-memory reference implementation of bitemporal correction rules.

    The production adapter applies the same rules transactionally in Neo4j. This
    class exists for deterministic learning, examples, and unit tests.
    """

    DEFAULT_FUNCTIONAL_PREDICATES = frozenset({
        "WORKS_AT", "LIVES_IN", "CURRENT_ROLE", "PRIMARY_DATABASE",
        "HAS_PRIMARY_LANGUAGE", "REPORTS_TO",
    })

    def __init__(self, functional_predicates: Iterable[str] | None = None) -> None:
        predicates = self.DEFAULT_FUNCTIONAL_PREDICATES if functional_predicates is None else functional_predicates
        self.functional_predicates = frozenset(normalize_predicate(p) for p in predicates)
        self._facts: dict[str, TemporalFactVersion] = {}

    def assert_fact(
        self,
        *,
        user_id: str,
        subject: str,
        predicate: str,
        object: str,
        source_memory_id: str,
        recorded_at: datetime,
        valid_from: datetime | None = None,
        valid_to: datetime | None = None,
        confidence: float = 1.0,
        assertion_id: str | None = None,
    ) -> TemporalAssertionResult:
        recorded_at = ensure_aware(recorded_at, "recorded_at")
        valid_from = ensure_aware(valid_from, "valid_from") if valid_from else recorded_at
        valid_to = ensure_aware(valid_to, "valid_to") if valid_to else None
        predicate = normalize_predicate(predicate)
        if valid_to is not None and valid_to <= valid_from:
            raise ValueError("valid_to must be later than valid_from")
        if not user_id.strip() or not subject.strip() or not object.strip():
            raise ValueError("user_id, subject and object cannot be empty")
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")

        fact_id = assertion_id or str(uuid4())
        existing = self._facts.get(fact_id)
        if existing is not None:
            # Idempotent retry: the same ID must represent the same assertion.
            same_assertion = (
                existing.user_id == user_id
                and existing.subject.casefold() == subject.casefold()
                and existing.predicate == predicate
                and existing.object.casefold() == object.casefold()
                and existing.valid_from == valid_from
                and existing.valid_to == valid_to
                and existing.source_memory_id == source_memory_id
            )
            if not same_assertion:
                raise ValueError("assertion_id already exists for a different fact")
            return TemporalAssertionResult(existing, (), ())

        closed: list[TemporalFactVersion] = []
        snapshots: list[TemporalFactVersion] = []
        if predicate in self.functional_predicates:
            active_conflicts = [
                fact for fact in self._facts.values()
                if fact.user_id == user_id
                and fact.subject.casefold() == subject.casefold()
                and fact.predicate == predicate
                and fact.object.casefold() != object.casefold()
                and fact.recorded_to is None
            ]
            for old in active_conflicts:
                if recorded_at <= old.recorded_from:
                    raise ValueError("recorded_at must be later than the version being superseded")
                fragments = subtract_interval(old.valid_from, old.valid_to, valid_from, valid_to)
                # If the asserted intervals do not overlap, both values can be true
                # at different times, so there is no conflict to resolve.
                if fragments == ((old.valid_from, old.valid_to),):
                    continue
                closed_old = replace(old, recorded_to=recorded_at)
                self._facts[old.fact_id] = closed_old
                closed.append(closed_old)
                for fragment_start, fragment_end in fragments:
                    snapshot_id = str(uuid4())
                    snapshot = replace(
                        old,
                        fact_id=snapshot_id,
                        valid_from=fragment_start,
                        valid_to=fragment_end,
                        recorded_from=recorded_at,
                        recorded_to=None,
                        supersedes_fact_id=old.fact_id,
                    )
                    self._facts[snapshot_id] = snapshot
                    snapshots.append(snapshot)

        inserted = TemporalFactVersion(
            fact_id=fact_id,
            user_id=user_id,
            subject=subject.strip(),
            predicate=predicate,
            object=object.strip(),
            valid_from=valid_from,
            valid_to=valid_to,
            recorded_from=recorded_at,
            recorded_to=None,
            confidence=confidence,
            source_memory_id=source_memory_id,
        )
        self._facts[fact_id] = inserted
        return TemporalAssertionResult(inserted, tuple(closed), tuple(snapshots))

    def query(
        self,
        *,
        user_id: str,
        valid_at: datetime,
        known_at: datetime | None = None,
        subject: str | None = None,
        predicate: str | None = None,
    ) -> list[TemporalFactVersion]:
        valid_at = ensure_aware(valid_at, "valid_at")
        known_at = ensure_aware(known_at or datetime.now(timezone.utc), "known_at")
        wanted_predicate = normalize_predicate(predicate) if predicate else None
        matches = [
            fact for fact in self._facts.values()
            if fact.user_id == user_id
            and fact.matches(valid_at=valid_at, known_at=known_at)
            and (subject is None or fact.subject.casefold() == subject.casefold())
            and (wanted_predicate is None or fact.predicate == wanted_predicate)
        ]
        return sorted(matches, key=lambda item: (item.recorded_from, item.fact_id), reverse=True)

    def history(self, *, user_id: str, subject: str, predicate: str) -> list[TemporalFactVersion]:
        wanted = normalize_predicate(predicate)
        return sorted(
            [fact for fact in self._facts.values()
             if fact.user_id == user_id
             and fact.subject.casefold() == subject.casefold()
             and fact.predicate == wanted],
            key=lambda item: (item.recorded_from, item.valid_from or item.recorded_from),
        )

    def all_versions(self, *, user_id: str) -> list[TemporalFactVersion]:
        return sorted(
            [fact for fact in self._facts.values() if fact.user_id == user_id],
            key=lambda item: item.recorded_from,
        )
