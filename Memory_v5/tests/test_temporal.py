from datetime import datetime, timezone

import pytest

from minimemory_temporal import FactInput, TemporalFactLedger, intervals_overlap
from minimemory_temporal.temporal_graph_store import (
    CLOSE_RECORDED_VERSION,
    CREATE_CORRECTED_SNAPSHOT,
    CREATE_TEMPORAL_FACT,
    FIND_ENTITY_MEMORIES_AT_TIME,
    FIND_OPEN_FUNCTIONAL_FACTS,
    MEMORY_TEMPORAL_STATUS,
    RELATED_MEMORIES_AT_TIME,
    TemporalNeo4jGraphStore,
)
from minimemory_temporal.models import GraphMemoryInput, MemoryType

UTC = timezone.utc


def dt(day: int, hour: int = 0) -> datetime:
    return datetime(2026, 1, day, hour, tzinfo=UTC)


def test_valid_time_and_recorded_time_answer_different_questions():
    ledger = TemporalFactLedger()
    ledger.assert_fact(
        user_id="u1", subject="Vedant", predicate="WORKS_AT", object="Company A",
        source_memory_id="m1", recorded_at=dt(2), valid_from=dt(1),
    )
    ledger.assert_fact(
        user_id="u1", subject="Vedant", predicate="WORKS_AT", object="Company B",
        source_memory_id="m2", recorded_at=dt(10), valid_from=dt(5),
    )

    # What was true and known on Jan 4?
    known_then = ledger.query(user_id="u1", valid_at=dt(4), known_at=dt(4), subject="Vedant", predicate="WORKS_AT")
    assert [fact.object for fact in known_then] == ["Company A"]

    # Current knowledge says Company A ended Jan 5, although we learned that on Jan 10.
    corrected_history = ledger.query(user_id="u1", valid_at=dt(4), known_at=dt(11), subject="Vedant", predicate="WORKS_AT")
    assert [fact.object for fact in corrected_history] == ["Company A"]

    current = ledger.query(user_id="u1", valid_at=dt(11), known_at=dt(11), subject="Vedant", predicate="WORKS_AT")
    assert [fact.object for fact in current] == ["Company B"]


def test_system_history_preserves_the_old_open_ended_belief():
    ledger = TemporalFactLedger()
    ledger.assert_fact(user_id="u1", subject="Project", predicate="PRIMARY_DATABASE", object="Postgres",
                       source_memory_id="m1", recorded_at=dt(2), valid_from=dt(1))
    ledger.assert_fact(user_id="u1", subject="Project", predicate="PRIMARY_DATABASE", object="Qdrant",
                       source_memory_id="m2", recorded_at=dt(10), valid_from=dt(5))

    # At Jan 4, as the system then understood reality, Postgres had no known end date.
    history_then = ledger.query(user_id="u1", valid_at=dt(8), known_at=dt(4), subject="Project")
    assert [fact.object for fact in history_then] == ["Postgres"]
    assert history_then[0].valid_to is None

    # With today's knowledge, Postgres is known to have ended on Jan 5,
    # and Qdrant is now the active database.
    history_now = ledger.query(user_id="u1", valid_at=dt(8), known_at=dt(11), subject="Project")
    assert [fact.object for fact in history_now] == ["Qdrant"]


def test_non_functional_predicates_can_have_multiple_current_values():
    ledger = TemporalFactLedger()
    ledger.assert_fact(user_id="u1", subject="Vedant", predicate="LIKES_LANGUAGE", object="Python",
                       source_memory_id="m1", recorded_at=dt(2))
    ledger.assert_fact(user_id="u1", subject="Vedant", predicate="LIKES_LANGUAGE", object="Go",
                       source_memory_id="m2", recorded_at=dt(3))
    facts = ledger.query(user_id="u1", valid_at=dt(4), known_at=dt(4), subject="Vedant", predicate="LIKES_LANGUAGE")
    assert {fact.object for fact in facts} == {"Python", "Go"}


def test_functional_predicate_conflict_closes_previous_value_and_keeps_snapshot():
    ledger = TemporalFactLedger()
    old = ledger.assert_fact(user_id="u1", subject="Vedant", predicate="WORKS_AT", object="A",
                             source_memory_id="m1", recorded_at=dt(2), valid_from=dt(1))
    new = ledger.assert_fact(user_id="u1", subject="Vedant", predicate="WORKS_AT", object="B",
                             source_memory_id="m2", recorded_at=dt(10), valid_from=dt(5))
    assert len(new.closed_versions) == 1
    assert len(new.corrected_snapshots) == 1
    assert new.closed_versions[0].recorded_to == dt(10)
    assert new.corrected_snapshots[0].valid_to == dt(5)
    assert new.corrected_snapshots[0].recorded_from == dt(10)
    assert new.inserted.object == "B"


def test_half_open_valid_interval_excludes_end_boundary():
    ledger = TemporalFactLedger()
    ledger.assert_fact(user_id="u1", subject="Service", predicate="RUNS_ON", object="VM-A",
                       source_memory_id="m1", recorded_at=dt(2), valid_from=dt(1), valid_to=dt(5))
    assert ledger.query(user_id="u1", valid_at=dt(4), known_at=dt(4), subject="Service")
    assert ledger.query(user_id="u1", valid_at=dt(5), known_at=dt(5), subject="Service") == []


def test_ledger_is_tenant_scoped():
    ledger = TemporalFactLedger()
    ledger.assert_fact(user_id="u1", subject="A", predicate="WORKS_AT", object="X",
                       source_memory_id="m1", recorded_at=dt(2))
    assert ledger.query(user_id="u2", valid_at=dt(3), known_at=dt(3)) == []


def test_temporal_input_rejects_naive_or_empty_intervals():
    with pytest.raises(ValueError, match="timezone-aware"):
        FactInput("A", "WORKS_AT", "B", valid_from=datetime(2026, 1, 1))
    with pytest.raises(ValueError, match="later"):
        FactInput("A", "WORKS_AT", "B", valid_from=dt(2), valid_to=dt(2))


def test_temporal_fact_versions_require_valid_recorded_intervals():
    ledger = TemporalFactLedger()
    with pytest.raises(ValueError, match="later"):
        ledger.assert_fact(user_id="u1", subject="A", predicate="WORKS_AT", object="B",
                           source_memory_id="m1", recorded_at=dt(2), valid_from=dt(2), valid_to=dt(1))


def test_correction_with_same_object_does_not_close_same_value():
    ledger = TemporalFactLedger()
    ledger.assert_fact(user_id="u1", subject="A", predicate="WORKS_AT", object="B",
                       source_memory_id="m1", recorded_at=dt(2))
    next_assertion = ledger.assert_fact(user_id="u1", subject="A", predicate="WORKS_AT", object="B",
                                        source_memory_id="m2", recorded_at=dt(3))
    assert next_assertion.closed_versions == ()
    assert next_assertion.corrected_snapshots == ()


def test_ledger_history_contains_prior_and_current_system_versions():
    ledger = TemporalFactLedger()
    ledger.assert_fact(user_id="u1", subject="A", predicate="CURRENT_ROLE", object="Engineer",
                       source_memory_id="m1", recorded_at=dt(2))
    ledger.assert_fact(user_id="u1", subject="A", predicate="CURRENT_ROLE", object="Lead",
                       source_memory_id="m2", recorded_at=dt(3))
    history = ledger.history(user_id="u1", subject="A", predicate="CURRENT_ROLE")
    assert len(history) == 3  # original belief, corrected snapshot, new value
    assert sum(item.recorded_to is None for item in history) == 2


def test_neo4j_temporal_preparation_generates_stable_ids_and_times():
    now = dt(12)
    memory = GraphMemoryInput.create(
        memory_id="m-test", user_id="u1", content="A works at B", memory_type=MemoryType.SEMANTIC,
        importance=0.9,
        facts=[FactInput("A", "WORKS_AT", "B", valid_from=dt(5))], now=now,
    )
    entities, facts = TemporalNeo4jGraphStore._prepare_temporal(memory)
    assert len(entities) == 2
    assert facts[0]["valid_from"] == dt(5).isoformat()
    assert facts[0]["recorded_from"] == now.isoformat()
    assert facts[0]["fact_id"] == TemporalNeo4jGraphStore._prepare_temporal(memory)[1][0]["fact_id"]
    assert facts[0]["slot_id"]


def test_temporal_neo4j_queries_filter_both_time_dimensions_and_tenant():
    for query in (FIND_ENTITY_MEMORIES_AT_TIME, RELATED_MEMORIES_AT_TIME, MEMORY_TEMPORAL_STATUS):
        assert "$valid_at" in query
        assert "$known_at" in query
        assert "$user_id" in query
    assert "recorded_to" in FIND_ENTITY_MEMORIES_AT_TIME
    assert "valid_to" in RELATED_MEMORIES_AT_TIME
    assert ":TemporalFact" in FIND_ENTITY_MEMORIES_AT_TIME
    assert "TEMPORAL_PARTICIPATES_IN" in RELATED_MEMORIES_AT_TIME


def test_functional_predicate_write_uses_bitemporal_snapshot_strategy():
    assert "$slot_id" in FIND_OPEN_FUNCTIONAL_FACTS
    assert "recorded_to IS NULL" in FIND_OPEN_FUNCTIONAL_FACTS
    assert "SET old.recorded_to = datetime($recorded_at)" in CLOSE_RECORDED_VERSION
    assert "REVISION_OF" in CREATE_CORRECTED_SNAPSHOT
    assert "SUPERSEDES" in CREATE_TEMPORAL_FACT


def test_finite_correction_splits_old_valid_interval_into_left_and_right_snapshots():
    ledger = TemporalFactLedger()
    ledger.assert_fact(
        user_id="u1", subject="Service", predicate="PRIMARY_DATABASE", object="Postgres",
        source_memory_id="m1", recorded_at=dt(2), valid_from=dt(1), valid_to=dt(31),
    )
    correction = ledger.assert_fact(
        user_id="u1", subject="Service", predicate="PRIMARY_DATABASE", object="Qdrant",
        source_memory_id="m2", recorded_at=dt(12), valid_from=dt(5), valid_to=dt(10),
    )
    assert len(correction.corrected_snapshots) == 2
    ranges = {(item.valid_from, item.valid_to) for item in correction.corrected_snapshots}
    assert ranges == {(dt(1), dt(5)), (dt(10), dt(31))}

    at_jan_3 = ledger.query(user_id="u1", valid_at=dt(3), known_at=dt(13), subject="Service")
    at_jan_7 = ledger.query(user_id="u1", valid_at=dt(7), known_at=dt(13), subject="Service")
    at_jan_15 = ledger.query(user_id="u1", valid_at=dt(15), known_at=dt(13), subject="Service")
    assert [item.object for item in at_jan_3] == ["Postgres"]
    assert [item.object for item in at_jan_7] == ["Qdrant"]
    assert [item.object for item in at_jan_15] == ["Postgres"]


def test_non_overlapping_functional_assertions_do_not_supersede_each_other():
    ledger = TemporalFactLedger()
    ledger.assert_fact(
        user_id="u1", subject="Service", predicate="PRIMARY_DATABASE", object="Postgres",
        source_memory_id="m1", recorded_at=dt(2), valid_from=dt(1), valid_to=dt(5),
    )
    next_fact = ledger.assert_fact(
        user_id="u1", subject="Service", predicate="PRIMARY_DATABASE", object="Qdrant",
        source_memory_id="m2", recorded_at=dt(10), valid_from=dt(10),
    )
    assert next_fact.closed_versions == ()
    assert next_fact.corrected_snapshots == ()
    assert {item.object for item in ledger.query(user_id="u1", valid_at=dt(3), known_at=dt(11))} == {"Postgres"}
    assert {item.object for item in ledger.query(user_id="u1", valid_at=dt(11), known_at=dt(11))} == {"Qdrant"}


def test_assertion_id_is_idempotent_but_cannot_be_reused_for_different_fact():
    ledger = TemporalFactLedger()
    first = ledger.assert_fact(
        user_id="u1", subject="A", predicate="WORKS_AT", object="B",
        source_memory_id="m1", recorded_at=dt(2), assertion_id="assert-1",
    )
    retry = ledger.assert_fact(
        user_id="u1", subject="A", predicate="WORKS_AT", object="B",
        source_memory_id="m1", recorded_at=dt(2), assertion_id="assert-1",
    )
    assert retry.inserted.fact_id == first.inserted.fact_id
    with pytest.raises(ValueError, match="different fact"):
        ledger.assert_fact(
            user_id="u1", subject="A", predicate="WORKS_AT", object="C",
            source_memory_id="m1", recorded_at=dt(2), assertion_id="assert-1",
        )


def test_half_open_intervals_only_touching_at_boundary_do_not_overlap():
    assert intervals_overlap(dt(1), dt(5), dt(4), dt(8)) is True
    assert intervals_overlap(dt(1), dt(5), dt(5), dt(8)) is False
    assert intervals_overlap(None, dt(5), dt(5), None) is False


def test_one_memory_cannot_assert_overlapping_values_for_functional_predicate():
    now = dt(15)
    memory = GraphMemoryInput.create(
        memory_id="m-contradictory", user_id="u1", content="conflicting assertions",
        memory_type=MemoryType.SEMANTIC, importance=0.5,
        facts=[
            FactInput("A", "WORKS_AT", "Company A", valid_from=dt(1)),
            FactInput("A", "WORKS_AT", "Company B", valid_from=dt(5)),
        ],
        now=now,
    )
    with pytest.raises(ValueError, match="overlapping values"):
        TemporalNeo4jGraphStore._prepare_temporal(memory)
