"""Demonstrate valid time versus recorded/transaction time without databases."""
from datetime import datetime, timezone

from minimemory_temporal import TemporalFactLedger

UTC = timezone.utc


def day(value: int) -> datetime:
    return datetime(2026, 1, value, tzinfo=UTC)


def show(label: str, *, valid_at: datetime, known_at: datetime, ledger: TemporalFactLedger) -> None:
    facts = ledger.query(
        user_id="vedant-demo",
        subject="Vedant",
        predicate="WORKS_AT",
        valid_at=valid_at,
        known_at=known_at,
    )
    values = ", ".join(fact.object for fact in facts) or "(no known fact)"
    print(f"{label}: {values}")


def main() -> None:
    ledger = TemporalFactLedger()

    # On Jan 2, the system records that Vedant works at Company A.
    ledger.assert_fact(
        user_id="vedant-demo",
        subject="Vedant",
        predicate="WORKS_AT",
        object="Company A",
        source_memory_id="memory-a",
        recorded_at=day(2),
        valid_from=day(1),
    )

    # On Jan 10, it learns Vedant actually moved to Company B on Jan 5.
    ledger.assert_fact(
        user_id="vedant-demo",
        subject="Vedant",
        predicate="WORKS_AT",
        object="Company B",
        source_memory_id="memory-b",
        recorded_at=day(10),
        valid_from=day(5),
    )

    show("As the system understood Jan 8 on Jan 4", valid_at=day(8), known_at=day(4), ledger=ledger)
    show("Our corrected understanding of Jan 3 on Jan 11", valid_at=day(3), known_at=day(11), ledger=ledger)
    show("Our corrected understanding of Jan 8 on Jan 11", valid_at=day(8), known_at=day(11), ledger=ledger)

    print("\nFull version history:")
    for fact in ledger.history(user_id="vedant-demo", subject="Vedant", predicate="WORKS_AT"):
        print(
            f"- {fact.object}: valid [{fact.valid_from}, {fact.valid_to}); "
            f"recorded [{fact.recorded_from}, {fact.recorded_to}); "
            f"source={fact.source_memory_id}"
        )


if __name__ == "__main__":
    main()
