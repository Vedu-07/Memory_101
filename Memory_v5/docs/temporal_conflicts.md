# Temporal conflict policy

A conflict is not merely two different values. For functional predicates, two assertions conflict only if their valid-time intervals overlap.

For old interval `O = [old_start, old_end)` and new interval `N = [new_start, new_end)`, MiniMemory preserves the parts of O outside N:

- A left fragment, when O begins before N.
- A right fragment, when N has a finite end and O continues after N.

The old system-knowledge version receives `recorded_to = new_recorded_at`. Corrected fragments are cloned with `recorded_from = new_recorded_at`. The new fact is inserted as another version with its own valid interval and `recorded_from`.

This makes it possible to ask both:

- What do we currently believe was true at valid time T?
- What did we believe at knowledge time K about valid time T?

## Safety rules

1. Never silently overwrite the old fact version.
2. Only auto-resolve conflicts for explicitly configured functional predicates.
3. Do not close non-overlapping valid intervals.
4. Preserve source-memory evidence on corrected snapshots.
5. Keep tenant IDs in every graph write and read.
6. Use deterministic IDs for retries; a retried memory write must not create a second temporal correction.

## What is not solved yet

This is interval-aware versioning, not a general-purpose truth-maintenance system. It does not infer truth from arbitrary text, reconcile competing source reliability, or automatically resolve contradictory multi-valued relations. Those require explicit policy and evaluation.
