from __future__ import annotations

import os
from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timezone
from typing import Sequence, Any
from uuid import uuid4

from .embeddings import EmbeddingEncoder, SentenceTransformerEncoder
from .fusion import FusionWeights, ReciprocalRankFusion
from .temporal_graph_store import TemporalNeo4jGraphStore
from .models import (
    EntityInput, FactInput, GraphHit, GraphMemoryInput, HybridRetrievalResult,
    Memory, MemoryType,
)
from .qdrant_store import QdrantMemoryStore
from .similarity import cosine_similarity
from .temporal import ensure_aware


class HybridWriteError(RuntimeError):
    """A dual-store write failed; the message describes compensation outcome."""


class HybridConsistencyError(RuntimeError):
    """Vector and graph stores may disagree after a partial delete/failure."""


class HybridMemoryEngine:
    """Coordinate Qdrant vector candidates and Neo4j relationship expansion."""

    def __init__(
        self,
        *,
        encoder: EmbeddingEncoder | None = None,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        vector_store: Any,
        graph_store: Any,
        vector_candidate_limit: int = 50,
        graph_candidate_limit: int = 50,
        max_graph_hops: int = 2,
        rrf_k: int = 60,
        fusion_weights: FusionWeights | None = None,
        half_life_days: float = 30.0,
    ) -> None:
        if vector_candidate_limit < 1 or graph_candidate_limit < 1:
            raise ValueError("Candidate limits must be positive.")
        if not 1 <= max_graph_hops <= 3:
            raise ValueError("max_graph_hops must be between 1 and 3.")
        self.encoder = encoder or SentenceTransformerEncoder(model_name)
        self.vector_store = vector_store
        self.graph_store = graph_store
        self.vector_candidate_limit = vector_candidate_limit
        self.graph_candidate_limit = graph_candidate_limit
        self.max_graph_hops = max_graph_hops
        self.fusion = ReciprocalRankFusion(
            rrf_k=rrf_k,
            weights=fusion_weights,
            half_life_days=half_life_days,
        )

    @classmethod
    def from_env(cls, *, encoder: EmbeddingEncoder | None = None, **kwargs: Any) -> "HybridMemoryEngine":
        """Build remote Qdrant + Neo4j adapters using the current environment."""
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except ImportError:
            pass
        qdrant_url = os.getenv("QDRANT_URL", "http://localhost:6333")
        qdrant_key = os.getenv("QDRANT_API_KEY") or None
        collection = os.getenv("QDRANT_COLLECTION", "hybrid_memories")
        qdrant_store = QdrantMemoryStore.from_url(
            qdrant_url, collection_name=collection, api_key=qdrant_key
        )
        try:
            from neo4j import GraphDatabase
        except ImportError as exc:
            qdrant_store.close()
            raise RuntimeError("Install the Neo4j driver: pip install neo4j") from exc
        uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
        username = os.getenv("NEO4J_USERNAME", "neo4j")
        password = os.getenv("NEO4J_PASSWORD")
        database = os.getenv("NEO4J_DATABASE", "neo4j")
        if not password:
            qdrant_store.close()
            raise RuntimeError("Set NEO4J_PASSWORD in your environment or .env file.")
        try:
            driver = GraphDatabase.driver(uri, auth=(username, password))
            graph_store = TemporalNeo4jGraphStore(driver, database=database)
            model_name = kwargs.pop(
                "model_name",
                os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
            )
            return cls(
                encoder=encoder,
                model_name=model_name,
                vector_store=qdrant_store,
                graph_store=graph_store,
                **kwargs,
            )
        except Exception:
            qdrant_store.close()
            raise

    def initialize(self) -> None:
        """Create Neo4j constraints/indexes; Qdrant collection is dimensioned on first write/search."""
        self.graph_store.ensure_schema()

    def verify_connections(self) -> None:
        """Verify both backends when their adapters expose connectivity checks."""
        qdrant_client = getattr(self.vector_store, "client", None)
        if qdrant_client is not None and hasattr(qdrant_client, "get_collections"):
            qdrant_client.get_collections()
        driver = getattr(self.graph_store, "driver", None)
        if driver is not None and hasattr(driver, "verify_connectivity"):
            driver.verify_connectivity()

    def remember(
        self,
        *,
        user_id: str,
        content: str,
        memory_type: MemoryType = MemoryType.SEMANTIC,
        importance: float = 0.5,
        entities: Sequence[EntityInput] = (),
        facts: Sequence[FactInput] = (),
        now: datetime | None = None,
    ) -> Memory:
        user_id = user_id.strip()
        content = " ".join(content.split())
        if not user_id:
            raise ValueError("user_id cannot be empty")
        if not content:
            raise ValueError("content cannot be empty")
        if not 0.0 <= importance <= 1.0:
            raise ValueError("importance must be between 0 and 1")
        timestamp = now or datetime.now(timezone.utc)
        if timestamp.tzinfo is None:
            raise ValueError("now must be timezone-aware")
        encoded = self.encoder.encode([content])
        if len(encoded) != 1 or not encoded[0]:
            raise ValueError("Encoder must return one non-empty vector per memory")
        memory = Memory(
            id=str(uuid4()),
            user_id=user_id,
            content=content,
            memory_type=memory_type,
            importance=importance,
            created_at=timestamp,
            updated_at=timestamp,
            embedding=tuple(float(value) for value in encoded[0]),
        )
        graph_memory = GraphMemoryInput.create(
            memory_id=memory.id,
            user_id=user_id,
            content=content,
            memory_type=memory_type,
            importance=importance,
            entities=entities,
            facts=facts,
            now=timestamp,
        )

        # These are two independent databases; there is no shared ACID transaction.
        # Write Qdrant first, then use a compensating delete if Neo4j rejects the write.
        self.vector_store.add(memory)
        try:
            self.graph_store.upsert_memory(graph_memory)
        except Exception as graph_error:
            try:
                rolled_back = self.vector_store.delete(memory.id)
                if not rolled_back:
                    raise RuntimeError("Qdrant delete returned False during compensation")
            except Exception as rollback_error:
                raise HybridWriteError(
                    f"Neo4j write failed ({graph_error}); Qdrant compensation also failed "
                    f"({rollback_error}). Reconcile memory_id={memory.id}."
                ) from graph_error
            raise HybridWriteError(
                f"Neo4j write failed; Qdrant write was compensated. Original error: {graph_error}"
            ) from graph_error
        return memory

    def retrieve(
        self,
        *,
        user_id: str,
        query: str,
        query_entities: Sequence[EntityInput] = (),
        top_k: int = 5,
        vector_candidate_limit: int | None = None,
        graph_candidate_limit: int | None = None,
        max_graph_hops: int | None = None,
        now: datetime | None = None,
        as_of: datetime | None = None,
        known_at: datetime | None = None,
    ) -> list[HybridRetrievalResult]:
        user_id = user_id.strip()
        query = " ".join(query.split())
        if not user_id:
            raise ValueError("user_id cannot be empty")
        if not query:
            raise ValueError("query cannot be empty")
        if top_k <= 0:
            return []
        vector_limit = self.vector_candidate_limit if vector_candidate_limit is None else vector_candidate_limit
        graph_limit = self.graph_candidate_limit if graph_candidate_limit is None else graph_candidate_limit
        hops = self.max_graph_hops if max_graph_hops is None else max_graph_hops
        if vector_limit < 1 or graph_limit < 1:
            raise ValueError("Candidate limits must be positive")
        if not 1 <= hops <= 3:
            raise ValueError("max_graph_hops must be between 1 and 3")

        # Bitemporal query semantics:
        # as_of = when the fact was true in the modeled world;
        # known_at = what the system had recorded by that time.
        query_now = now or datetime.now(timezone.utc)
        valid_at = ensure_aware(as_of or query_now, "as_of")
        recorded_at = ensure_aware(known_at or query_now, "known_at")

        query_vectors = self.encoder.encode([query])
        if len(query_vectors) != 1 or not query_vectors[0]:
            raise ValueError("Encoder must return one non-empty vector per query")
        query_vector = tuple(float(value) for value in query_vectors[0])
        raw_vector_hits = self.vector_store.search(user_id, query_vector, limit=vector_limit)
        # Defense in depth: don't trust a repository adapter to have applied
        # tenant filtering correctly. The authenticated user scope is checked again.
        vector_hits = [hit for hit in raw_vector_hits if hit.memory.user_id == user_id]
        # A vector may be semantically close but only support a fact that was no
        # longer valid at the requested valid-time / knowledge-time snapshot.
        status_reader = getattr(self.graph_store, "temporal_status", None)
        if callable(status_reader) and vector_hits:
            statuses = status_reader(
                user_id=user_id,
                memory_ids=[hit.memory.id for hit in vector_hits],
                valid_at=valid_at,
                known_at=recorded_at,
            )
            vector_hits = [hit for hit in vector_hits if statuses.get(hit.memory.id) != "inactive"]
        vector_ranks = {hit.memory.id: rank for rank, hit in enumerate(vector_hits, start=1)}
        vector_similarities = {hit.memory.id: float(hit.similarity) for hit in vector_hits}

        raw_graph_hits: list[GraphHit] = []
        for entity in query_entities:
            raw_graph_hits.extend(self.graph_store.find_memories_for_entity(
                user_id=user_id, entity=entity, limit=graph_limit,
                valid_at=valid_at, known_at=recorded_at,
            ))
            raw_graph_hits.extend(self.graph_store.find_related_memories(
                user_id=user_id, entity=entity, max_hops=hops, limit=graph_limit,
                valid_at=valid_at, known_at=recorded_at,
            ))
        graph_hits = self._merge_graph_hits(raw_graph_hits)
        graph_hits = dict(
            (hit.memory_id, replace(hit, rank=rank))
            for rank, hit in enumerate(
                sorted(graph_hits.values(), key=lambda item: (item.graph_score, -item.hops), reverse=True),
                start=1,
            )
        )

        candidate_ids = list(dict.fromkeys([*vector_ranks.keys(), *graph_hits.keys()]))
        memories = {hit.memory.id: hit.memory for hit in vector_hits}
        missing_ids = [memory_id for memory_id in candidate_ids if memory_id not in memories]
        if missing_ids:
            for memory in self.vector_store.get_many(missing_ids):
                # Qdrant get_many is by ID, not tenant-filtered: re-check ownership.
                if memory.user_id == user_id:
                    memories[memory.id] = memory
        # Graph references without a matching Qdrant memory are orphans. Exclude them
        # rather than inventing missing vector metadata or crossing tenant boundaries.
        graph_hits = {key: value for key, value in graph_hits.items() if key in memories}
        vector_ranks = {key: value for key, value in vector_ranks.items() if key in memories}

        # Keep a cosine diagnostic for graph-only candidates. Their rank is not
        # promoted into the vector list: only Qdrant's returned hits count as vector rank.
        for memory_id in memories.keys() - vector_similarities.keys():
            memory_vector = memories[memory_id].embedding
            if memory_vector is not None:
                vector_similarities[memory_id] = cosine_similarity(query_vector, memory_vector)

        results = self.fusion.fuse(
            memories,
            vector_ranks,
            graph_hits,
            vector_similarities,
            top_k=top_k,
            now=now,
        )
        # Carry the temporal snapshot with each result so downstream context
        # builders and agents can see which world-time / knowledge-time was used.
        return [replace(item, valid_at=valid_at, known_at=recorded_at) for item in results]

    def forget(self, *, user_id: str, memory_id: str) -> bool:
        """Delete from both stores; enforce ownership and detect partial deletion."""
        existing = self.vector_store.get(memory_id)
        if existing is not None and existing.user_id != user_id:
            raise PermissionError("Memory does not belong to the requested user.")

        vector_deleted = False
        if existing is not None:
            vector_deleted = self.vector_store.delete(memory_id)
        try:
            graph_deleted = self.graph_store.delete_memory(user_id=user_id, memory_id=memory_id)
        except Exception as graph_error:
            # Compensate the first delete by restoring the canonical Qdrant record.
            if vector_deleted and existing is not None:
                try:
                    self.vector_store.add(existing)
                except Exception as rollback_error:
                    raise HybridConsistencyError(
                        f"Neo4j delete failed ({graph_error}) and Qdrant restoration failed "
                        f"({rollback_error}) for memory_id={memory_id}. Reconcile both stores."
                    ) from graph_error
            raise HybridConsistencyError(
                f"Neo4j delete failed; Qdrant deletion was compensated for memory_id={memory_id}: "
                f"{graph_error}"
            ) from graph_error

        if graph_deleted != vector_deleted:
            raise HybridConsistencyError(
                f"Stores disagreed while deleting memory_id={memory_id}: "
                f"graph_deleted={graph_deleted}, vector_deleted={vector_deleted}."
            )
        return graph_deleted and vector_deleted

    def build_context(
        self,
        results: Sequence[HybridRetrievalResult],
        *,
        max_chars: int = 6000,
        include_graph_evidence: bool = True,
    ) -> str:
        """Format retrieved evidence for an LLM prompt; this does not call an LLM."""
        if max_chars < 1:
            raise ValueError("max_chars must be positive")
        blocks: list[str] = []
        if results and results[0].valid_at is not None and results[0].known_at is not None:
            blocks.append(
                "[Temporal snapshot | "
                f"valid_at={results[0].valid_at.isoformat()} | "
                f"known_at={results[0].known_at.isoformat()}]"
            )
        for index, result in enumerate(results, start=1):
            header = (
                f"[Memory {index} | sources={'+'.join(result.sources) or 'none'} "
                f"| score={result.score:.3f} | type={result.memory.memory_type.value}]"
            )
            block = f"{header}\n{result.memory.content}"
            if include_graph_evidence and result.graph_evidence:
                evidence_lines = "\n".join(f"- {item.as_text()}" for item in result.graph_evidence)
                block += f"\nGraph evidence:\n{evidence_lines}"
            blocks.append(block)
        context = "\n\n".join(blocks)
        if len(context) <= max_chars:
            return context
        suffix = "\n[Context truncated to max_chars.]"
        if max_chars <= len(suffix):
            return suffix[:max_chars]
        return context[:max_chars - len(suffix)] + suffix

    @staticmethod
    def _merge_graph_hits(hits: Sequence[GraphHit]) -> dict[str, GraphHit]:
        grouped: dict[str, list[GraphHit]] = defaultdict(list)
        for hit in hits:
            grouped[hit.memory_id].append(hit)
        merged: dict[str, GraphHit] = {}
        for memory_id, items in grouped.items():
            best = max(items, key=lambda item: (item.graph_score, -item.hops))
            evidence_by_key = {
                (item.predicate, item.subject, item.object, item.valid_from, item.valid_to): item
                for hit in items for item in hit.evidence
            }
            merged[memory_id] = GraphHit(
                memory_id=memory_id,
                matched_entity=best.matched_entity,
                related_entity_type=best.related_entity_type,
                hops=best.hops,
                graph_score=best.graph_score,
                evidence=tuple(evidence_by_key.values()),
            )
        return merged

    def close(self) -> None:
        errors = []
        for store in (self.vector_store, self.graph_store):
            try:
                close = getattr(store, "close", None)
                if callable(close):
                    close()
            except Exception as exc:  # close both resources even if one fails
                errors.append(exc)
        if errors:
            raise RuntimeError(f"Failed to close {len(errors)} backend resource(s): {errors}")

    def __enter__(self) -> "HybridMemoryEngine":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
