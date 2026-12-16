"""Integration tests against Qdrant's embedded local mode."""

from datetime import datetime, timezone

import pytest

qdrant = pytest.importorskip("qdrant_client", reason="install qdrant-client to run Qdrant integration tests")

from minimemory import MemoryEngine, MemoryType
from minimemory.qdrant_store import QdrantMemoryStore


class TinyEncoder:
    def encode(self, texts):
        return [(1.0, 0.0, 0.0) if "python" in text.lower() else (0.0, 1.0, 0.0) for text in texts]


def test_qdrant_search_and_tenant_filter():
    client = qdrant.QdrantClient(":memory:")
    store = QdrantMemoryStore(client, collection_name="tenant_test")
    engine = MemoryEngine(encoder=TinyEncoder(), store=store)
    engine.remember("tenant-a", "Python backend", MemoryType.SEMANTIC, 0.9)
    engine.remember("tenant-b", "Python backend", MemoryType.SEMANTIC, 0.9)
    results = engine.retrieve("tenant-a", "python service")
    assert len(results) == 1
    assert results[0].memory.user_id == "tenant-a"
    engine.close()


def test_qdrant_upsert_update_delete_and_count():
    client = qdrant.QdrantClient(":memory:")
    store = QdrantMemoryStore(client, collection_name="crud_test")
    engine = MemoryEngine(encoder=TinyEncoder(), store=store)
    now = datetime.now(timezone.utc)
    memory = engine.remember("tenant-a", "Python memory", MemoryType.SEMANTIC, 0.7, memory_id="arbitrary-id", now=now)
    assert engine.store.count() == 1
    updated = engine.update(memory.id, content="Python service memory", importance=0.95)
    assert updated is not None and updated.importance == pytest.approx(0.95)
    assert engine.store.get("arbitrary-id").content == "Python service memory"
    assert engine.delete("arbitrary-id") is True
    assert engine.store.count() == 0
    engine.close()


def test_qdrant_persistent_path_survives_client_reopen(tmp_path):
    db_path = str(tmp_path / "qdrant-db")
    store = QdrantMemoryStore.from_path(db_path, collection_name="persistence_test")
    engine = MemoryEngine(encoder=TinyEncoder(), store=store)
    engine.remember("tenant-a", "Python persists", MemoryType.SEMANTIC, 0.8)
    engine.close()

    reopened = QdrantMemoryStore.from_path(db_path, collection_name="persistence_test")
    assert reopened.count() == 1
    assert reopened.for_user("tenant-a")[0].content == "Python persists"
    reopened.close()
