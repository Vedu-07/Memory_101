"""Run a small persistent demo without downloading an embedding model."""

from minimemory import MemoryEngine, MemoryType


class DemoEncoder:
    """Deterministic stand-in for the model, so this example is fully offline."""

    def encode(self, texts):
        vectors = []
        for text in texts:
            lowered = text.lower()
            if "python" in lowered or "backend" in lowered:
                vectors.append((1.0, 0.0, 0.0))
            elif "redis" in lowered or "cache" in lowered:
                vectors.append((0.0, 1.0, 0.0))
            else:
                vectors.append((0.0, 0.0, 1.0))
        return vectors


def main() -> None:
    # Qdrant stores data under ./data/qdrant and preserves it after restart.
    engine = MemoryEngine(encoder=DemoEncoder())
    try:
        engine.remember(
            user_id="vedant",
            content="User prefers Python for backend development.",
            memory_type=MemoryType.SEMANTIC,
            importance=0.9,
        )
        engine.remember(
            user_id="vedant",
            content="A previous Redis cache had stale-data issues.",
            memory_type=MemoryType.EPISODIC,
            importance=0.95,
        )

        results = engine.retrieve(
            user_id="vedant",
            query="What language does the user use for backend work?",
            top_k=3,
        )
        for rank, result in enumerate(results, start=1):
            print(
                f"{rank}. {result.memory.content}\n"
                f"   similarity={result.similarity:.3f} "
                f"recency={result.recency:.3f} "
                f"importance={result.importance:.3f} "
                f"final={result.score:.3f}"
            )
    finally:
        engine.close()


if __name__ == "__main__":
    main()
