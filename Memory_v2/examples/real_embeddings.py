"""Real local embedding model demo (first run downloads model weights)."""

import os

from minimemory import MemoryEngine, MemoryType


def main() -> None:
    engine = MemoryEngine(
        qdrant_path=os.getenv("QDRANT_PATH", "data/qdrant"),
        qdrant_url=os.getenv("QDRANT_URL") or None,
        qdrant_api_key=os.getenv("QDRANT_API_KEY") or None,
    )
    try:
        engine.remember(
            "demo-user",
            "User prefers Python for building backend APIs.",
            MemoryType.SEMANTIC,
            importance=0.9,
        )
        results = engine.retrieve(
            "demo-user",
            "Which language should I use for server-side API development?",
            top_k=5,
            min_similarity=0.2,
        )
        for hit in results:
            print(f"{hit.score:.3f} | {hit.memory.content}")
    finally:
        engine.close()


if __name__ == "__main__":
    main()
