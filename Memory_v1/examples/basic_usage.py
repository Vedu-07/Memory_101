from minimemory import MemoryEngine, MemoryType


def main() -> None:
    engine = MemoryEngine()

    engine.remember(
        user_id="vedant",
        content="User prefers Python for backend development.",
        memory_type=MemoryType.SEMANTIC,
        importance=0.9,
    )
    engine.remember(
        user_id="vedant",
        content="A previous Redis cache had stale data because invalidation was incorrect.",
        memory_type=MemoryType.EPISODIC,
        importance=0.95,
    )
    engine.remember(
        user_id="another-user",
        content="User prefers Java for backend development.",
        memory_type=MemoryType.SEMANTIC,
        importance=0.9,
    )

    query = "What programming language do I like for server-side work?"
    results = engine.retrieve("vedant", query, top_k=5, min_similarity=0.2)

    print(f"Query: {query}\n")
    for rank, result in enumerate(results, start=1):
        print(
            f"{rank}. {result.memory.content}\n"
            f"   cosine={result.similarity:.3f} | recency={result.recency:.3f} | "
            f"importance={result.importance:.2f} | final={result.score:.3f}\n"
        )


if __name__ == "__main__":
    main()
