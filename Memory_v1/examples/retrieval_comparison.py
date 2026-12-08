"""Compare lexical overlap against embedding similarity on paraphrased text."""

from minimemory import MemoryEngine, MemoryType
from minimemory.similarity import jaccard_similarity


QUERY = "Which programming language does the user enjoy using for server-side work?"
MEMORIES = [
    ("python-pref", "User prefers Python for backend development.", 0.9),
    ("food", "User loves cooking Italian food.", 0.8),
    ("python-literal", "The user likes Python programming for backend services.", 0.8),
    ("travel", "User recently planned a trip to Kyoto.", 0.4),
]


def main() -> None:
    engine = MemoryEngine()
    for memory_id, content, importance in MEMORIES:
        engine.remember(
            user_id="demo-user",
            content=content,
            memory_type=MemoryType.SEMANTIC,
            importance=importance,
            memory_id=memory_id,
        )

    print("Lexical Jaccard scores (higher means more word overlap):")
    for memory_id, content, _ in MEMORIES:
        print(f"  {jaccard_similarity(QUERY, content):.3f}  {memory_id}: {content}")

    print("\nEmbedding-based memory ranking:")
    results = engine.retrieve("demo-user", QUERY, top_k=4)
    for result in results:
        print(
            f"  cosine={result.similarity:.3f}  final={result.score:.3f}  "
            f"{result.memory.id}: {result.memory.content}"
        )

    print(
        "\nObserve: embeddings can rank paraphrases by learned semantic patterns, "
        "while Jaccard only counts shared tokens. The exact scores depend on "
        "the chosen model and are not universal relevance probabilities."
    )


if __name__ == "__main__":
    main()
