from __future__ import annotations

from dotenv import load_dotenv

from minimemory_temporal import EntityInput, FactInput, HybridMemoryEngine, MemoryType


load_dotenv()


def main() -> None:
    with HybridMemoryEngine.from_env(vector_candidate_limit=20, graph_candidate_limit=20) as engine:
        engine.verify_connections()
        engine.initialize()

        # The entities and facts are intentionally supplied by hand in v4.
        # Automated extraction/entity resolution is a later learning milestone.
        memories = [
            {
                "content": "Project Atlas uses Qdrant for semantic vector candidate retrieval.",
                "entities": [
                    EntityInput("Project Atlas", "project"),
                    EntityInput("Qdrant", "database"),
                ],
                "facts": [
                    FactInput("Project Atlas", "USES", "Qdrant", "project", "database", 0.99),
                ],
            },
            {
                "content": "Qdrant returns semantic candidates to the Memory Orchestrator.",
                "entities": [
                    EntityInput("Qdrant", "database"),
                    EntityInput("Memory Orchestrator", "component"),
                ],
                "facts": [
                    FactInput("Qdrant", "RETURNS_CANDIDATES_TO", "Memory Orchestrator", "database", "component", 0.95),
                ],
            },
            {
                "content": "The Memory Orchestrator combines vector candidates with graph evidence from Neo4j.",
                "entities": [
                    EntityInput("Memory Orchestrator", "component"),
                    EntityInput("Neo4j", "database"),
                ],
                "facts": [
                    FactInput("Memory Orchestrator", "USES", "Neo4j", "component", "database", 0.98),
                ],
            },
        ]

        user_id = "hybrid-demo-user"
        for item in memories:
            created = engine.remember(
                user_id=user_id,
                content=item["content"],
                memory_type=MemoryType.SEMANTIC,
                importance=0.9,
                entities=item["entities"],
                facts=item["facts"],
            )
            print(f"Stored {created.id}: {created.content}")

        results = engine.retrieve(
            user_id=user_id,
            query="Which components are involved in Project Atlas memory retrieval?",
            query_entities=[EntityInput("Project Atlas", "project")],
            top_k=5,
            max_graph_hops=2,
        )

        print("\n--- Hybrid retrieval results ---")
        for position, result in enumerate(results, start=1):
            print(
                f"{position}. score={result.score:.4f} "
                f"sources={'+'.join(result.sources)} "
                f"vector_rank={result.vector_rank} graph_rank={result.graph_rank} "
                f"hops={result.graph_hops}"
            )
            print(f"   {result.memory.content}")
            for evidence in result.graph_evidence:
                print(f"   evidence: {evidence.as_text()}")

        print("\n--- Context prepared for a future LLM call ---")
        print(engine.build_context(results, max_chars=4000))


if __name__ == "__main__":
    main()
