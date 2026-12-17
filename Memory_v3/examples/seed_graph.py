"""Load a tiny graph and compare direct vs relationship-based retrieval."""

import os

from dotenv import load_dotenv

from minimemory_graph import EntityInput, FactInput, GraphMemoryEngine, MemoryType


def main() -> None:
    load_dotenv()
    with GraphMemoryEngine(
        uri=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
        username=os.getenv("NEO4J_USERNAME", "neo4j"),
        password=os.getenv("NEO4J_PASSWORD", "please-change-this-password"),
        database=os.getenv("NEO4J_DATABASE", "neo4j"),
    ) as engine:
        engine.verify_connection()
        engine.initialize()

        first = engine.remember(
            user_id="vedant-demo",
            content="MiniMemory uses Qdrant for semantic candidate retrieval.",
            memory_type=MemoryType.SEMANTIC,
            importance=0.95,
            entities=[
                EntityInput("MiniMemory", "project"),
                EntityInput("Qdrant", "database"),
            ],
            facts=[FactInput("MiniMemory", "USES", "Qdrant", subject_type="project", object_type="database", confidence=0.99)],
        )
        second = engine.remember(
            user_id="vedant-demo",
            content="The retrieval service queries Qdrant and reranks candidates using recency and importance.",
            memory_type=MemoryType.PROCEDURAL,
            importance=0.90,
            entities=[
                EntityInput("Retrieval Service", "component"),
                EntityInput("Qdrant", "database"),
                EntityInput("Recency Ranking", "technique"),
            ],
            facts=[
                FactInput("Retrieval Service", "QUERIES", "Qdrant", subject_type="component", object_type="database", confidence=0.98),
                FactInput("Retrieval Service", "USES", "Recency Ranking", subject_type="component", object_type="technique", confidence=0.95),
            ],
        )

        print("Created:", first, second)
        print("\nDirect memories about Qdrant:")
        for item in engine.retrieve_about(
            user_id="vedant-demo", entity="Qdrant", entity_type="database"
        ):
            print("-", item["content"])

        print("\nMemories connected to MiniMemory through graph relationships:")
        for item in engine.retrieve_related(
            user_id="vedant-demo",
            entity="MiniMemory",
            entity_type="project",
            max_hops=2,
        ):
            print(
                f"- {item['content']} | related={item['related_entity']} "
                f"| hops={item['hops']}"
            )


if __name__ == "__main__":
    main()
