
from memoryenginev2 import MemoryEngine, MemoryType

# Create memory engine
engine = MemoryEngine()

# 1. Remember some information
m1 = engine.remember(
    user_id="user_1",
    content="I am learning Python programming",
    memory_type=MemoryType.SEMANTIC,
    importance=0.9,
)

m2 = engine.remember(
    user_id="user_1",
    content="I am building a REST API using FastAPI",
    memory_type=MemoryType.PROCEDURAL,
    importance=0.8,
)

m3 = engine.remember(
    user_id="user_2",
    content="I am learning Java programming",
    memory_type=MemoryType.SEMANTIC,
    importance=0.7,
)

print("MEMORIES SAVED:")
print(len(engine.store.all()))


# 2. Retrieve information
results = engine.retrieve(
    user_id="user_1",
    query="Python programming",
    top_k=5,
)

print("\nRETRIEVAL RESULTS:")

for result in results:

    print("\nContent:", result.memory.content)
    print("Similarity:", round(result.similarity, 3))
    print("Recency:", round(result.recency, 3))
    print("Importance:", result.importance)
    print("Final score:", round(result.score, 3))


# 3. Update memory
updated = engine.update(
    user_id="user_1",
    memory_id=m1.id,
    content="I am learning advanced Python programming",
    importance=1.0,
)

print("\nUPDATED:")
print(updated.content)


# 4. Forget memory
forgotten = engine.forget(
    user_id="user_1",
    memory_id=m2.id,
)

print("\nFORGOTTEN:", forgotten)


# 5. Consolidate duplicates
engine.remember(
    user_id="user_1",
    content="I love learning Python",
    memory_type=MemoryType.SEMANTIC,
    importance=0.7,
)

engine.remember(
    user_id="user_1",
    content="  I love learning Python  ",
    memory_type=MemoryType.SEMANTIC,
    importance=0.9,
)

merged = engine.consolidate("user_1")

print("\nDUPLICATES REMOVED:", merged)


# 6. Delete
deleted = engine.delete(m3.id)

print("\nDELETED:", deleted)

print("\nFINAL MEMORY COUNT:", len(engine.store.all()))
