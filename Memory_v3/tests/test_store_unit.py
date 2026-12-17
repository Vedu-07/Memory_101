from minimemory_graph import EntityInput, FactInput, GraphMemory, MemoryType
from minimemory_graph import cypher
from minimemory_graph.store import Neo4jMemoryStore


class FakeResult:
    def __init__(self, record=None):
        self._record = record

    def single(self):
        return self._record

    def consume(self):
        return None


class FakeTransaction:
    def __init__(self):
        self.calls = []

    def run(self, query, **parameters):
        self.calls.append((query, parameters))
        if query == cypher.CREATE_MEMORY:
            return FakeResult({"memory_id": parameters["memory_id"]})
        return FakeResult()


class FakeSession:
    def __init__(self, tx):
        self.tx = tx

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def execute_write(self, callback, *args):
        return callback(self.tx, *args)


class FakeDriver:
    def __init__(self):
        self.tx = FakeTransaction()

    def session(self, database):
        assert database == "neo4j"
        return FakeSession(self.tx)


def test_add_memory_writes_memory_entities_and_facts_in_one_transaction():
    driver = FakeDriver()
    store = Neo4jMemoryStore(driver)
    memory = GraphMemory.create(
        user_id="u1",
        content="MiniMemory uses Neo4j.",
        memory_type=MemoryType.SEMANTIC,
        importance=0.8,
        entities=[EntityInput("MiniMemory", "project")],
        facts=[FactInput("MiniMemory", "USES", "Neo4j", subject_type="project", object_type="database")],
        memory_id="m-1",
    )

    result = store.add_memory(memory)

    assert result == {"memory_id": "m-1", "entities": 2, "facts": 1}
    assert [call[0] for call in driver.tx.calls] == [
        cypher.CREATE_MEMORY,
        cypher.UPSERT_ENTITIES,
        cypher.UPSERT_FACTS,
    ]


def test_all_user_content_is_parameterized_not_interpolated_into_cypher():
    malicious = "Neo4j') DETACH DELETE n //"
    driver = FakeDriver()
    store = Neo4jMemoryStore(driver)
    memory = GraphMemory.create(
        user_id="u1",
        content="A memory mentioning " + malicious,
        memory_type=MemoryType.SEMANTIC,
        importance=0.5,
        entities=[EntityInput(malicious)],
        memory_id="m-2",
    )

    store.add_memory(memory)

    for query, parameters in driver.tx.calls:
        assert malicious not in query
        assert malicious in repr(parameters)
