// Run these statements in Neo4j Browser at http://localhost:7474

// 1. See the graph neighborhood for the demo user.
MATCH (u:User {user_id: "hybrid-demo-user"})-[:OWNS]->(m:Memory)
OPTIONAL MATCH (m)-[:MENTIONS]->(e:Entity)
OPTIONAL MATCH (m)-[:EVIDENCE_FOR]->(f:Fact)
RETURN u, m, e, f
LIMIT 100;

// 2. See subject-predicate-object fact patterns.
MATCH (s:Entity)-[:PARTICIPATES_IN {role: "subject"}]->(f:Fact)
      <-[:PARTICIPATES_IN {role: "object"}]-(o:Entity)
RETURN s.name AS subject, f.predicate AS predicate,
       o.name AS object, f.confidence AS confidence
LIMIT 100;

// 3. Find source memories that support facts about Qdrant.
MATCH (u:User {user_id: "hybrid-demo-user"})-[:OWNS]->(m:Memory)-[:EVIDENCE_FOR]->(f:Fact)
MATCH (e:Entity)-[:PARTICIPATES_IN]-(f)
WHERE toLower(e.name) = "qdrant"
RETURN m.memory_id, m.content, f.predicate, f.confidence;
