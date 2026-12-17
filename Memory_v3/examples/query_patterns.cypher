// Open Neo4j Browser at http://localhost:7474 and run these one by one.

// 1. Count each kind of node.
MATCH (n)
RETURN labels(n) AS labels, count(*) AS count
ORDER BY count DESC;

// 2. Visualize the demo user's graph.
MATCH (u:User {user_id: 'vedant-demo'})-[:OWNS]->(m:Memory)
OPTIONAL MATCH (m)-[:MENTIONS]->(e:Entity)
OPTIONAL MATCH (m)-[:EVIDENCE_FOR]->(f:Fact)
OPTIONAL MATCH (s:Entity)-[:PARTICIPATES_IN {role: 'subject'}]->(f)<-[:PARTICIPATES_IN {role: 'object'}]-(o:Entity)
RETURN u, m, e, f, s, o;

// 3. Find the memories that directly mention Qdrant for this user.
MATCH (:User {user_id: 'vedant-demo'})-[:OWNS]->(m:Memory)-[:MENTIONS]->(e:Entity)
WHERE e.normalized_name = 'qdrant'
RETURN m.content, e.name, m.importance
ORDER BY m.updated_at DESC;

// 4. Inspect facts and their evidence.
MATCH (s:Entity)-[:PARTICIPATES_IN {role: 'subject'}]->(f:Fact)<-[:PARTICIPATES_IN {role: 'object'}]-(o:Entity)
MATCH (m:Memory)-[:EVIDENCE_FOR]->(f)
RETURN s.name, f.predicate, o.name, m.content, f.confidence;
