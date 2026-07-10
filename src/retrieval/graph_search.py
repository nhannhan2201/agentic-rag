"""Multi-hop legal retrieval querying the Neo4j Graph Database with Cypher."""
from __future__ import annotations

from neo4j import GraphDatabase
from langchain_qdrant import Qdrant
from langchain_core.documents import Document
from src.retrieval.search import dense_search
from configs import config

class Neo4jGraphSearch:
    def __init__(self):
        self.driver = GraphDatabase.driver(
            config.neo4j.uri,
            auth=(config.neo4j.user, config.neo4j.password)
        )

    def close(self):
        self.driver.close()

    def get_connected_documents(self, seed_ids: list[str], max_hops: int = 2) -> list[str]:
        """
        Query Neo4j using Cypher to find related document IDs in a 1-to-2 hop range.
        """
        if not seed_ids:
            return []
            
        query = (
            f"MATCH (seed:Document) WHERE seed.id IN $seed_ids "
            f"MATCH (seed)-[:AMENDED_BY|REFERENCES|REPLACES*1..{max_hops}]-(connected:Document) "
            f"RETURN DISTINCT connected.id AS doc_id"
        )
        
        connected_ids = []
        with self.driver.session() as session:
            result = session.run(query, seed_ids=seed_ids)
            for record in result:
                connected_ids.append(record["doc_id"])
                
        return connected_ids


def graph_search(
    store: Qdrant,
    graph_search_client: Neo4jGraphSearch,
    query: str,
    k: int = 5,
    initial_k: int = 3,
    max_hops: int = 2,
    trace: list | None = None,
) -> list[Document]:
    """
    1. Dense-retrieve seed documents.
    2. Query Neo4j to traverse links and find related document IDs.
    3. Retrieve relevant chunks for those connected documents.
    4. Return top-k merged documents.
    """
    # Step 1: Find seed documents
    seed_docs = dense_search(store, query, k=initial_k)
    seed_ids = list({d.metadata.get("doc_id", "") for d in seed_docs if d.metadata.get("doc_id")})

    if trace is not None:
        trace.append({
            "icon": "🔍", 
            "label": "Dense seed search", 
            "detail": f"Found {len(seed_docs)} seed chunks belonging to doc IDs: {', '.join(seed_ids[:3])}" + ("..." if len(seed_ids) > 3 else "")
        })

    # Step 2: Query Neo4j for connected document IDs
    connected_ids = graph_search_client.get_connected_documents(seed_ids, max_hops=max_hops)
    
    # Exclude seeds from new found IDs to only fetch new document chunks
    new_ids = list(set(connected_ids) - set(seed_ids))

    if trace is not None:
        if new_ids:
            trace.append({
                "icon": "🕸️", 
                "label": "Neo4j traversal", 
                "detail": f"Discovered {len(new_ids)} related document IDs via Cypher query"
            })
        else:
            trace.append({
                "icon": "🕸️", 
                "label": "Neo4j traversal", 
                "detail": "No new related documents found on the graph"
            })

    # Step 3: Fetch chunks for these new documents from Qdrant
    all_docs = list(seed_docs)
    if new_ids:
        from qdrant_client.http import models
        qdrant_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="metadata.doc_id",
                    match=models.MatchAny(any=new_ids)
                )
            ]
        )
        extra_docs = dense_search(store, query, k=k * 2, metadata_filter=qdrant_filter)
        all_docs.extend(extra_docs)

    # Step 4: Deduplicate and return top-k
    seen = set()
    deduped = []
    for doc in all_docs:
        key = f"{doc.metadata.get('doc_id', '')}_{doc.metadata.get('chunk_index', 0)}"
        if key not in seen:
            seen.add(key)
            deduped.append(doc)

    result = deduped[:k]

    if trace is not None:
        trace.append({
            "icon": "📄", 
            "label": "Graph search result", 
            "detail": f"Merged seeds and expanded documents into top {len(result)} chunks"
        })

    return result
