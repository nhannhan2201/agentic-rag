"""Database loader for the Neo4j Graph Database."""
from __future__ import annotations

from neo4j import GraphDatabase
from configs import config

class Neo4jGraphStore:
    def __init__(self):
        self.driver = GraphDatabase.driver(
            config.neo4j.uri,
            auth=(config.neo4j.user, config.neo4j.password)
        )
        self.init_constraints()

    def close(self):
        self.driver.close()

    def init_constraints(self):
        """Create constraint to ensure doc_id is unique."""
        with self.driver.session() as session:
            session.run("CREATE CONSTRAINT doc_id_unique IF NOT EXISTS FOR (d:Document) REQUIRE d.id IS UNIQUE")

    def clear_database(self):
        """Delete all nodes and relationships in the database."""
        with self.driver.session() as session:
            session.run("MATCH (n) DETACH DELETE n")
            print("[neo4j] Cleared all nodes and relationships.")

    def upsert_document_nodes(self, documents: list[dict]):
        """
        Upsert document nodes into the database.
        Args:
            documents: List of dicts representing documents (containing id and title).
        """
        query = (
            "UNWIND $docs AS doc "
            "MERGE (d:Document {id: doc.id}) "
            "SET d.title = doc.title, d.doc_type = doc.doc_type, d.authority = doc.authority"
        )
        # Prepare parameters
        docs_params = []
        for doc in documents:
            docs_params.append({
                "id": str(doc.get("id")),
                "title": str(doc.get("title", "")),
                "doc_type": str(doc.get("doc_type", "")),
                "authority": str(doc.get("authority", ""))
            })

        with self.driver.session() as session:
            session.run(query, docs=docs_params)
            print(f"[neo4j] Upserted {len(documents)} Document nodes.")

    def add_relationships(self, relationships: list[dict]):
        """
        Add directed relationships between documents.
        Args:
            relationships: List of relationship rows from dataset.
        """
        # Whitelist relationship types for security (Cypher parameters don't support dynamic relationship labels)
        rel_map = {
            "amended_by": "AMENDED_BY",
            "references": "REFERENCES",
            "replaces": "REPLACES",
            "văn bản căn cứ": "REFERENCES",
            "văn bản dẫn chiếu": "REFERENCES",
            "văn bản sửa đổi": "AMENDED_BY",
            "văn bản được sửa đổi": "AMENDED_BY",
            "văn bản bổ sung": "AMENDED_BY",
            "văn bản được bổ sung": "AMENDED_BY",
            "văn bản hết hiệu lực": "REPLACES",
            "văn bản quy định hết hiệu lực": "REPLACES"
        }

        # Group relationships by validated uppercase types
        grouped_rels = {}
        for r in relationships:
            src = str(r.get("doc_id", ""))
            dst = str(r.get("other_doc_id", ""))
            raw_rel = str(r.get("relationship", "")).lower()
            
            if not src or not dst:
                continue

            rel_type = rel_map.get(raw_rel, "REFERENCES")
            if rel_type not in grouped_rels:
                grouped_rels[rel_type] = []
            
            grouped_rels[rel_type].append({"src": src, "dst": dst})

        # Run query per relationship type
        with self.driver.session() as session:
            for rel_type, pairs in grouped_rels.items():
                query = (
                    f"UNWIND $pairs AS pair "
                    f"MERGE (a:Document {{id: pair.src}}) "
                    f"MERGE (b:Document {{id: pair.dst}}) "
                    f"MERGE (a)-[r:{rel_type}]->(b)"
                )
                session.run(query, pairs=pairs)
                print(f"[neo4j] Created {len(pairs)} relationships of type {rel_type}.")


def get_neo4j_store() -> Neo4jGraphStore:
    return Neo4jGraphStore()
