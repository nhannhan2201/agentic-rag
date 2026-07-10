"""Script to ingest the dataset and build all indexes (Chroma, BM25, Neo4j Graph)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Add workspace root to python path
sys.path.insert(0, str(Path(__file__).parent))

from dotenv import load_dotenv
load_dotenv(override=True)

from configs import config
from src.ingestion.loader import load_documents, load_relationships
from src.ingestion.cleaner import clean_documents
from src.ingestion.chunker import chunk_documents
from src.indexing.qdrant_db import get_store, upsert_documents
from src.indexing.bm25_db import build_bm25_index
from src.indexing.neo4j_db import get_neo4j_store
from src.ingestion import progress as p

def main():
    parser = argparse.ArgumentParser(description="Ingest Vietnamese legal documents and build all indexes.")
    parser.add_argument("--sample", type=int, default=0, help="Number of documents to sample (0 = all)")
    parser.add_argument("--clear-neo4j", action="store_true", help="Clear Neo4j graph database before indexing")
    args = parser.parse_args()

    sample_size = args.sample if args.sample > 0 else None

    p.reset()
    try:
        # Step 1: Load documents & relationships
        print("--- Step 1: Loading Documents & Relationships ---")
        p.step_start("load", total=sample_size or 0)
        docs = load_documents(config, sample_size=sample_size)
        rels = load_relationships(config, doc_ids={d.metadata["doc_id"] for d in docs} if sample_size else None)
        p.step_done("load", count=len(docs), message=f"Loaded {len(docs)} docs, {len(rels)} relationships")

        # Step 2: Clean HTML & normalize text
        print("\n--- Step 2: Cleaning Documents ---")
        p.step_start("clean", total=len(docs))
        cleaned_docs = clean_documents(docs, workers=config.chunking.clean_workers)
        p.step_done("clean", count=len(cleaned_docs))

        # Step 3: Chunk documents
        print("\n--- Step 3: Chunking Documents ---")
        p.step_start("chunk", total=len(cleaned_docs))
        chunks = chunk_documents(cleaned_docs)
        p.step_done("chunk", count=len(chunks))

        # Step 4: Index into Qdrant
        print("\n--- Step 4: Indexing Vectors to Qdrant ---")
        p.step_start("qdrant", total=len(chunks))
        store = get_store()
        
        def _on_segment(offset):
            p.step_update("qdrant", count=offset, total=len(chunks))
            
        upsert_documents(store, chunks, segment_size=5000, on_segment=_on_segment)
        p.step_done("qdrant", count=len(chunks))

        # Step 5: Index into BM25
        print("\n--- Step 5: Indexing Term Frequencies to BM25 ---")
        p.step_start("bm25", total=len(chunks))
        build_bm25_index(chunks, save_path=config.paths.bm25_index)
        p.step_done("bm25", count=len(chunks))

        # Step 6: Index into Neo4j
        print("\n--- Step 6: Indexing Relationships to Neo4j ---")
        p.step_start("graph", total=len(docs))
        neo4j_store = get_neo4j_store()
        if args.clear_neo4j:
            neo4j_store.clear_database()
        
        # Format document data for node creation
        doc_nodes = [{"id": d.metadata["doc_id"], "title": d.metadata["title"], "doc_type": d.metadata["doc_type"], "authority": d.metadata["authority"]} for d in docs]
        neo4j_store.upsert_document_nodes(doc_nodes)
        neo4j_store.add_relationships(rels)
        neo4j_store.close()
        p.step_done("graph", count=len(docs))

        p.pipeline_done()
        print("\nIngestion completed successfully.")
    except Exception as e:
        p.pipeline_error(str(e))
        print(f"\nIngestion failed with error: {e}")
        raise e

if __name__ == "__main__":
    main()
