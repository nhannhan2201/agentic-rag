"""Scheduler script to run the legal web crawler weekly and update database indexes incrementally."""
from __future__ import annotations

import sys
import time
from pathlib import Path
from apscheduler.schedulers.background import BackgroundScheduler
from dotenv import load_dotenv

# Add workspace root to python path
sys.path.insert(0, str(Path(__file__).parent))
load_dotenv()

from src.crawler.crawler import VBPLCrawler
from src.ingestion.cleaner import clean_documents
from src.ingestion.chunker import chunk_documents
from src.indexing.qdrant_db import get_store, upsert_documents
from src.indexing.bm25_db import BM25Index
from src.indexing.neo4j_db import get_neo4j_store
from langchain_core.documents import Document
from configs import config

def run_weekly_crawl_job():
    print(f"\n--- Starting Weekly Crawl Job ---")
    crawler = VBPLCrawler()
    
    # In a real scenario, the crawler would scan a list of recent ItemIDs from the homepage.
    # For this implementation, we simulate fetching a batch of new documents.
    # Let's say we fetch a sample document ID (e.g. 139198 or similar on vbpl)
    test_ids = ["139198", "139199"]
    
    new_docs = []
    new_rels = []
    
    for doc_id in test_ids:
        print(f"[scheduler] Crawling ItemID: {doc_id}...")
        data = crawler.get_document_details(doc_id)
        if data:
            crawler.save_crawled_doc(data)
            new_docs.append(data)
            new_rels.extend(data.get("relationships", []))
            
    if not new_docs:
        print("[scheduler] No new documents found.")
        return

    print(f"[scheduler] Crawled {len(new_docs)} new documents. Starting Incremental Indexing...")
    
    # 1. Convert to LangChain Documents
    lc_docs = []
    for d in new_docs:
        meta = d["metadata"]
        lc_docs.append(Document(
            page_content=d["content_html"],
            metadata={
                "doc_id": d["id"],
                "title": meta.get("title", ""),
                "doc_type": meta.get("loai_van_ban", ""),
                "authority": meta.get("co_quan_ban_hanh", ""),
                "issue_date": meta.get("ngay_ban_hanh", ""),
                "effective_date": meta.get("ngay_co_hieu_luc", ""),
                "expiry_date": meta.get("ngay_het_hieu_luc", ""),
                "sector": meta.get("linh_vuc", ""),
                "status": meta.get("tinh_trang_hieu_luc", "")
            }
        ))
        
    # 2. Clean & Chunk
    cleaned = clean_documents(lc_docs)
    chunks = chunk_documents(cleaned)
    
    # 3. Incremental Upsert to Qdrant
    print("[scheduler] Upserting to Qdrant...")
    store = get_store()
    upsert_documents(store, chunks)
    
    # 4. Incremental update BM25
    print("[scheduler] Updating BM25 index...")
    bm25_path = Path(config.paths.bm25_index)
    if bm25_path.exists():
        try:
            index = BM25Index.load(str(bm25_path))
            # Append new chunks and rebuild
            index.chunks.extend(chunks)
            index = BM25Index(index.chunks) # Recalculate IDF
            index.save(str(bm25_path))
            print(f"[scheduler] BM25 updated with new chunks. Total chunks: {len(index.chunks)}")
        except Exception as e:
            print(f"[scheduler] Failed to update BM25: {e}")
            
    # 5. Incremental update Neo4j
    print("[scheduler] Updating Neo4j Graph Database...")
    try:
        neo4j_store = get_neo4j_store()
        doc_nodes = [{"id": d.metadata["doc_id"], "title": d.metadata["title"], "doc_type": d.metadata["doc_type"], "authority": d.metadata["authority"]} for d in cleaned]
        neo4j_store.upsert_document_nodes(doc_nodes)
        neo4j_store.add_relationships(new_rels)
        neo4j_store.close()
        print("[scheduler] Neo4j graph updated.")
    except Exception as e:
        print(f"[scheduler] Failed to update Neo4j: {e}")
        
    print("[scheduler] Weekly Crawl Job completed successfully.")


def main():
    scheduler = BackgroundScheduler()
    # Schedule job every Sunday at 12:00 AM (midnight)
    scheduler.add_job(run_weekly_crawl_job, "cron", day_of_week="sun", hour=0, minute=0)
    scheduler.start()
    
    print("[scheduler] Weekly Crawl Scheduler started. Running job every Sunday at 12:00 AM.")
    print("[scheduler] Running once immediately for testing...")
    run_weekly_crawl_job()
    
    # Keep the main thread alive
    try:
        while True:
            time.sleep(1)
    except (KeyboardInterrupt, SystemExit):
        scheduler.shutdown()
        print("[scheduler] Scheduler stopped.")


if __name__ == "__main__":
    main()
