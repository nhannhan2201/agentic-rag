from __future__ import annotations

import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from langchain_qdrant import Qdrant
from qdrant_client import QdrantClient
from qdrant_client.http import models
from langchain_core.documents import Document
from tqdm import tqdm

from src.indexing.embedding import VLLMEmbeddings, get_embeddings
from configs import config


def _get_client() -> QdrantClient:
    return QdrantClient(host=config.qdrant.host, port=config.qdrant.port)


def get_store() -> Qdrant:
    """Return a Qdrant vector store instance, creating the collection if missing."""
    client = _get_client()
    collection_name = config.qdrant.collection_name
    
    # Auto-create collection if it doesn't exist
    if not client.collection_exists(collection_name):
        emb_fn = get_embeddings()
        dummy_dim = len(emb_fn.embed_query("dummy"))
        
        distance_str = config.qdrant.distance_metric.upper()
        distance = models.Distance.COSINE
        if "EUCLID" in distance_str:
            distance = models.Distance.EUCLID
        elif "DOT" in distance_str:
            distance = models.Distance.DOT

        client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=dummy_dim,
                distance=distance
            )
        )
        print(f"[qdrant] Created collection '{collection_name}' with dimension {dummy_dim} ({distance})")

    return Qdrant(
        client=client,
        collection_name=collection_name,
        embeddings=get_embeddings(),
    )


def upsert_documents(
    store: Qdrant,
    chunks: list[Document],
    emb_fn: VLLMEmbeddings | None = None,
    batch_size: int | None = None,
    upsert_workers: int = 4,
    start_offset: int = 0,
    progress_path: str | None = None,
    segment_size: int = 10000,
    on_segment: object = None,
) -> int:
    """
    Embed and upsert chunks into Qdrant in segments, checkpointing after each.
    """
    if emb_fn is None:
        emb_fn = get_embeddings()

    all_chunks = chunks[start_offset:]
    if not all_chunks:
        print("All chunks already indexed — nothing to do.")
        return 0

    texts_all = [c.page_content for c in chunks]
    # Unique IDs for Qdrant (which needs UUIDs or integers, but standard UUID version 5 or UUID string formats are fine)
    # Qdrant client accepts string IDs if they are UUID-like or we can generate UUIDs from our doc_id + chunk_index
    import uuid
    def _make_uuid(doc_id, idx):
        namespace = uuid.NAMESPACE_DNS
        return str(uuid.uuid5(namespace, f"{doc_id}_chunk{idx}"))

    ids_all = [_make_uuid(c.metadata['doc_id'], c.metadata['chunk_index']) for c in chunks]
    metas_all = [c.metadata for c in chunks]

    client = store.client
    collection_name = store.collection_name
    bs = batch_size if batch_size is not None else config.qdrant.upsert_bs
    total = len(chunks)
    processed = 0

    seg_start = start_offset
    while seg_start < total:
        seg_end = min(seg_start + segment_size, total)
        seg_texts = texts_all[seg_start:seg_end]
        seg_ids = ids_all[seg_start:seg_end]
        seg_metas = metas_all[seg_start:seg_end]

        print(f"Embedding segment [{seg_start}:{seg_end}] ({len(seg_texts)} chunks)...")
        if hasattr(emb_fn, "embed_parallel"):
            seg_embeddings = emb_fn.embed_parallel(seg_texts)
        else:
            seg_embeddings = emb_fn.embed_documents(seg_texts)

        def _upsert(i: int, _seg_ids=seg_ids, _seg_embs=seg_embeddings,
                    _seg_texts=seg_texts, _seg_metas=seg_metas) -> int:
            end = min(i + bs, len(_seg_texts))
            
            # Map segment documents to Qdrant models.PointStruct
            points = []
            for j in range(i, end):
                points.append(models.PointStruct(
                    id=_seg_ids[j],
                    vector=_seg_embs[j],
                    payload={
                        "page_content": _seg_texts[j],
                        "metadata": _seg_metas[j]
                    }
                ))
                
            client.upsert(
                collection_name=collection_name,
                points=points
            )
            return end - i

        offsets = list(range(0, len(seg_texts), bs))
        with tqdm(total=len(seg_texts), desc=f"Upserting [{seg_start}:{seg_end}]", unit="chunk") as bar:
            with ThreadPoolExecutor(max_workers=upsert_workers) as executor:
                futures = {executor.submit(_upsert, i): i for i in offsets}
                for future in as_completed(futures):
                    bar.update(future.result())

        processed += len(seg_texts)
        seg_start = seg_end

        if on_segment:
            on_segment(seg_start)

        if progress_path:
            Path(progress_path).write_text(
                json.dumps({"last_offset": seg_start, "total": total})
            )

    return processed
