"""Core retrieval algorithms: Dense, BM25, Hybrid, and Reranking."""
from __future__ import annotations

from langchain_qdrant import Qdrant
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder
from src.indexing.bm25_db import BM25Index
from configs import config

_cached_reranker: dict[str, CrossEncoder] = {}

def _get_reranker(model_name: str) -> CrossEncoder:
    if model_name not in _cached_reranker:
        _cached_reranker[model_name] = CrossEncoder(model_name)
    return _cached_reranker[model_name]


def dense_search(
    store: Qdrant,
    query: str,
    k: int = 5,
    metadata_filter: dict | None = None,
) -> list[Document]:
    """Perform semantic search on Qdrant vector store."""
    kwargs: dict = {"k": k}
    if metadata_filter:
        kwargs["filter"] = metadata_filter
    return store.similarity_search(query, **kwargs)


def bm25_search(index: BM25Index, query: str, k: int = 10) -> list[Document]:
    """Perform keyword search on BM25 index (pre-segmented with underthesea)."""
    return index.search(query, k=k)


def hybrid_search(
    store: Qdrant,
    bm25_index: BM25Index,
    query: str,
    k: int = 5,
    bm25_k: int = 10,
    dense_k: int = 10,
    rrf_k: int = 60,
    metadata_filter: dict | None = None,
    trace: list | None = None,
) -> list[Document]:
    """
    Reciprocal Rank Fusion (RRF) combining dense and sparse results.
    """
    bm25_results = bm25_search(bm25_index, query, k=bm25_k)
    dense_results = dense_search(store, query, k=dense_k, metadata_filter=metadata_filter)

    if trace is not None:
        trace.append({"icon": "📖", "label": "BM25 search", "detail": f"Retrieved {len(bm25_results)} keyword candidates"})
        trace.append({"icon": "🔍", "label": "Dense search", "detail": f"Retrieved {len(dense_results)} semantic candidates"})

    scores: dict[str, float] = {}
    doc_map: dict[str, Document] = {}

    def _rrf_score(rank: int) -> float:
        return 1.0 / (rrf_k + rank + 1)

    for rank, doc in enumerate(bm25_results):
        key = f"{doc.metadata.get('doc_id', '')}_{doc.metadata.get('chunk_index', 0)}"
        scores[key] = scores.get(key, 0.0) + _rrf_score(rank)
        doc_map[key] = doc

    for rank, doc in enumerate(dense_results):
        key = f"{doc.metadata.get('doc_id', '')}_{doc.metadata.get('chunk_index', 0)}"
        scores[key] = scores.get(key, 0.0) + _rrf_score(rank)
        doc_map[key] = doc

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    result = [doc_map[key] for key, _ in ranked[:k]]

    if trace is not None:
        trace.append({"icon": "🔀", "label": "RRF fusion", "detail": f"Merged into top {len(result)} hybrid documents"})

    return result


def rerank(
    query: str,
    docs: list[Document],
    k: int = 5,
    model_name: str = "BAAI/bge-reranker-v2-m3",
) -> list[Document]:
    """Re-score and filter candidates using a Cross-Encoder reranker."""
    if not docs:
        return []
    model = _get_reranker(model_name)
    pairs = [(query, doc.page_content) for doc in docs]
    scores = model.predict(pairs)
    ranked = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
    return [doc for _, doc in ranked[:k]]
