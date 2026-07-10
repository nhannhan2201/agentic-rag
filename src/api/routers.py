"""FastAPI router endpoints for querying, web crawling, and chat history."""
from __future__ import annotations

import time
from pathlib import Path
from fastapi import APIRouter, HTTPException, Depends, UploadFile, File, Form
from langchain_qdrant import Qdrant
from langchain_core.messages import HumanMessage, SystemMessage

from configs import config
from src.llm import get_llm
from src.indexing.qdrant_db import get_store
from src.indexing.bm25_db import BM25Index
from src.indexing.neo4j_db import get_neo4j_store
from src.retrieval.search import dense_search, hybrid_search, rerank
from src.retrieval.graph_search import graph_search, Neo4jGraphSearch
from src.database.sqlite_db import get_sqlite_db, SQLiteDB
from src.api.schemas import QueryRequest, QueryResponse, SourceDocument, TraceStep, SessionResponse, HistoryResponse

router = APIRouter()

# Global cache for database connections
_store: Qdrant | None = None
_bm25: BM25Index | None = None
_neo4j: Neo4jGraphSearch | None = None
_sqlite: SQLiteDB | None = None


def get_db_connections():
    global _store, _bm25, _neo4j, _sqlite
    if _store is None:
        _store = get_store()
    if _bm25 is None:
        bm25_path = Path(config.paths.bm25_index)
        if bm25_path.exists():
            _bm25 = BM25Index.load(str(bm25_path))
        else:
            print(f"[api] Warning: BM25 index not found at {bm25_path}. BM25 search will fail.")
    if _neo4j is None:
        _neo4j = Neo4jGraphSearch()
    if _sqlite is None:
        _sqlite = get_sqlite_db()
    return _store, _bm25, _neo4j, _sqlite


@router.post("/query", response_model=QueryResponse)
async def query_endpoint(request: QueryRequest) -> QueryResponse:
    t0 = time.perf_counter()
    trace: list[dict] = []
    
    store, bm25, neo4j, sqlite = get_db_connections()

    # Step 1: Pre-processing & Routing
    q_lower = request.question.lower()
    strategy = request.strategy.lower()
    
    # Intelligent Agentic Routing using keyword analysis
    if strategy == "agentic":
        multi_hop_kws = ["sửa đổi", "thay thế", "bãi bỏ", "tham chiếu", "bổ sung", "hướng dẫn"]
        temporal_kws = ["còn hiệu lực", "hết hiệu lực", "sau năm", "trước năm", "từ ngày", "hiệu lực"]
        
        if any(kw in q_lower for kw in multi_hop_kws):
            active_strategy = "graph"
            trace.append({
                "icon": "🤖", 
                "label": "Agentic Routing", 
                "detail": "Detected multi-hop / amendment keywords. Routing query to Neo4j Graph Search."
            })
        elif any(kw in q_lower for kw in temporal_kws):
            active_strategy = "hybrid"
            trace.append({
                "icon": "🤖", 
                "label": "Agentic Routing", 
                "detail": "Detected temporal / effective date keywords. Routing to Hybrid Search."
            })
        else:
            active_strategy = "reranker"
            trace.append({
                "icon": "🤖", 
                "label": "Agentic Routing", 
                "detail": "General factual/reasoning query detected. Routing to Hybrid Search with Reranking."
            })
    else:
        active_strategy = strategy

    # Step 2: Retrieve candidate documents
    docs_list: list[Document] = []
    
    try:
        if active_strategy == "naive":
            docs_list = dense_search(store, request.question, k=request.k)
            trace.append({"icon": "🔍", "label": "Dense search", "detail": f"Retrieved top {len(docs_list)} documents"})
            
        elif active_strategy == "hybrid":
            if bm25 is None:
                raise HTTPException(status_code=500, detail="BM25 index not initialized.")
            docs_list = hybrid_search(store, bm25, request.question, k=request.k, trace=trace)
            
        elif active_strategy == "reranker":
            if bm25 is None:
                raise HTTPException(status_code=500, detail="BM25 index not initialized.")
            candidates = hybrid_search(store, bm25, request.question, k=config.retrieval.bm25_k, trace=trace)
            docs_list = rerank(request.question, candidates, k=request.k, model_name=config.retrieval.reranker_model)
            trace.append({
                "icon": "💎", 
                "label": "Cross-Encoder Rerank", 
                "detail": f"Re-ordered candidates and selected top {len(docs_list)} chunks"
            })
            
        elif active_strategy == "graph":
            docs_list = graph_search(store, neo4j, request.question, k=request.k, trace=trace)
            
        else:
            raise HTTPException(status_code=400, detail=f"Invalid strategy: {strategy}")

    except Exception as e:
        print(f"[api] Search error: {e}")
        trace.append({"icon": "❌", "label": "Search error", "detail": str(e)})
        docs_list = []

    # Step 3: Self-Correction (Retry Fallback if candidate count < 2)
    if len(docs_list) < 2:
        trace.append({
            "icon": "⚠️", 
            "label": "Low doc warning", 
            "detail": f"Retrieved only {len(docs_list)} documents. Activating Dense Fallback."
        })
        fallback_docs = dense_search(store, request.question, k=request.k * 2)
        # Deduplicate and merge
        seen = {f"{d.metadata.get('doc_id')}_{d.metadata.get('chunk_index')}" for d in docs_list}
        for d in fallback_docs:
            key = f"{d.metadata.get('doc_id')}_{d.metadata.get('chunk_index')}"
            if key not in seen:
                docs_list.append(d)
        docs_list = docs_list[:request.k]
        trace.append({
            "icon": "🔄", 
            "label": "Fallback retrieval", 
            "detail": f"Merged semantic fallback candidates, total documents: {len(docs_list)}"
        })

    # Step 4: Generation via LLM
    context_str = ""
    sources: list[SourceDocument] = []
    
    # Sort docs: most relevant on top and bottom (chống Lost in the middle)
    if len(docs_list) >= 3:
        sorted_docs = [docs_list[0], *docs_list[2:-1], docs_list[1]]
    else:
        sorted_docs = docs_list

    for i, doc in enumerate(sorted_docs):
        doc_id = doc.metadata.get("doc_id", "Unknown")
        title = doc.metadata.get("title", "Không rõ tiêu đề")
        page_content = doc.page_content
        
        # Build prompt context
        context_str += f"[{doc_id}] ({title}):\n{page_content}\n\n"
        
        # Add to source response list
        sources.append(SourceDocument(
            doc_id=doc_id,
            title=title,
            doc_type=doc.metadata.get("doc_type"),
            authority=doc.metadata.get("authority"),
            page_content=page_content,
            chunk_index=doc.metadata.get("chunk_index", 0)
        ))

    # Anti-Hallucination system prompt forcing strict legal citations
    system_prompt = (
        "Bạn là trợ lý pháp luật chuyên nghiệp Việt Nam. Hãy sử dụng các phân đoạn văn bản luật được cung cấp "
        "dưới đây làm căn cứ duy nhất để trả lời câu hỏi của người dùng. "
        "Yêu cầu bắt buộc:\n"
        "1. Trả lời chính xác, ngắn gọn, đi thẳng vào vấn đề.\n"
        "2. Luôn đính kèm mã trích dẫn tương ứng dưới dạng: '[Mã_Văn_Bản] (Điều X, Khoản Y)' tại các thông tin khẳng định.\n"
        "3. Nếu thông tin cung cấp không đủ để trả lời câu hỏi, hãy nói rõ: 'Căn cứ theo kho dữ liệu pháp lý hiện hành, vấn đề này chưa được quy định rõ ràng.' và không tự bịa thông tin.\n"
        "4. Tuyệt đối không tự suy diễn các mốc ngày tháng hoặc điều khoản nằm ngoài tài liệu cung cấp.\n\n"
        f"TÀI LIỆU CUNG CẤP:\n{context_str}"
    )

    try:
        llm = get_llm()
        response = llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=request.question)
        ])
        answer = response.content
        trace.append({"icon": "✍️", "label": "LLM generation", "detail": "Generated legal answer with strict citations."})
    except Exception as e:
        print(f"[api] LLM generation error: {e}")
        answer = "Đã xảy ra lỗi khi gọi mô hình ngôn ngữ lớn để trả lời. Vui lòng kiểm tra lại cấu hình API."
        trace.append({"icon": "❌", "label": "LLM Error", "detail": str(e)})

    # Post-generation citation parser validator
    valid_citations = [s.doc_id for s in sources]
    import re
    citations_found = re.findall(r"\[([A-Za-z0-9_\-/]+)\]", answer)
    for cit in citations_found:
        if cit not in valid_citations and cit != "Mã_Văn_Bản":
            # Strip invalid citation to prevent hallucination in UI
            answer = answer.replace(f"[{cit}]", "")
            trace.append({
                "icon": "🛡️", 
                "label": "Anti-Hallucination", 
                "detail": f"Stripped invalid/made-up citation: [{cit}]"
            })

    latency_ms = (time.perf_counter() - t0) * 1000

    # Step 5: Save chat history to SQLite
    sqlite.create_session(request.session_id, title=request.question[:50] + "...")
    sqlite.add_message(request.session_id, role="user", content=request.question)
    
    serialized_sources = [s.model_dump() for s in sources]
    sqlite.add_message(request.session_id, role="assistant", content=answer, sources=serialized_sources)

    return QueryResponse(
        answer=answer,
        sources=sources,
        latency_ms=latency_ms,
        trace=[TraceStep(**t) for t in trace]
    )


@router.get("/history/sessions", response_model=list[SessionResponse])
async def get_sessions() -> list[SessionResponse]:
    _, _, _, sqlite = get_db_connections()
    sessions = sqlite.get_all_sessions()
    return [SessionResponse(**s) for s in sessions]


@router.get("/history/sessions/{session_id}", response_model=HistoryResponse)
async def get_session_history(session_id: str) -> HistoryResponse:
    _, _, _, sqlite = get_db_connections()
    messages = sqlite.get_messages(session_id)
    return HistoryResponse(messages=messages)


def _ocr_image_with_gemini(image_bytes: bytes) -> str:
    try:
        import google.generativeai as genai
        genai.configure(api_key=config.generation.google_api_key)
        model = genai.GenerativeModel("gemini-1.5-flash")
        
        prompt = (
            "Bạn là trợ lý số hóa tài liệu. Hãy đọc kỹ ảnh tài liệu đính kèm và trích xuất lại toàn bộ văn bản "
            "tiếng Việt có trong đó một cách trung thực nhất. Không bình luận hay thêm bớt thông tin."
        )
        response = model.generate_content([
            prompt,
            {
                "mime_type": "image/jpeg",
                "data": image_bytes
            }
        ])
        return response.text
    except Exception as e:
        print(f"[api] Gemini Image OCR failed: {e}")
        return ""


@router.post("/query/image", response_model=QueryResponse)
async def query_image_endpoint(
    file: UploadFile = File(...),
    question: str = Form(""),
    strategy: str = Form("hybrid"),
    session_id: str = Form("default_session"),
    k: int = Form(5)
) -> QueryResponse:
    image_bytes = await file.read()
    
    trace = [{"icon": "📸", "label": "Image uploaded", "detail": f"Received image: {file.filename}"}]
    extracted_text = _ocr_image_with_gemini(image_bytes)
    
    if extracted_text:
        trace.append({"icon": "👁️", "label": "Gemini OCR", "detail": f"Extracted {len(extracted_text)} characters of text from image."})
        combined_question = f"{question}\n\n[Tài liệu đính kèm]:\n{extracted_text}"
    else:
        trace.append({"icon": "⚠️", "label": "OCR Failed", "detail": "Could not extract text from image."})
        combined_question = question
        
    req = QueryRequest(
        question=combined_question,
        strategy=strategy,
        session_id=session_id,
        k=k
    )
    
    res = await query_endpoint(req)
    res.trace = [TraceStep(**t) for t in trace] + res.trace
    return res
