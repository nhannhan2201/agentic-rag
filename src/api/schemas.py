"""Pydantic request and response schemas for the FastAPI endpoints."""
from __future__ import annotations

from pydantic import BaseModel, Field

class QueryRequest(BaseModel):
    question: str = Field(..., description="Câu hỏi hoặc văn bản pháp lý cần phân tích.")
    strategy: str = Field("hybrid", description="Chiến lược tìm kiếm: naive, hybrid, reranker, graph, agentic")
    session_id: str = Field("default_session", description="Mã định danh phiên hội thoại.")
    k: int = Field(5, description="Số lượng phân đoạn tài liệu cần trích xuất.")

class SourceDocument(BaseModel):
    doc_id: str
    title: str
    doc_type: str | None = None
    authority: str | None = None
    page_content: str
    chunk_index: int

class TraceStep(BaseModel):
    icon: str
    label: str
    detail: str

class QueryResponse(BaseModel):
    answer: str = Field(..., description="Câu trả lời pháp luật do AI sinh ra.")
    sources: list[SourceDocument] = Field(default=[], description="Các căn cứ pháp lý được sử dụng.")
    latency_ms: float = Field(..., description="Thời gian xử lý tính bằng mili-giây.")
    trace: list[TraceStep] = Field(default=[], description="Lịch sử các bước thực thi ngầm để trực quan hóa.")

class SessionResponse(BaseModel):
    session_id: str
    title: str
    created_at: str

class HistoryResponse(BaseModel):
    messages: list[dict]
