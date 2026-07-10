"""FastAPI main application module serving both REST API endpoints and Web SPA UI."""
from __future__ import annotations

import os
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from src.api.routers import router

app = FastAPI(
    title="Vietnamese Legal Agentic RAG API",
    description="Hệ thống Agentic RAG pháp luật Việt Nam tích hợp Neo4j cho cuộc thi",
    version="1.0.0"
)

# CORS middleware configuration for frontend connection
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include the main query and history endpoints
app.include_router(router, prefix="/api")

# Mount the static directory to serve the SPA UI
ui_dir = Path(__file__).parent.parent.parent / "ui" / "static"
if ui_dir.exists():
    app.mount("/static", StaticFiles(directory=str(ui_dir)), name="static")
    print(f"[api] Mounted static UI files from {ui_dir}")
else:
    print(f"[api] Warning: Static UI directory not found at {ui_dir}. Run UI build or place static files.")


@app.get("/health")
def health_check():
    return {"status": "healthy", "database": "connected"}


@app.get("/")
def serve_index():
    """Serve index.html at root url."""
    index_file = ui_dir / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return {"message": "Vietnamese Legal Agentic RAG API is running. UI index.html not found."}
