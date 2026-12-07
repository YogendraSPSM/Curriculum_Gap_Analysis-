"""FastAPI dependency providers for pipeline, storage directories, and run registry."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Dict

from fastapi import Request

import config
from rag.rag_pipeline import AtlasRAGPipeline

_PIPELINE_LOCK = threading.Lock()


def get_pipeline(request: Request) -> AtlasRAGPipeline:
    """Lazily initialize and reuse a singleton AtlasRAGPipeline on app.state."""
    pipeline = getattr(request.app.state, "pipeline", None)
    if pipeline is not None:
        return pipeline

    with _PIPELINE_LOCK:
        pipeline = getattr(request.app.state, "pipeline", None)
        if pipeline is None:
            pipeline = AtlasRAGPipeline()
            request.app.state.pipeline = pipeline
            request.app.state.owns_pipeline = True
        return pipeline


def get_uploads_dir(request: Request) -> Path:
    """Return configured upload directory (overridable on app.state for tests)."""
    uploads_dir = Path(getattr(request.app.state, "uploads_dir", config.UPLOADS_DIR))
    uploads_dir.mkdir(parents=True, exist_ok=True)
    return uploads_dir


def get_reports_dir(request: Request) -> Path:
    """Return configured reports directory (overridable on app.state for tests)."""
    reports_dir = Path(getattr(request.app.state, "reports_dir", config.REPORTS_DIR))
    reports_dir.mkdir(parents=True, exist_ok=True)
    return reports_dir


def get_analysis_store(request: Request) -> Dict[str, Dict[str, Any]]:
    """Return in-memory analysis registry attached to app.state."""
    store = getattr(request.app.state, "analyses", None)
    if store is None:
        store = {}
        request.app.state.analyses = store
    return store
