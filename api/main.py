"""FastAPI application entrypoint for Atlas Curriculum Gap Analysis."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, List, Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

import config
from api.routes import router

DEFAULT_FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


def create_app(
    pipeline: Optional[Any] = None,
    uploads_dir: Optional[Path] = None,
    reports_dir: Optional[Path] = None,
    frontend_dir: Optional[Path] = None,
    cors_origins: Optional[List[str]] = None,
) -> FastAPI:
    """Build and configure the Atlas Curriculum Gap Analysis FastAPI application."""

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        yield
        active_pipeline = getattr(fastapi_app.state, "pipeline", None)
        owns_pipeline = getattr(fastapi_app.state, "owns_pipeline", False)
        if owns_pipeline and active_pipeline is not None and hasattr(active_pipeline, "close"):
            active_pipeline.close()
            fastapi_app.state.pipeline = None

    fastapi_app = FastAPI(
        title="Atlas Curriculum Gap Analysis API",
        version="1.0.0",
        description=(
            "FastAPI backend for course document ingestion, educational standards parsing, "
            "three-agent LangGraph curriculum gap analysis, and JSON/CSV report downloads."
        ),
        lifespan=lifespan,
    )

    allowed_origins = (
        config.parse_cors_origins(cors_origins)
        if cors_origins is not None
        else config.get_cors_allowed_origins()
    )
    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Accept"],
        expose_headers=["Content-Disposition"],
    )

    fastapi_app.state.analyses = {}
    if pipeline is not None:
        fastapi_app.state.pipeline = pipeline
        fastapi_app.state.owns_pipeline = False
    if uploads_dir is not None:
        fastapi_app.state.uploads_dir = Path(uploads_dir)
    if reports_dir is not None:
        fastapi_app.state.reports_dir = Path(reports_dir)

    fastapi_app.include_router(router)

    resolved_frontend = Path(frontend_dir) if frontend_dir is not None else DEFAULT_FRONTEND_DIR
    if resolved_frontend.is_dir():
        index_file = resolved_frontend / "index.html"
        if index_file.is_file():
            @fastapi_app.get("/", include_in_schema=False)
            def serve_frontend_index() -> FileResponse:
                return FileResponse(index_file)

    return fastapi_app


app = create_app()
