"""Pydantic v2 request and response schemas for the Atlas FastAPI backend."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from agent_state import GapAnalysisReport
from rag.standards_parser import StandardRecord


class HealthResponse(BaseModel):
    """Service health and configuration summary."""
    status: str = Field(description="'ok' when healthy, 'degraded' on configuration warning")
    service: str = Field(default="Atlas Curriculum Gap Analysis API")
    version: str = Field(default="1.0.0")
    active_provider: Optional[str] = None
    active_model: Optional[str] = None
    chroma_collection: str
    pipeline_loaded: bool
    timestamp: str
    error: Optional[str] = None


class CourseUploadResponse(BaseModel):
    """Result of uploading and indexing a course document."""
    status: str
    course_id: str
    document_id: str
    document_version: Optional[int] = None
    document_hash: str
    filename: Optional[str] = None
    chunks_indexed: int
    total_pages: Optional[int] = None
    reason: Optional[str] = None


class StandardsUploadResponse(BaseModel):
    """Result of uploading and parsing a target educational standards document."""
    status: str
    source_document: str
    source_hash: Optional[str] = None
    total_parsed: int
    standards_with_id: int
    standards_without_id: int
    page_count: Optional[int] = None
    standards: List[StandardRecord] = Field(default_factory=list)


class CourseTextRequest(BaseModel):
    """Request payload to index pasted course curriculum text."""
    course_id: str = Field(min_length=1, description="Unique course identifier")
    text: str = Field(description="Raw pasted course curriculum text")


class StandardsTextRequest(BaseModel):
    """Request payload to parse pasted target educational standards text."""
    text: str = Field(description="Raw pasted educational standards text")


class StartAnalysisRequest(BaseModel):
    """Request payload to execute a curriculum gap analysis run."""
    course_id: str = Field(min_length=1, description="Target course identifier")
    standards: Optional[List[Dict[str, Any]]] = Field(
        default=None,
        description="Optional explicit list of StandardRecord dicts; defaults to active parsed standards",
    )
    pasted_course_text: Optional[str] = Field(
        default=None,
        description="Optional raw course text to index inline before running analysis",
    )
    pasted_standards_text: Optional[str] = Field(
        default=None,
        description="Optional raw standards text to parse inline before running analysis",
    )


class ExportLinks(BaseModel):
    """Generated report filenames and API download endpoints."""
    json_filename: str
    csv_filename: str
    json_url: str
    csv_url: str


class AnalysisResultResponse(BaseModel):
    """Complete analysis execution summary keeping failed evaluations separate from gaps."""
    analysis_id: str
    course_id: str
    execution_status: str = Field(
        description="'COMPLETED', 'COMPLETED_WITH_FAILURES', or 'FAILED'"
    )
    is_incomplete: bool = False
    total_standards: int = 0
    evaluated_count: int = 0
    failed_count: int = 0
    covered_count: int = 0
    partially_covered_count: int = 0
    gap_count: int = 0
    no_evidence_count: int = 0
    coverage_percentage: float = 0.0
    error_message: Optional[str] = None
    report: Optional[GapAnalysisReport] = None
    exports: Optional[ExportLinks] = None
    created_at: str


class AnalysisListResponse(BaseModel):
    """List of recorded or persisted curriculum gap analyses."""
    total: int
    analyses: List[AnalysisResultResponse] = Field(default_factory=list)
