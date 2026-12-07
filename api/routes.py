"""FastAPI routes for Atlas Curriculum Gap Analysis."""

from __future__ import annotations

import logging
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse

import config
from agent_state import GapAnalysisReport
from api.dependencies import (
    get_analysis_store,
    get_pipeline,
    get_reports_dir,
    get_uploads_dir,
)
from api.schemas import (
    AnalysisListResponse,
    AnalysisResultResponse,
    CourseTextRequest,
    CourseUploadResponse,
    ExportLinks,
    HealthResponse,
    StandardsTextRequest,
    StandardsUploadResponse,
    StartAnalysisRequest,
)
from rag.standards_parser import load_active_standards
from reporting.exporter import load_and_validate_json_report
from services.curriculum_service import (
    CourseInputValidationError,
    StandardsValidationError,
    index_course_file_bytes,
    index_course_pasted_text,
    normalize_course_id,
    parse_standards_file_bytes,
    parse_standards_pasted_text,
    run_and_export_gap_analysis,
)

logger = logging.getLogger(__name__)

router = APIRouter()
v1_router = APIRouter(prefix="/api/v1", tags=["curriculum-gap-analysis"])


def _validate_analysis_id(analysis_id: str) -> str:
    """Reject empty or path-traversal analysis identifiers."""
    clean = (analysis_id or "").strip()
    if not clean or not re.fullmatch(r"[A-Za-z0-9_.-]+", clean) or ".." in clean:
        raise HTTPException(status_code=400, detail="Invalid analysis_id format.")
    return clean


def _build_export_links(analysis_id: str, json_path: Path, csv_path: Path) -> ExportLinks:
    return ExportLinks(
        json_filename=json_path.name,
        csv_filename=csv_path.name,
        json_url=f"/api/v1/analyses/{analysis_id}/reports/json",
        csv_url=f"/api/v1/analyses/{analysis_id}/reports/csv",
    )


def _response_from_report(
    analysis_id: str,
    report: GapAnalysisReport,
    json_path: Path,
    csv_path: Path,
    created_at: str,
) -> AnalysisResultResponse:
    if report.failed_count == 0:
        exec_status = "COMPLETED"
    elif report.evaluated_count > 0:
        exec_status = "COMPLETED_WITH_FAILURES"
    else:
        exec_status = "FAILED"

    return AnalysisResultResponse(
        analysis_id=analysis_id,
        course_id=report.course_id,
        execution_status=exec_status,
        is_incomplete=report.is_incomplete,
        total_standards=report.total_standards,
        evaluated_count=report.evaluated_count,
        failed_count=report.failed_count,
        covered_count=report.covered_count,
        partially_covered_count=report.partially_covered_count,
        gap_count=report.gap_count,
        no_evidence_count=report.no_evidence_count,
        coverage_percentage=report.coverage_percentage,
        error_message=None,
        report=report,
        exports=_build_export_links(analysis_id, json_path, csv_path),
        created_at=created_at,
    )


@router.get("/health", response_model=HealthResponse, tags=["health"])
def health_check(request: Request) -> HealthResponse:
    """Return service health, configured LLM engine, and pipeline readiness."""
    pipeline_loaded = getattr(request.app.state, "pipeline", None) is not None
    try:
        provider = config.get_active_provider()
        model_name = config.get_active_model_name()
        return HealthResponse(
            status="ok",
            active_provider=provider,
            active_model=model_name,
            chroma_collection=config.get_chroma_collection_name(),
            pipeline_loaded=pipeline_loaded,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
    except Exception as exc:
        return HealthResponse(
            status="degraded",
            active_provider=None,
            active_model=None,
            chroma_collection="unavailable",
            pipeline_loaded=pipeline_loaded,
            timestamp=datetime.now(timezone.utc).isoformat(),
            error=str(exc),
        )


@v1_router.post("/courses/upload", response_model=CourseUploadResponse)
async def upload_course_document(
    course_id: str = Form(..., description="Unique course identifier"),
    file: UploadFile = File(..., description="Course curriculum document (PDF, DOCX, TXT, or MD)"),
    pipeline: Any = Depends(get_pipeline),
    uploads_dir: Path = Depends(get_uploads_dir),
) -> CourseUploadResponse:
    """Upload, validate, chunk, embed, and index a course curriculum document."""
    try:
        clean_course_id = normalize_course_id(course_id)
        file_bytes = await file.read()
        result = index_course_file_bytes(
            pipeline=pipeline,
            file_bytes=file_bytes,
            original_filename=file.filename or "",
            course_id=clean_course_id,
            uploads_dir=uploads_dir,
        )
        return CourseUploadResponse(
            status=result["status"],
            course_id=clean_course_id,
            document_id=result["document_id"],
            document_version=result.get("document_version"),
            document_hash=result["document_hash"],
            filename=result.get("filename") or file.filename,
            chunks_indexed=result.get("chunks_indexed", 0),
            total_pages=result.get("total_pages"),
            reason=result.get("reason"),
        )
    except CourseInputValidationError as exc:
        http_status = 400 if exc.status_code in ("MISSING_INPUT", "INVALID_COURSE_ID") else 422
        raise HTTPException(status_code=http_status, detail=str(exc)) from exc
    except Exception as exc:
        logger.error(f"Course upload error: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Course indexing failed: {exc}") from exc


@v1_router.post("/courses/text", response_model=CourseUploadResponse)
def index_pasted_course_content(
    payload: CourseTextRequest,
    pipeline: Any = Depends(get_pipeline),
) -> CourseUploadResponse:
    """Validate, chunk, embed, and index pasted course curriculum text."""
    try:
        clean_course_id = normalize_course_id(payload.course_id)
        result = index_course_pasted_text(
            pipeline=pipeline,
            text=payload.text,
            course_id=clean_course_id,
        )
        return CourseUploadResponse(
            status=result["status"],
            course_id=clean_course_id,
            document_id=result["document_id"],
            document_version=result.get("document_version"),
            document_hash=result["document_hash"],
            filename=result.get("filename") or f"{clean_course_id}_pasted_content.txt",
            chunks_indexed=result.get("chunks_indexed", 0),
            total_pages=result.get("total_pages"),
            reason=result.get("reason"),
        )
    except CourseInputValidationError as exc:
        http_status = 400 if exc.status_code in ("MISSING_INPUT", "INVALID_COURSE_ID") else 422
        raise HTTPException(status_code=http_status, detail=str(exc)) from exc
    except Exception as exc:
        logger.error(f"Pasted course indexing error: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Course text indexing failed: {exc}") from exc


@v1_router.post("/standards/upload", response_model=StandardsUploadResponse)
async def upload_standards_document(
    file: UploadFile = File(..., description="Target educational standards document (PDF or DOCX)"),
    pipeline: Any = Depends(get_pipeline),
    uploads_dir: Path = Depends(get_uploads_dir),
) -> StandardsUploadResponse:
    """Upload, validate, parse, and cache target educational standards."""
    try:
        file_bytes = await file.read()
        parse_res = parse_standards_file_bytes(
            pipeline=pipeline,
            file_bytes=file_bytes,
            original_filename=file.filename or "",
            uploads_dir=uploads_dir,
        )
        return StandardsUploadResponse(
            status="success",
            source_document=parse_res.source_document,
            source_hash=parse_res.source_hash,
            total_parsed=parse_res.total_parsed,
            standards_with_id=parse_res.standards_with_id or 0,
            standards_without_id=parse_res.standards_without_id or 0,
            page_count=parse_res.page_count,
            standards=parse_res.standards,
        )
    except StandardsValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.error(f"Standards upload error: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Standards parsing failed: {exc}") from exc


@v1_router.post("/standards/text", response_model=StandardsUploadResponse)
def parse_pasted_standards_content(
    payload: StandardsTextRequest,
    pipeline: Any = Depends(get_pipeline),
) -> StandardsUploadResponse:
    """Validate, parse, and cache pasted target educational standards text."""
    try:
        parse_res = parse_standards_pasted_text(
            pipeline=pipeline,
            text=payload.text,
        )
        return StandardsUploadResponse(
            status="success",
            source_document=parse_res.source_document,
            source_hash=parse_res.source_hash,
            total_parsed=parse_res.total_parsed,
            standards_with_id=parse_res.standards_with_id or 0,
            standards_without_id=parse_res.standards_without_id or 0,
            page_count=parse_res.page_count,
            standards=parse_res.standards,
        )
    except StandardsValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.error(f"Pasted standards parsing error: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Standards text parsing failed: {exc}") from exc


@v1_router.post("/analyses", response_model=AnalysisResultResponse)
async def start_curriculum_gap_analysis(
    payload: StartAnalysisRequest,
    pipeline: Any = Depends(get_pipeline),
    reports_dir: Path = Depends(get_reports_dir),
    analysis_store: Dict[str, Dict[str, Any]] = Depends(get_analysis_store),
) -> AnalysisResultResponse:
    """Execute the 3-agent curriculum gap analysis workflow and persist JSON/CSV reports."""
    try:
        clean_course_id = normalize_course_id(payload.course_id)
    except CourseInputValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # 1. Resolve or index course content
    try:
        if payload.pasted_course_text is not None:
            index_course_pasted_text(
                pipeline=pipeline,
                text=payload.pasted_course_text,
                course_id=clean_course_id,
            )
        elif hasattr(pipeline, "indexer") and hasattr(pipeline.indexer, "has_course_content"):
            if not pipeline.indexer.has_course_content(clean_course_id):
                raise HTTPException(
                    status_code=404,
                    detail=(
                        f"No indexed course content found for course_id '{clean_course_id}'. "
                        "Upload a course PDF or provide pasted_course_text first."
                    ),
                )
    except HTTPException:
        raise
    except CourseInputValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.error(f"Course preparation failed: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Course preparation failed: {exc}") from exc

    # 2. Resolve target standards
    try:
        if payload.pasted_standards_text is not None:
            parse_res = parse_standards_pasted_text(
                pipeline=pipeline,
                text=payload.pasted_standards_text,
            )
            active_standards = [s.model_dump() for s in parse_res.standards]
        elif payload.standards is not None:
            active_standards = payload.standards
        else:
            cache = load_active_standards()
            if not cache or not cache.get("standards"):
                raise HTTPException(
                    status_code=400,
                    detail="No active target standards loaded. Upload a standards PDF or provide standards.",
                )
            active_standards = cache["standards"]
    except HTTPException:
        raise
    except StandardsValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.error(f"Standards resolution failed: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Standards resolution failed: {exc}") from exc

    # 3. Execute workflow & export reports
    created_at = datetime.now(timezone.utc).isoformat()
    try:
        report, export_paths = await run_and_export_gap_analysis(
            course_id=clean_course_id,
            active_standards=active_standards,
            pipeline=pipeline,
            output_dir=reports_dir,
        )
    except StandardsValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        # Infrastructure / workflow failures must remain distinct from genuine curriculum gaps
        failed_id = f"{clean_course_id}_failed_{uuid.uuid4().hex[:8]}"
        failed_record = AnalysisResultResponse(
            analysis_id=failed_id,
            course_id=clean_course_id,
            execution_status="FAILED",
            is_incomplete=True,
            error_message=str(exc),
            report=None,
            exports=None,
            created_at=created_at,
        )
        analysis_store[failed_id] = {"response": failed_record, "paths": None}
        logger.error(f"Analysis workflow failed for '{clean_course_id}': {exc}", exc_info=True)
        return JSONResponse(
            status_code=502,
            content={
                "detail": f"Curriculum gap analysis execution failed: {exc}",
                "analysis_id": failed_id,
                "execution_status": "FAILED",
            },
        )

    json_path = Path(export_paths["json"])
    csv_path = Path(export_paths["csv"])
    analysis_id = json_path.stem

    response = _response_from_report(
        analysis_id=analysis_id,
        report=report,
        json_path=json_path,
        csv_path=csv_path,
        created_at=created_at,
    )
    analysis_store[analysis_id] = {
        "response": response,
        "paths": {"json": json_path, "csv": csv_path},
    }
    return response


@v1_router.get("/analyses", response_model=AnalysisListResponse)
def list_analyses(
    reports_dir: Path = Depends(get_reports_dir),
    analysis_store: Dict[str, Dict[str, Any]] = Depends(get_analysis_store),
) -> AnalysisListResponse:
    """List analyses recorded in memory and persisted JSON reports on disk."""
    by_id: Dict[str, AnalysisResultResponse] = {}
    for aid, entry in analysis_store.items():
        by_id[aid] = entry["response"]

    if reports_dir.exists():
        for json_file in sorted(reports_dir.glob("*_gap_report_*.json"), reverse=True):
            aid = json_file.stem
            if aid in by_id:
                continue
            try:
                report = load_and_validate_json_report(json_file)
                csv_file = json_file.with_suffix(".csv")
                by_id[aid] = _response_from_report(
                    analysis_id=aid,
                    report=report,
                    json_path=json_file,
                    csv_path=csv_file,
                    created_at=report.generated_at,
                )
            except Exception:
                continue

    items = list(by_id.values())
    items.sort(key=lambda r: r.created_at, reverse=True)
    return AnalysisListResponse(total=len(items), analyses=items)


@v1_router.get("/analyses/{analysis_id}", response_model=AnalysisResultResponse)
def get_analysis_result(
    analysis_id: str,
    reports_dir: Path = Depends(get_reports_dir),
    analysis_store: Dict[str, Dict[str, Any]] = Depends(get_analysis_store),
) -> AnalysisResultResponse:
    """Retrieve a completed or failed analysis result by analysis_id."""
    safe_id = _validate_analysis_id(analysis_id)

    if safe_id in analysis_store:
        return analysis_store[safe_id]["response"]

    json_file = (reports_dir / f"{safe_id}.json").resolve()
    if json_file.parent != reports_dir.resolve() or not json_file.is_file():
        raise HTTPException(status_code=404, detail=f"Analysis '{safe_id}' not found.")

    try:
        report = load_and_validate_json_report(json_file)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to load persisted report: {exc}") from exc

    csv_file = json_file.with_suffix(".csv")
    return _response_from_report(
        analysis_id=safe_id,
        report=report,
        json_path=json_file,
        csv_path=csv_file,
        created_at=report.generated_at,
    )


@v1_router.get("/analyses/{analysis_id}/reports/{report_format}")
def download_analysis_report(
    analysis_id: str,
    report_format: str,
    reports_dir: Path = Depends(get_reports_dir),
    analysis_store: Dict[str, Dict[str, Any]] = Depends(get_analysis_store),
) -> FileResponse:
    """Download the exported JSON or CSV report for a completed analysis."""
    safe_id = _validate_analysis_id(analysis_id)
    fmt = report_format.strip().lower()
    if fmt not in ("json", "csv"):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported report format '{report_format}'. Supported formats: json, csv.",
        )

    target_path: Path | None = None
    entry = analysis_store.get(safe_id)
    if entry and entry.get("paths") and fmt in entry["paths"]:
        target_path = Path(entry["paths"][fmt])
    else:
        candidate = (reports_dir / f"{safe_id}.{fmt}").resolve()
        if candidate.parent == reports_dir.resolve():
            target_path = candidate

    if target_path is None or not target_path.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"{fmt.upper()} report for analysis '{safe_id}' not found.",
        )

    media_type = "application/json" if fmt == "json" else "text/csv; charset=utf-8"
    return FileResponse(
        path=target_path,
        media_type=media_type,
        filename=target_path.name,
    )


router.include_router(v1_router)
