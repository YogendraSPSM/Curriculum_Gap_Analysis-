"""Shared orchestration logic reused by both the Streamlit UI and FastAPI backend.

Centralizes document upload staging/validation, course indexing, standards parsing,
LangGraph gap analysis execution, and JSON/CSV report exporting without duplicating
business logic or altering RAG/agent accuracy invariants.
"""

from __future__ import annotations

import logging
import re
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import config
from agent_state import GapAnalysisReport
from agents_graph import run_curriculum_gap_analysis, run_curriculum_gap_analysis_sync
from rag.guardrails import validate_course_input
from rag.standards_parser import StandardRecord, StandardsParseResult
from reporting.exporter import export_report, sanitize_filename_component

logger = logging.getLogger(__name__)


class CourseInputValidationError(ValueError):
    """Raised when uploaded or pasted course content fails guardrail validation."""

    def __init__(self, message: str, status_code: str = "REJECTED"):
        super().__init__(message)
        self.status_code = status_code


class StandardsValidationError(ValueError):
    """Raised when uploaded or pasted standards content fails validation or parsing."""

    def __init__(self, message: str, status_code: str = "REJECTED"):
        super().__init__(message)
        self.status_code = status_code


def normalize_course_id(course_id: Optional[str]) -> str:
    """Validate and sanitize a required course identifier."""
    if not course_id or not str(course_id).strip():
        raise CourseInputValidationError(
            "Course identifier (course_id) is required.",
            status_code="MISSING_INPUT",
        )
    raw = str(course_id).strip()
    if not re.search(r"[A-Za-z0-9]", raw):
        raise CourseInputValidationError(
            "Course identifier must contain at least one alphanumeric character.",
            status_code="INVALID_COURSE_ID",
        )
    return sanitize_filename_component(raw)


def _write_staged_upload(target_dir: Path, filename: str, file_bytes: bytes) -> Path:
    """Write uploaded bytes to a temporary staged file inside target_dir."""
    target_dir.mkdir(parents=True, exist_ok=True)
    ext = Path(filename).suffix.lower()
    stem = sanitize_filename_component(Path(filename).stem)
    staged_name = f".tmp_{uuid.uuid4().hex[:8]}_{stem}{ext}"
    staged_path = target_dir / staged_name
    staged_path.write_bytes(file_bytes)
    return staged_path


def index_course_file_bytes(
    pipeline: Any,
    file_bytes: bytes,
    original_filename: str,
    course_id: str,
    uploads_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Validate, stage, and safely index an uploaded course document (.pdf, .docx, .txt, .md)."""
    clean_course_id = normalize_course_id(course_id)
    if not original_filename or not original_filename.strip():
        raise CourseInputValidationError("Uploaded course filename is missing.")

    ext = Path(original_filename).suffix.lower()
    if ext not in {".pdf", ".docx", ".txt", ".md"}:
        raise CourseInputValidationError(
            f"Unsupported course file format '{ext}'. Supported formats: .pdf, .docx, .txt, .md",
            status_code="UNSUPPORTED_FORMAT",
        )
    if not file_bytes:
        raise CourseInputValidationError(
            f"Course document file '{original_filename}' is empty (0 bytes)."
        )

    target_dir = Path(uploads_dir or config.UPLOADS_DIR)
    staged_path = _write_staged_upload(target_dir, original_filename, file_bytes)
    clean_filename = sanitize_filename_component(Path(original_filename).stem) + ext
    final_dest = target_dir / f"{clean_course_id}_{clean_filename}"

    try:
        index_res = pipeline.index_course_document(
            source=staged_path,
            course_id=clean_course_id,
            filename=original_filename,
            is_pasted=False,
        )
        if index_res.get("status") == "rejected":
            raise CourseInputValidationError(
                index_res.get("error") or "Course document rejected by input guardrail.",
                status_code=index_res.get("status_code", "REJECTED"),
            )
        if index_res.get("status") == "warning":
            raise CourseInputValidationError(
                "No extractable chunks could be produced from the course document.",
                status_code="NO_CHUNKS_EXTRACTED",
            )
        staged_path.replace(final_dest)
        return index_res
    finally:
        if staged_path.exists():
            staged_path.unlink(missing_ok=True)


def index_course_pdf_bytes(
    pipeline: Any,
    file_bytes: bytes,
    original_filename: str,
    course_id: str,
    uploads_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Backwards-compatible wrapper for index_course_file_bytes."""
    return index_course_file_bytes(
        pipeline=pipeline,
        file_bytes=file_bytes,
        original_filename=original_filename,
        course_id=course_id,
        uploads_dir=uploads_dir,
    )


def index_course_pasted_text(
    pipeline: Any,
    text: str,
    course_id: str,
) -> Dict[str, Any]:
    """Validate and safely index pasted course content."""
    clean_course_id = normalize_course_id(course_id)
    if not text or not text.strip():
        raise CourseInputValidationError("Pasted course text cannot be empty.")

    index_res = pipeline.index_course_document(
        source=text,
        course_id=clean_course_id,
        filename=f"{clean_course_id}_pasted_content.txt",
        is_pasted=True,
    )
    if index_res.get("status") == "rejected":
        raise CourseInputValidationError(
            index_res.get("error") or "Course text rejected by input guardrail.",
            status_code=index_res.get("status_code", "REJECTED"),
        )
    if index_res.get("status") == "warning":
        raise CourseInputValidationError(
            "No extractable chunks could be produced from the pasted course text.",
            status_code="NO_CHUNKS_EXTRACTED",
        )
    return index_res


def parse_standards_file_bytes(
    pipeline: Any,
    file_bytes: bytes,
    original_filename: str,
    uploads_dir: Optional[Path] = None,
) -> StandardsParseResult:
    """Validate, stage, and parse an uploaded target standards document (.pdf or .docx)."""
    if not original_filename or not original_filename.strip():
        raise StandardsValidationError("Uploaded standards filename is missing.")

    ext = Path(original_filename).suffix.lower()
    if ext not in {".pdf", ".docx"}:
        raise StandardsValidationError(
            f"Unsupported standards file format '{ext or 'unknown'}'. Only PDF (.pdf) and Word (.docx) files are supported.",
            status_code="UNSUPPORTED_FORMAT",
        )
    if not file_bytes:
        raise StandardsValidationError(
            f"Standards document file '{original_filename}' is empty (0 bytes)."
        )

    target_dir = Path(uploads_dir or config.UPLOADS_DIR)
    staged_path = _write_staged_upload(target_dir, original_filename, file_bytes)
    clean_std_filename = sanitize_filename_component(Path(original_filename).stem) + ext
    final_dest = target_dir / f"std_{clean_std_filename}"

    try:
        input_val = validate_course_input(source=staged_path, filename=original_filename, is_pasted=False)
        if not input_val.is_valid:
            raise StandardsValidationError(
                input_val.error_message or "Standards document failed input validation.",
                status_code=input_val.status,
            )

        parse_res: StandardsParseResult = pipeline.parse_standards(
            source=staged_path,
            filename=original_filename,
            is_pasted=False,
        )
        if parse_res.total_parsed == 0 or not parse_res.standards:
            err_detail = (
                parse_res.unparsed_blocks[0].get("error")
                if parse_res.unparsed_blocks and isinstance(parse_res.unparsed_blocks[0], dict)
                else "No valid standards could be extracted from the provided input."
            )
            raise StandardsValidationError(err_detail, status_code="PARSING_FAILED")

        staged_path.replace(final_dest)
        return parse_res
    finally:
        if staged_path.exists():
            staged_path.unlink(missing_ok=True)


def parse_standards_pdf_bytes(
    pipeline: Any,
    file_bytes: bytes,
    original_filename: str,
    uploads_dir: Optional[Path] = None,
) -> StandardsParseResult:
    """Backwards-compatible wrapper for parse_standards_file_bytes."""
    return parse_standards_file_bytes(
        pipeline=pipeline,
        file_bytes=file_bytes,
        original_filename=original_filename,
        uploads_dir=uploads_dir,
    )


def parse_standards_pasted_text(
    pipeline: Any,
    text: str,
) -> StandardsParseResult:
    """Validate and parse pasted standards text."""
    if not text or not text.strip():
        raise StandardsValidationError("Pasted standards text cannot be empty.")

    parse_res: StandardsParseResult = pipeline.parse_standards(
        source=text,
        filename="pasted_standards.txt",
        is_pasted=True,
    )
    if parse_res.total_parsed == 0 or not parse_res.standards:
        err_detail = (
            parse_res.unparsed_blocks[0].get("error")
            if parse_res.unparsed_blocks and isinstance(parse_res.unparsed_blocks[0], dict)
            else "No valid standards could be extracted from the provided text."
        )
        raise StandardsValidationError(err_detail, status_code="PARSING_FAILED")
    return parse_res


def _normalize_standards_dicts(
    standards: List[Any],
) -> List[Dict[str, Any]]:
    """Validate and normalize standard items into dictionaries for LangGraph execution."""
    if not standards:
        raise StandardsValidationError("At least one target standard is required for analysis.")
    normalized: List[Dict[str, Any]] = []
    for idx, item in enumerate(standards):
        try:
            if isinstance(item, StandardRecord):
                normalized.append(item.model_dump())
            elif isinstance(item, dict):
                rec = StandardRecord.model_validate(item)
                normalized.append(rec.model_dump())
            else:
                raise TypeError(f"Unsupported standard item type: {type(item).__name__}")
        except Exception as exc:
            raise StandardsValidationError(
                f"Invalid standard record at index {idx}: {exc}",
                status_code="INVALID_STANDARD",
            ) from exc
    return normalized


async def run_and_export_gap_analysis(
    course_id: str,
    active_standards: List[Any],
    pipeline: Any,
    output_dir: Optional[Path] = None,
) -> Tuple[GapAnalysisReport, Dict[str, Path]]:
    """Execute the async 3-agent LangGraph pipeline and export synchronized JSON/CSV reports."""
    clean_course_id = normalize_course_id(course_id)
    normalized_standards = _normalize_standards_dicts(active_standards)

    report = await run_curriculum_gap_analysis(
        course_id=clean_course_id,
        active_standards=normalized_standards,
        pipeline=pipeline,
    )
    export_paths = export_report(report, output_dir=output_dir)
    return report, export_paths


def run_and_export_gap_analysis_sync(
    course_id: str,
    active_standards: List[Any],
    pipeline: Any,
    output_dir: Optional[Path] = None,
) -> Tuple[GapAnalysisReport, Dict[str, Path]]:
    """Synchronous wrapper executing the 3-agent LangGraph pipeline and exporting reports."""
    clean_course_id = normalize_course_id(course_id)
    normalized_standards = _normalize_standards_dicts(active_standards)

    report = run_curriculum_gap_analysis_sync(
        course_id=clean_course_id,
        active_standards=normalized_standards,
        pipeline=pipeline,
    )
    export_paths = export_report(report, output_dir=output_dir)
    return report, export_paths
