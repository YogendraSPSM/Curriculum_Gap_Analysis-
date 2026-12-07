"""Shared curriculum gap analysis orchestration services for FastAPI and Streamlit."""

from services.curriculum_service import (
    CourseInputValidationError,
    StandardsValidationError,
    index_course_pasted_text,
    index_course_pdf_bytes,
    normalize_course_id,
    parse_standards_pasted_text,
    parse_standards_pdf_bytes,
    run_and_export_gap_analysis,
    run_and_export_gap_analysis_sync,
)

__all__ = [
    "CourseInputValidationError",
    "StandardsValidationError",
    "index_course_pasted_text",
    "index_course_pdf_bytes",
    "normalize_course_id",
    "parse_standards_pasted_text",
    "parse_standards_pdf_bytes",
    "run_and_export_gap_analysis",
    "run_and_export_gap_analysis_sync",
]
