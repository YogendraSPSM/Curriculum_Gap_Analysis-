"""Export and Reporting Layer for Atlas Project 8 (Phase 5).

Converts validated GapAnalysisReport instances produced by Phase 4 into:
  1. Complete, lossless JSON report files (with round-trip validation).
  2. Structured detailed CSV report files (strictly 1 data row per standard,
     14 explicit columns, structured JSON-encoded multi-value cells, utf-8-sig encoding).

Generates exactly two files per completed analysis into data/reports/.
"""

from __future__ import annotations
import csv
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple, Union

import config
from agent_state import (
    CurriculumRecommendation,
    GapAnalysisReport,
    PrioritizedGap,
    StandardComparison,
)

logger = logging.getLogger(__name__)

# Exact 14 columns mandated for the detailed CSV report
CSV_COLUMNS: List[str] = [
    "Standard ID",
    "Record ID",
    "Standard Title",
    "Concept",
    "Coverage Status",
    "Explanation",
    "Supporting Evidence Chunks",
    "Supported Aspects",
    "Missing Aspects",
    "Gap Priority",
    "Pedagogical Rationale",
    "Recommended Action",
    "Suggested Topics",
    "Estimated Effort",
]


def sanitize_filename_component(text: str) -> str:
    """Sanitize strings for safe filesystem usage on Windows and POSIX."""
    if not text:
        return "unnamed"
    # Replace characters illegal in Windows filenames: \ / : * ? " < > | and spaces
    sanitized = re.sub(r'[\/\\:\*\?"<>\|\s]+', '_', text.strip())
    # Strip leading/trailing underscores and dots
    sanitized = sanitized.strip('_.')
    return sanitized or "unnamed"


def generate_report_filename(
    course_id: str,
    extension: str,
    timestamp: Optional[datetime] = None
) -> str:
    """Generate a predictable, sanitized report filename with timestamp.

    Format: <sanitized_course_id>_gap_report_<YYYYMMDD_HHMMSS>.<ext>
    """
    clean_course = sanitize_filename_component(course_id)
    ext = extension.lstrip(".")
    ts = timestamp or datetime.now(timezone.utc)
    ts_str = ts.strftime("%Y%m%d_%H%M%S")
    return f"{clean_course}_gap_report_{ts_str}.{ext}"


def resolve_output_path(
    output_path: Optional[Union[str, Path]],
    course_id: str,
    extension: str,
    directory: Optional[Path] = None,
    timestamp: Optional[datetime] = None,
    overwrite: bool = False
) -> Path:
    """Resolve and validate the destination file path, handling collisions safely."""
    target_dir = Path(directory or config.REPORTS_DIR)
    target_dir.mkdir(parents=True, exist_ok=True)

    if output_path is not None:
        resolved = Path(output_path)
        resolved.parent.mkdir(parents=True, exist_ok=True)
    else:
        filename = generate_report_filename(course_id, extension, timestamp=timestamp)
        resolved = target_dir / filename

    if resolved.exists() and not overwrite:
        # Prevent accidental collision by appending an incrementing sequence number
        stem = resolved.stem
        ext = resolved.suffix
        counter = 1
        while resolved.exists():
            resolved = resolved.parent / f"{stem}_{counter}{ext}"
            counter += 1

    return resolved


def match_gap_for_standard(
    comp: StandardComparison,
    gaps: List[PrioritizedGap]
) -> Optional[PrioritizedGap]:
    """Find the prioritized gap record matching a standard by official ID or record ID."""
    for g in gaps:
        if comp.standard_id and g.standard_id == comp.standard_id:
            return g
        if g.standard_id == comp.record_id:
            return g
    return None


def match_recommendations_for_standard(
    comp: StandardComparison,
    recommendations: List[CurriculumRecommendation]
) -> List[CurriculumRecommendation]:
    """Find all recommendations that target this standard by official ID or record ID."""
    matched = []
    for r in recommendations:
        targets = r.target_standards or []
        if comp.standard_id and comp.standard_id in targets:
            matched.append(r)
        elif comp.record_id in targets:
            matched.append(r)
    return matched


def export_to_json(
    report: Union[GapAnalysisReport, Dict[str, Any]],
    output_path: Optional[Union[str, Path]] = None,
    indent: int = 2,
    overwrite: bool = False,
    timestamp: Optional[datetime] = None
) -> Path:
    """Export a complete GapAnalysisReport to a formatted JSON file.

    Preserves every field and nested structure. Guaranteed to be loadable
    and validatable back into a GapAnalysisReport model instance.
    """
    if isinstance(report, dict):
        report_obj = GapAnalysisReport.model_validate(report)
    elif isinstance(report, GapAnalysisReport):
        report_obj = report
    else:
        raise TypeError(f"Expected GapAnalysisReport or dict, got {type(report).__name__}")

    dest_path = resolve_output_path(
        output_path=output_path,
        course_id=report_obj.course_id,
        extension="json",
        timestamp=timestamp,
        overwrite=overwrite
    )

    json_str = report_obj.model_dump_json(indent=indent)
    dest_path.write_text(json_str, encoding="utf-8")
    logger.info(f"Exported JSON report to '{dest_path}' ({dest_path.stat().st_size} bytes)")
    return dest_path


def load_and_validate_json_report(filepath: Union[str, Path]) -> GapAnalysisReport:
    """Load an exported JSON file and validate it against the GapAnalysisReport Pydantic schema."""
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"Report file not found: {path}")

    content = path.read_text(encoding="utf-8")
    return GapAnalysisReport.model_validate_json(content)


def export_to_csv(
    report: Union[GapAnalysisReport, Dict[str, Any]],
    output_path: Optional[Union[str, Path]] = None,
    overwrite: bool = False,
    timestamp: Optional[datetime] = None
) -> Path:
    """Export standard-by-standard evaluations into a detailed CSV report file.

    Strict Invariants:
      1. Starts directly with the column header row (NO preceding comments/metadata banner).
      2. Exactly one data row per standard (preserves record count and avoids inflation).
      3. Multi-valued fields and complex recommendations are structured as JSON-encoded arrays
         inside individual cells, keeping all recommendation attributes together without ambiguity.
      4. Written with utf-8-sig encoding for seamless opening in Microsoft Excel.
    """
    if isinstance(report, dict):
        report_obj = GapAnalysisReport.model_validate(report)
    elif isinstance(report, GapAnalysisReport):
        report_obj = report
    else:
        raise TypeError(f"Expected GapAnalysisReport or dict, got {type(report).__name__}")

    dest_path = resolve_output_path(
        output_path=output_path,
        course_id=report_obj.course_id,
        extension="csv",
        timestamp=timestamp,
        overwrite=overwrite
    )

    prioritized_gaps = report_obj.prioritized_gaps or []
    recommendations = report_obj.recommendations or []

    with open(dest_path, mode="w", newline="", encoding="utf-8-sig") as csv_file:
        writer = csv.writer(csv_file, quoting=csv.QUOTE_MINIMAL)

        # 1. Write the mandatory 14-column header directly
        writer.writerow(CSV_COLUMNS)

        # 2. Write exactly one row per standard comparison
        for comp in report_obj.coverage_matrix:
            # A. Identification & Basics
            std_id = comp.standard_id or ""
            rec_id = comp.record_id
            title = comp.title or ""
            concept = comp.concept or ""
            eval_status = getattr(comp, "evaluation_status", "COMPLETED")

            if eval_status == "FAILED":
                status = "FAILED"
                explanation = comp.explanation or "Evaluation incomplete due to model or API error"
                evidence_chunks_json = json.dumps([], ensure_ascii=False)
                supported_aspects_json = json.dumps([], ensure_ascii=False)
                missing_aspects_json = json.dumps([], ensure_ascii=False)
                gap_priority = ""
                pedagogical_rationale = ""
                recommended_action_cell = ""
                suggested_topics_cell = ""
                estimated_effort_cell = ""
            else:
                status = comp.status or ""
                explanation = comp.explanation

                # B. Multi-valued Evidence & Aspects (JSON-encoded arrays)
                evidence_chunks_json = json.dumps(comp.cited_chunk_ids or [], ensure_ascii=False)
                supported_aspects_json = json.dumps(comp.supported_aspects or [], ensure_ascii=False)
                missing_aspects_json = json.dumps(comp.missing_aspects or [], ensure_ascii=False)

                # C. Gap Priority & Rationale Matching
                matched_gap = match_gap_for_standard(comp, prioritized_gaps)
                if matched_gap:
                    gap_priority = matched_gap.priority
                    pedagogical_rationale = matched_gap.pedagogical_rationale
                else:
                    gap_priority = ""
                    pedagogical_rationale = ""

                # D. Structured Recommendation Matching
                matched_recs = match_recommendations_for_standard(comp, recommendations)
                if not matched_recs:
                    recommended_action_cell = ""
                    suggested_topics_cell = ""
                    estimated_effort_cell = ""
                else:
                    # Keep each recommendation's ID, title, action plan, topics, and effort
                    # together in a structured JSON-encoded array
                    rec_payload = [
                        {
                            "recommendation_id": r.recommendation_id,
                            "title": r.title,
                            "action_plan": r.action_plan,
                            "suggested_topics": r.suggested_topics or [],
                            "estimated_effort": r.estimated_effort
                        }
                        for r in matched_recs
                    ]
                    recommended_action_cell = json.dumps(rec_payload, ensure_ascii=False)

                    if len(matched_recs) == 1:
                        suggested_topics_cell = json.dumps(matched_recs[0].suggested_topics or [], ensure_ascii=False)
                        estimated_effort_cell = matched_recs[0].estimated_effort
                    else:
                        # Multi-recommendations mapping
                        topics_by_rec = {r.recommendation_id: (r.suggested_topics or []) for r in matched_recs}
                        effort_by_rec = {r.recommendation_id: r.estimated_effort for r in matched_recs}
                        suggested_topics_cell = json.dumps(topics_by_rec, ensure_ascii=False)
                        estimated_effort_cell = json.dumps(effort_by_rec, ensure_ascii=False)

            row = [
                std_id,
                rec_id,
                title,
                concept,
                status,
                explanation,
                evidence_chunks_json,
                supported_aspects_json,
                missing_aspects_json,
                gap_priority,
                pedagogical_rationale,
                recommended_action_cell,
                suggested_topics_cell,
                estimated_effort_cell,
            ]
            writer.writerow(row)

    logger.info(f"Exported CSV report to '{dest_path}' ({len(report_obj.coverage_matrix)} standards)")
    return dest_path


def export_report(
    report: Union[GapAnalysisReport, Dict[str, Any]],
    output_dir: Optional[Union[str, Path]] = None,
    overwrite: bool = False
) -> Dict[str, Path]:
    """Generate both required output files (JSON and CSV) sharing a synchronized timestamp.

    Returns:
        dict: {"json": Path(...), "csv": Path(...)}
    """
    if isinstance(report, dict):
        report_obj = GapAnalysisReport.model_validate(report)
    elif isinstance(report, GapAnalysisReport):
        report_obj = report
    else:
        raise TypeError(f"Expected GapAnalysisReport or dict, got {type(report).__name__}")

    # Synchronize timestamp so both output files share the exact same basename timestamp
    now = datetime.now(timezone.utc)
    target_dir = Path(output_dir or config.REPORTS_DIR)
    target_dir.mkdir(parents=True, exist_ok=True)

    json_path = export_to_json(
        report=report_obj,
        output_path=target_dir / generate_report_filename(report_obj.course_id, "json", timestamp=now),
        overwrite=overwrite,
        timestamp=now
    )

    csv_path = export_to_csv(
        report=report_obj,
        output_path=target_dir / generate_report_filename(report_obj.course_id, "csv", timestamp=now),
        overwrite=overwrite,
        timestamp=now
    )

    return {
        "json": json_path,
        "csv": csv_path
    }

