"""Phase 5 Test Suite: Export and Reporting Layer.

Verifies:
  1. Complete JSON export preserving all nested fields
  2. JSON round-trip deserialization & Pydantic validation
  3. CSV column headers and strict 1-row-per-standard invariant
  4. Correct recommendation-to-standard mapping
  5. Multiple recommendations targeting a single standard (structured JSON)
  6. Multiple evidence chunks and supported/missing aspects
  7. Missing optional fields (None standard_id, None title, None concept)
  8. Unicode encoding (utf-8-sig), commas, quotes, and newlines
  9. Filename sanitization and collision prevention
 10. Complete export generation (exactly 2 files with synchronized timestamp)
"""

from __future__ import annotations
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import pytest
from typing import List

from agent_state import (
    CoverageStatus,
    CurriculumRecommendation,
    GapAnalysisReport,
    PrioritizedGap,
    StandardComparison,
)
from reporting.exporter import (
    CSV_COLUMNS,
    export_report,
    export_to_csv,
    export_to_json,
    generate_report_filename,
    load_and_validate_json_report,
    match_gap_for_standard,
    match_recommendations_for_standard,
    resolve_output_path,
    sanitize_filename_component,
)


@pytest.fixture
def sample_report() -> GapAnalysisReport:
    """Fixture providing a rich, realistic GapAnalysisReport covering all 4 coverage statuses."""
    comparisons = [
        # 1. Fully Covered standard with multiple chunks and aspects
        StandardComparison(
            standard_id="1B-AP-10",
            record_id="rec_ap_10",
            title="Variables & Assignment",
            concept="Algorithms & Programming",
            status=CoverageStatus.COVERED.value,
            explanation="Course thoroughly teaches variables and state assignment across modules 1 and 2.",
            supported_aspects=["Variable declaration", "Value mutation", "Naming conventions"],
            missing_aspects=[],
            cited_chunk_ids=["chk_01", "chk_02"]
        ),
        # 2. Partially Covered standard targeted by multiple recommendations
        StandardComparison(
            standard_id="1B-AP-15",
            record_id="rec_ap_15",
            title="Iteration & Loops",
            concept="Algorithms & Programming",
            status=CoverageStatus.PARTIALLY_COVERED.value,
            explanation="Introduces while loops, but condition handling and boundary testing are missing.",
            supported_aspects=["While loops"],
            missing_aspects=["Nested loops", "Termination conditions"],
            cited_chunk_ids=["chk_03"]
        ),
        # 3. Gap standard with None standard_id and None title (internal record_id matching)
        StandardComparison(
            standard_id=None,
            record_id="rec_quantum_01",
            title=None,
            concept=None,
            status=CoverageStatus.GAP.value,
            explanation="Quantum circuits are briefly mentioned without practical algorithmic examples.",
            supported_aspects=[],
            missing_aspects=["Qubit manipulation", "Superposition principles"],
            cited_chunk_ids=["chk_04"]
        ),
        # 4. No Evidence Found standard with zero chunks
        StandardComparison(
            standard_id="1B-CS-02",
            record_id="rec_cs_02",
            title="Hardware & Peripherals",
            concept="Computing Systems",
            status=CoverageStatus.NO_EVIDENCE_FOUND.value,
            explanation="No evidence found in course material. Topic is completely omitted.",
            supported_aspects=[],
            missing_aspects=["Hardware components", "Input/output devices"],
            cited_chunk_ids=[]
        )
    ]

    gaps = [
        PrioritizedGap(
            standard_id="1B-AP-15",
            priority="Medium",
            missing_aspects=["Nested loops", "Termination conditions"],
            pedagogical_rationale="Core iterative concepts partially taught; needs boundary exercises."
        ),
        PrioritizedGap(
            standard_id="rec_quantum_01",
            priority="Low",
            missing_aspects=["Qubit manipulation", "Superposition principles"],
            pedagogical_rationale="Specialized topic beyond core introductory expectations."
        ),
        PrioritizedGap(
            standard_id="1B-CS-02",
            priority="High",
            missing_aspects=["Hardware components", "Input/output devices"],
            pedagogical_rationale="Complete omission of fundamental physical computing architecture."
        )
    ]

    recommendations = [
        CurriculumRecommendation(
            recommendation_id="REC-01",
            title="Loop Practice Labs",
            target_standards=["1B-AP-15"],
            action_plan="Create 3 hands-on loop lab exercises with auto-graded unit tests.",
            suggested_topics=["While loops", "Loop counters", "Infinite loop prevention"],
            estimated_effort="Medium"
        ),
        CurriculumRecommendation(
            recommendation_id="REC-02",
            title="Advanced Control Structures",
            target_standards=["1B-AP-15", "rec_quantum_01"],
            action_plan="Add modular unit on state machines and non-linear control flow.",
            suggested_topics=["State machines", "Control flow branches"],
            estimated_effort="High"
        ),
        CurriculumRecommendation(
            recommendation_id="REC-03",
            title="Hardware Fundamentals",
            target_standards=["1B-CS-02"],
            action_plan="Introduce computing components and internal devices through an interactive tear-down lab.",
            suggested_topics=["CPU", "Memory", "Storage", "Peripherals"],
            estimated_effort="High"
        )
    ]

    return GapAnalysisReport(
        course_id="Intro-CS_101",
        total_standards=4,
        covered_count=1,
        partially_covered_count=1,
        gap_count=1,
        no_evidence_count=1,
        coverage_percentage=25.0,
        coverage_matrix=comparisons,
        prioritized_gaps=gaps,
        recommendations=recommendations,
        model_used="nvidia/nemotron-3-ultra-550b-a55b",
        generated_at="2026-11-11T12:00:00Z"
    )


# ============================================================================
# Test 1: Complete JSON export
# ============================================================================
def test_json_export_structure_and_completeness(sample_report, tmp_path):
    """Verify complete JSON export preserving all top-level metrics and nested structures."""
    json_path = export_to_json(sample_report, output_path=tmp_path / "report.json")
    assert json_path.is_file()

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Top-level fields
    assert data["course_id"] == "Intro-CS_101"
    assert data["total_standards"] == 4
    assert data["covered_count"] == 1
    assert data["partially_covered_count"] == 1
    assert data["gap_count"] == 1
    assert data["no_evidence_count"] == 1
    assert data["coverage_percentage"] == 25.0
    assert data["model_used"] == "nvidia/nemotron-3-ultra-550b-a55b"
    assert data["generated_at"] == "2026-11-11T12:00:00Z"

    # Nested structures
    assert len(data["coverage_matrix"]) == 4
    assert len(data["prioritized_gaps"]) == 3
    assert len(data["recommendations"]) == 3


# ============================================================================
# Test 2: JSON round-trip validation
# ============================================================================
def test_json_roundtrip_validation(sample_report, tmp_path):
    """Verify exported JSON can be read back and validated without data loss."""
    json_path = export_to_json(sample_report, output_path=tmp_path / "roundtrip.json")
    restored = load_and_validate_json_report(json_path)

    assert isinstance(restored, GapAnalysisReport)
    assert restored.model_dump() == sample_report.model_dump()
    assert restored.coverage_matrix[2].standard_id is None
    assert restored.coverage_matrix[2].record_id == "rec_quantum_01"


# ============================================================================
# Test 3: CSV headers and exactly one row per standard
# ============================================================================
def test_csv_headers_and_row_count(sample_report, tmp_path):
    """Verify CSV starts directly with column headers and has strictly 1 row per standard."""
    csv_path = export_to_csv(sample_report, output_path=tmp_path / "report.csv")
    assert csv_path.is_file()

    with open(csv_path, mode="r", encoding="utf-8-sig", newline="") as f:
        reader = list(csv.reader(f))

    # 1. Header row verification (must start on row 0 without metadata banner)
    assert reader[0] == CSV_COLUMNS
    assert len(reader[0]) == 14

    # 2. Strict Invariant: Exactly one row per standard (4 standards = 4 rows + 1 header = 5 total rows)
    assert len(reader) == 5


# ============================================================================
# Test 4: Recommendation-to-standard mapping
# ============================================================================
def test_csv_recommendation_mapping(sample_report, tmp_path):
    """Verify recommendations are correctly mapped to targeted standards and absent from non-targeted."""
    csv_path = export_to_csv(sample_report, output_path=tmp_path / "recs.csv")

    with open(csv_path, mode="r", encoding="utf-8-sig", newline="") as f:
        reader = list(csv.DictReader(f))

    # Row for 1B-CS-02: Targeted by REC-03
    row_cs = next(r for r in reader if r["Standard ID"] == "1B-CS-02")
    assert "REC-03" in row_cs["Recommended Action"]
    assert "Hardware Fundamentals" in row_cs["Recommended Action"]
    assert "CPU" in row_cs["Suggested Topics"]
    assert row_cs["Estimated Effort"] == "High"

    # Row for 1B-AP-10 (Covered): No recommendations
    row_covered = next(r for r in reader if r["Standard ID"] == "1B-AP-10")
    assert row_covered["Recommended Action"] == ""
    assert row_covered["Suggested Topics"] == ""
    assert row_covered["Estimated Effort"] == ""
    assert row_covered["Gap Priority"] == ""


# ============================================================================
# Test 5: Multiple recommendations targeting one standard
# ============================================================================
def test_csv_multiple_recommendations_targeting_one_standard(sample_report, tmp_path):
    """Verify multiple recommendations on one standard preserve structured attributes together."""
    csv_path = export_to_csv(sample_report, output_path=tmp_path / "multi_recs.csv")

    with open(csv_path, mode="r", encoding="utf-8-sig", newline="") as f:
        reader = list(csv.DictReader(f))

    row_loops = next(r for r in reader if r["Standard ID"] == "1B-AP-15")

    # Recommended Action must be a valid JSON-encoded array containing both REC-01 and REC-02
    actions = json.loads(row_loops["Recommended Action"])
    assert isinstance(actions, list)
    assert len(actions) == 2

    rec_ids = [a["recommendation_id"] for a in actions]
    assert "REC-01" in rec_ids
    assert "REC-02" in rec_ids

    # Each recommendation object must preserve its specific action plan and topics together
    rec1 = next(a for a in actions if a["recommendation_id"] == "REC-01")
    assert rec1["title"] == "Loop Practice Labs"
    assert "While loops" in rec1["suggested_topics"]
    assert rec1["estimated_effort"] == "Medium"

    rec2 = next(a for a in actions if a["recommendation_id"] == "REC-02")
    assert rec2["title"] == "Advanced Control Structures"
    assert "State machines" in rec2["suggested_topics"]
    assert rec2["estimated_effort"] == "High"

    # Suggested Topics and Estimated Effort cells must also map by recommendation ID
    topics_dict = json.loads(row_loops["Suggested Topics"])
    assert "REC-01" in topics_dict and "REC-02" in topics_dict
    assert "While loops" in topics_dict["REC-01"]
    assert "State machines" in topics_dict["REC-02"]


# ============================================================================
# Test 6: Multiple evidence chunks and aspects
# ============================================================================
def test_csv_multiple_evidence_chunks_and_aspects(sample_report, tmp_path):
    """Verify multi-valued chunks and aspects are encoded as valid JSON arrays."""
    csv_path = export_to_csv(sample_report, output_path=tmp_path / "chunks.csv")

    with open(csv_path, mode="r", encoding="utf-8-sig", newline="") as f:
        reader = list(csv.DictReader(f))

    row_covered = next(r for r in reader if r["Standard ID"] == "1B-AP-10")

    chunks = json.loads(row_covered["Supporting Evidence Chunks"])
    assert chunks == ["chk_01", "chk_02"]

    supported = json.loads(row_covered["Supported Aspects"])
    assert supported == ["Variable declaration", "Value mutation", "Naming conventions"]

    missing = json.loads(row_covered["Missing Aspects"])
    assert missing == []


# ============================================================================
# Test 7: Missing optional standard IDs and titles
# ============================================================================
def test_csv_missing_optional_standard_ids_and_titles(sample_report, tmp_path):
    """Verify standards with None standard_id or None title export safely and match via record_id."""
    csv_path = export_to_csv(sample_report, output_path=tmp_path / "optional_fields.csv")

    with open(csv_path, mode="r", encoding="utf-8-sig", newline="") as f:
        reader = list(csv.DictReader(f))

    row_quantum = next(r for r in reader if r["Record ID"] == "rec_quantum_01")

    # None fields exported as empty strings
    assert row_quantum["Standard ID"] == ""
    assert row_quantum["Standard Title"] == ""
    assert row_quantum["Concept"] == ""

    # Gap priority and rationale matched via record_id
    assert row_quantum["Gap Priority"] == "Low"
    assert "Specialized topic" in row_quantum["Pedagogical Rationale"]

    # Recommendation REC-02 matched via record_id
    assert "REC-02" in row_quantum["Recommended Action"]


# ============================================================================
# Test 8: Unicode, commas, quotation marks, and newlines
# ============================================================================
def test_special_characters_and_encoding(tmp_path):
    """Verify commas, quotes, newlines, and Unicode characters survive CSV round-trip intact."""
    special_report = GapAnalysisReport(
        course_id="Special_Characters_Course",
        total_standards=1,
        covered_count=0,
        partially_covered_count=1,
        gap_count=0,
        no_evidence_count=0,
        coverage_percentage=0.0,
        coverage_matrix=[
            StandardComparison(
                standard_id="SPEC-01",
                record_id="rec_spec_01",
                title="Special Symbols: “Quotes”, Commas, & Em—Dash",
                concept="Design & Ethics",
                status="Partially Covered",
                explanation="Line 1 with comma, and \"nested quotes\".\nLine 2 with em—dash and Greek: λ, π, Σ.",
                supported_aspects=["Aspect with, comma", "Aspect with \"quotes\""],
                missing_aspects=["Aspect with\nnewline"],
                cited_chunk_ids=["chk_spec_01"]
            )
        ],
        prioritized_gaps=[
            PrioritizedGap(
                standard_id="SPEC-01",
                priority="Medium",
                missing_aspects=["Aspect with\nnewline"],
                pedagogical_rationale="Rationale with \"quotes\" and, commas."
            )
        ],
        recommendations=[
            CurriculumRecommendation(
                recommendation_id="REC-SPEC",
                title="Handle “Quotes” & Commas",
                target_standards=["SPEC-01"],
                action_plan="Step 1: Test commas,\nStep 2: Test \"quotes\".",
                suggested_topics=["Topic 1, with comma", "Topic 2 — em-dash"],
                estimated_effort="Low"
            )
        ],
        model_used="nvidia/nemotron-3-ultra-550b-a55b",
        generated_at="2026-11-11T12:00:00Z"
    )

    csv_path = export_to_csv(special_report, output_path=tmp_path / "special.csv")

    with open(csv_path, mode="r", encoding="utf-8-sig", newline="") as f:
        reader = list(csv.DictReader(f))

    assert len(reader) == 1
    row = reader[0]
    assert row["Standard ID"] == "SPEC-01"
    assert "“Quotes”" in row["Standard Title"]
    assert "Line 1 with comma, and \"nested quotes\"." in row["Explanation"]
    assert "em—dash" in row["Explanation"]
    assert "λ, π, Σ" in row["Explanation"]


# ============================================================================
# Test 9: Filename sanitization and collision prevention
# ============================================================================
def test_filename_sanitization_and_collision_prevention(sample_report, tmp_path):
    """Verify filename sanitization removes illegal Windows characters and collisions are handled."""
    # 1. Sanitization
    dirty_name = 'Intro/CS: 101* "Course"? <Advanced>|Section'
    clean = sanitize_filename_component(dirty_name)
    assert "/" not in clean and "\\" not in clean and ":" not in clean
    assert "*" not in clean and "?" not in clean and '"' not in clean
    assert "<" not in clean and ">" not in clean and "|" not in clean
    assert clean == "Intro_CS_101_Course_Advanced_Section"

    # 2. Collision handling
    fixed_time = datetime(2026, 11, 11, 10, 30, 0, tzinfo=timezone.utc)
    path1 = export_to_json(sample_report, output_path=None, timestamp=fixed_time, overwrite=False)
    path2 = export_to_json(sample_report, output_path=None, timestamp=fixed_time, overwrite=False)

    assert path1 != path2
    assert path1.exists() and path2.exists()
    assert "_1.json" in path2.name

    # Clean up test generated files
    path1.unlink(missing_ok=True)
    path2.unlink(missing_ok=True)


# ============================================================================
# Test 10: Complete export generation (exactly 2 files with synchronized timestamp)
# ============================================================================
def test_export_report_cohesive_generation(sample_report, tmp_path):
    """Verify export_report generates exactly two files (JSON and CSV) sharing a synchronized timestamp."""
    result = export_report(sample_report, output_dir=tmp_path)

    assert "json" in result and "csv" in result
    json_path = result["json"]
    csv_path = result["csv"]

    assert json_path.is_file()
    assert csv_path.is_file()

    # Synchronized base timestamp check
    assert json_path.stem == csv_path.stem

    # Exactly 2 files in target directory
    all_files = list(tmp_path.glob("*"))
    assert len(all_files) == 2

