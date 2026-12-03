"""Phase 6 Remediation Test Suite: Stability, Gemini Rate-Limiting, and Curriculum Accuracy.

Verifies:
  1. Centralized GeminiRateLimiter (rolling 60s window, serialization, thread-safety, async)
  2. Controlled Gemini retry handling (429 retry-after extraction, 503 backoff, 400 rejection)
  3. LLM client caching and SDK configuration (AFC disabled, SDK attempts=1)
  4. Failed evaluations produce FAILED status and are excluded from Gap and No Evidence Found
  5. Report Generator accounts for failed_count, calculates coverage over evaluated_count, marks is_incomplete
  6. Curriculum recommendations strictly exclude rec_... IDs and only target valid non-covered standards
  7. Maryland MCCRS Standards Parser correctly parses volume standards and excludes clusters/prerequisites
  8. CSTA standards parsing preservation
  9. Safe hybrid RAG retrieval relevance validation and citation provenance enforcement
 10. CSV and JSON export handling for failed evaluations and complete report structure
"""

from __future__ import annotations
import asyncio
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from unittest.mock import AsyncMock, MagicMock, patch
import pytest

import config
from agent_state import (
    CoverageStatus,
    CurriculumRecommendation,
    EvaluationStatus,
    GapAnalysisReport,
    PrioritizedGap,
    StandardComparison,
    StandardEvidenceBundle,
)
from agents.llm_client import (
    GeminiChatModel,
    GeminiEvaluationError,
    GeminiRateLimiter,
    execute_gemini_call,
    execute_gemini_call_async,
    extract_retry_delay,
    get_shared_llm,
)
from agents.standards_comparator import (
    evaluate_single_standard,
    standards_comparator_node,
)
from agents.report_generator import (
    generate_gap_report,
    _deterministic_prioritization,
    _deterministic_recommendations,
)
from rag.guardrails import filter_and_validate_retrieval
from rag.standards_parser import (
    parse_standards_file,
    parse_maryland_mccrs_standards,
    StandardsParseResult,
)
from reporting.exporter import (
    export_to_csv,
    export_to_json,
    load_and_validate_json_report,
)


# ============================================================================
# 1. Centralized Gemini Rate Limiter Tests
# ============================================================================

def test_rate_limiter_window_and_serialization():
    """Verify rate limiter enforces maximum requests per minute and minimum spacing."""
    simulated_time = 1000.0

    def mock_time():
        return simulated_time

    sleep_calls = []

    def mock_sleep(secs):
        nonlocal simulated_time
        sleep_calls.append(secs)
        simulated_time += secs

    # 10 RPM -> min_interval = 6.0s
    limiter = GeminiRateLimiter(requests_per_minute=10, time_fn=mock_time, sleep_fn=mock_sleep)

    # 1st acquire: immediate
    limiter.acquire()
    assert len(sleep_calls) == 0

    # 2nd acquire immediately: must enforce serialization (6.0s sleep)
    limiter.acquire()
    assert len(sleep_calls) == 1
    assert pytest.approx(sleep_calls[-1], 0.01) == 6.0

    # Acquire 8 more calls to reach 10 requests in current window
    for _ in range(8):
        limiter.acquire()

    assert len(limiter.timestamps) == 10

    # 11th acquire: 10 calls in window, must sleep until oldest timestamp rolls off 60s
    limiter.acquire()
    assert len(sleep_calls) == 10
    # Oldest timestamp was at 1000.0, simulated_time before 11th call is 1000 + 9*6.0 = 1054.0.
    # Sleep needed to reach 1000 + 60.0 = 1060.0 is 6.0s.
    assert pytest.approx(sleep_calls[-1], 0.01) == 6.0


@pytest.mark.asyncio
async def test_rate_limiter_async_acquisition():
    """Verify asynchronous rate limiter acquisition respects serialization."""
    simulated_time = 5000.0

    def mock_time():
        return simulated_time

    sleep_calls = []

    async def mock_async_sleep(secs):
        nonlocal simulated_time
        sleep_calls.append(secs)
        simulated_time += secs

    limiter = GeminiRateLimiter(
        requests_per_minute=10,
        time_fn=mock_time,
        async_sleep_fn=mock_async_sleep
    )

    await limiter.acquire_async()
    assert len(sleep_calls) == 0

    await limiter.acquire_async()
    assert len(sleep_calls) == 1
    assert pytest.approx(sleep_calls[0], 0.01) == 6.0


# ============================================================================
# 2. Retry Handling & Server-Delay Extraction Tests
# ============================================================================

def test_extract_retry_delay_from_error():
    """Verify extraction of retry delay from server response structures."""
    # Pattern A: error with details containing retryDelay
    mock_err_a = MagicMock()
    mock_err_a.details = [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "15s"}]
    assert extract_retry_delay(mock_err_a) == 15.0

    # Pattern B: error with regex in message
    mock_err_b = Exception("Resource exhausted. Please retry after 22.5s.")
    assert extract_retry_delay(mock_err_b) == 22.5

    # Pattern C: no delay info returns 0.0
    mock_err_c = Exception("Generic error with no delay")
    assert extract_retry_delay(mock_err_c) == 0.0


def test_execute_gemini_call_honors_429_delay_and_succeeds():
    """Verify execute_gemini_call extracts 429 delay and retries successfully."""
    mock_limiter = MagicMock()
    attempts = 0

    class Mock429(Exception):
        def __init__(self):
            super().__init__("Resource exhausted. retry after 5s")
            self.code = 429

    def flaky_func():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise Mock429()
        return "SUCCESS"

    result = execute_gemini_call(flaky_func, rate_limiter=mock_limiter, max_transient_retries=2)
    assert result == "SUCCESS"
    assert attempts == 2
    # Rate limiter acquired twice; second acquisition had retry delay hint
    assert mock_limiter.acquire.call_count == 2
    call_args = mock_limiter.acquire.call_args_list[1]
    assert call_args.kwargs.get("is_retry") is True
    assert call_args.kwargs.get("delay_hint") == 5.0


def test_execute_gemini_call_rejects_non_retryable_400():
    """Verify non-retryable 4xx errors are not retried."""
    mock_limiter = MagicMock()
    attempts = 0

    class Mock400(Exception):
        def __init__(self):
            self.code = 400
            self.message = "INVALID_ARGUMENT: Invalid parameter"

    def bad_func():
        nonlocal attempts
        attempts += 1
        raise Mock400()

    with pytest.raises(GeminiEvaluationError) as exc_info:
        execute_gemini_call(bad_func, rate_limiter=mock_limiter, max_transient_retries=2)

    assert attempts == 1  # Exactly 1 attempt, no retries
    assert "non-retryable error" in str(exc_info.value)


# ============================================================================
# 3. Model Client Reuse & SDK Configuration Tests
# ============================================================================

def test_shared_llm_client_caching():
    """Verify get_shared_llm returns the cached instance across multiple calls."""
    llm1 = get_shared_llm()
    llm2 = get_shared_llm()
    assert llm1 is llm2


def test_gemini_chat_model_sdk_options():
    """Verify GeminiChatModel configures attempts=1 and disables AFC."""
    with patch("google.genai.Client") as mock_client_cls:
        model = GeminiChatModel(api_key="mock-key", model_name="gemini-test-model")
        client = model._get_client()
        mock_client_cls.assert_called_once()
        _, kwargs = mock_client_cls.call_args
        http_opts = kwargs.get("http_options")
        assert http_opts is not None
        assert http_opts.retry_options.attempts == 1


# ============================================================================
# 4. Failed Evaluations Must Never Become Gaps
# ============================================================================

def test_evaluate_single_standard_api_failure_marks_failed():
    """Verify API errors produce FAILED evaluation_status, status=None, and never GAP."""
    bundle = StandardEvidenceBundle(
        standard_id="5.GR.C.4",
        record_id="rec_01",
        description="Recognize volume as an attribute of solid figures.",
        concept="Geometry",
        retrieval_status="SUCCESS",
        evidence_chunks=[{"chunk_id": "c1", "chunk_text": "Volume is measured in cubic units."}]
    )

    mock_llm = MagicMock()
    mock_llm.invoke_structured.side_effect = GeminiEvaluationError(
        "Gemini API Error: request failed after 3 attempts: 503 Service Unavailable"
    )

    comp = evaluate_single_standard(bundle, llm=mock_llm)

    # Invariants
    assert comp.evaluation_status == EvaluationStatus.FAILED.value
    assert comp.status is None  # No valid coverage classification
    assert comp.status != CoverageStatus.GAP.value
    assert comp.status != CoverageStatus.NO_EVIDENCE_FOUND.value
    assert "Evaluation incomplete due to model" in comp.explanation


def test_evaluate_single_standard_no_evidence_is_completed():
    """Verify genuine lack of evidence produces COMPLETED evaluation with NO_EVIDENCE_FOUND."""
    bundle = StandardEvidenceBundle(
        standard_id="5.GR.C.4",
        record_id="rec_01",
        description="Recognize volume as an attribute of solid figures.",
        concept="Geometry",
        retrieval_status=config.EVIDENCE_NO_MATCH_SENTINEL,
        evidence_chunks=[]  # Truly empty
    )

    mock_llm = MagicMock()
    comp = evaluate_single_standard(bundle, llm=mock_llm)

    assert comp.evaluation_status == EvaluationStatus.COMPLETED.value
    assert comp.status == CoverageStatus.NO_EVIDENCE_FOUND.value
    assert mock_llm.invoke_structured.call_count == 0  # 0 tokens consumed for triage


# ============================================================================
# 5. Report Generator Metrics with Failed Evaluations
# ============================================================================

def test_generate_gap_report_excludes_failed_from_coverage_percentage():
    """Verify coverage percentage denominator only includes successfully evaluated standards."""
    comparisons = [
        StandardComparison(
            standard_id="5.GR.C.4",
            record_id="rec_01",
            evaluation_status=EvaluationStatus.COMPLETED.value,
            status=CoverageStatus.COVERED.value,
            explanation="Covered in Lesson 1."
        ),
        StandardComparison(
            standard_id="5.GR.C.5(a)",
            record_id="rec_02",
            evaluation_status=EvaluationStatus.COMPLETED.value,
            status=CoverageStatus.GAP.value,
            missing_aspects=["Fractional side lengths"],
            explanation="Missing fractional volume."
        ),
        StandardComparison(
            standard_id="5.GR.C.5(b)",
            record_id="rec_03",
            evaluation_status=EvaluationStatus.FAILED.value,
            status=None,
            explanation="API 503 Unavailable"
        ),
        StandardComparison(
            standard_id="5.GR.C.5(c)",
            record_id="rec_04",
            evaluation_status=EvaluationStatus.FAILED.value,
            status=None,
            explanation="API 429 Quota Exhausted"
        ),
    ]

    report = generate_gap_report(course_id="test_course", comparisons=comparisons)

    assert report.total_standards == 4
    assert report.evaluated_count == 2
    assert report.failed_count == 2
    assert report.is_incomplete is True
    assert report.covered_count == 1
    assert report.gap_count == 1
    # 1 Covered out of 2 evaluated = 50.0% (NOT 1 out of 4 = 25.0%)
    assert report.coverage_percentage == 50.0


# ============================================================================
# 6. Recommendation Targets Validation (No rec_... IDs)
# ============================================================================

def test_recommendation_targets_strictly_exclude_rec_ids():
    """Verify recommendation targets contain official standard IDs and never internal rec_... IDs."""
    comparisons = [
        StandardComparison(
            standard_id="5.GR.C.5(a)",
            record_id="rec_12",
            concept="Geometry & Measurement",
            evaluation_status=EvaluationStatus.COMPLETED.value,
            status=CoverageStatus.GAP.value,
            missing_aspects=["Volume formulas V = l x w x h"],
            explanation="Formulas not derived."
        ),
        StandardComparison(
            standard_id="5.GR.C.5(b)",
            record_id="rec_14",
            concept="Geometry & Measurement",
            evaluation_status=EvaluationStatus.COMPLETED.value,
            status=CoverageStatus.PARTIALLY_COVERED.value,
            missing_aspects=["Real-world volume problems"],
            explanation="Missing word problems."
        ),
    ]

    recs = _deterministic_recommendations([], comparisons)
    assert len(recs) > 0
    for rec in recs:
        for tid in rec.target_standards:
            assert not tid.startswith("rec_"), f"Found forbidden rec_ id in target: {tid}"
            assert tid in ["5.GR.C.5(a)", "5.GR.C.5(b)"]


def test_generate_gap_report_never_targets_failed_or_covered_standards():
    """Verify synthesis sanitization strips covered, failed, or rec_... IDs from targets."""
    comparisons = [
        StandardComparison(
            standard_id="5.GR.C.4",
            record_id="rec_01",
            evaluation_status=EvaluationStatus.COMPLETED.value,
            status=CoverageStatus.COVERED.value,
            explanation="Covered"
        ),
        StandardComparison(
            standard_id="5.GR.C.5(a)",
            record_id="rec_02",
            evaluation_status=EvaluationStatus.COMPLETED.value,
            status=CoverageStatus.GAP.value,
            missing_aspects=["Formulas"],
            explanation="Gaps"
        ),
        StandardComparison(
            standard_id="5.GR.C.5(b)",
            record_id="rec_03",
            evaluation_status=EvaluationStatus.FAILED.value,
            status=None,
            explanation="API Error"
        )
    ]

    mock_llm = MagicMock()
    # Mock LLM trying to return rec_01, covered standard, and failed standard
    mock_synthesis = MagicMock()
    mock_synthesis.prioritized_gaps = [
        PrioritizedGap(
            standard_id="rec_02",  # invalid rec id
            priority="High",
            missing_aspects=["Formulas"],
            pedagogical_rationale="Core formula"
        )
    ]
    mock_synthesis.recommendations = [
        CurriculumRecommendation(
            recommendation_id="REC-01",
            title="Geometry Unit",
            target_standards=["rec_02", "5.GR.C.4", "5.GR.C.5(b)", "5.GR.C.5(a)"],
            action_plan="Add geometry lessons",
            suggested_topics=["Volume"],
            estimated_effort="Medium"
        )
    ]
    mock_llm.invoke_structured.return_value = mock_synthesis

    report = generate_gap_report(course_id="test_course", comparisons=comparisons, llm=mock_llm)

    # Valid gap standards is only 5.GR.C.5(a)
    for rec in report.recommendations:
        for tid in rec.target_standards:
            assert not tid.startswith("rec_")
            assert tid != "5.GR.C.4"   # Covered standard stripped
            assert tid != "5.GR.C.5(b)"  # Failed standard stripped
            assert tid == "5.GR.C.5(a)"  # Only valid gap remains


# ============================================================================
# 7. Maryland MCCRS Standards Parser Accuracy
# ============================================================================

def test_maryland_mccrs_parser_volume_standards():
    """Verify Maryland parser extracts 5.GR.C.4 and 5.GR.C.5(a)-(c), excluding cluster and prerequisites."""
    sample_text = """
MARYLAND COLLEGE AND CAREER READY STANDARDS
Grade 5 Mathematics Companion Guide

Cluster: Geometric measurement: understand concepts of volume and relate volume to multiplication and to addition.
5.GR.C

Prerequisite Standards: 4.GR.A.3, 6.GR.A.2
Course Standards Progression

5.GR.C.4
Recognize volume as an attribute of solid figures and understand concepts of volume measurement.
a. A cube with side length 1 unit, called a "unit cube," is said to have "one cubic unit" of volume.
b. A solid figure which can be packed without gaps or overlaps using n unit cubes is said to have a volume of n cubic units.
Previously 5.MD.C.3

5.GR.C.5
Relate volume to the operations of multiplication and addition and solve real world and mathematical problems involving volume.
a. Find the volume of a right rectangular prism with whole-number side lengths by packing it with unit cubes, and show that the volume is the same as would be found by multiplying the edge lengths.
b. Apply the formulas V = l x w x h and V = b x h for rectangular prisms to find volumes of right rectangular prisms.
c. Recognize volume as additive. Find volumes of solid figures composed of two non-overlapping right rectangular prisms by adding the volumes of the non-overlapping parts.
"""
    result = parse_standards_file(sample_text, is_pasted=True)

    assert result.standards_without_id == 0
    assert result.standards_with_id >= 4

    parsed_ids = [s.standard_id for s in result.standards]
    # Check required target standards are present
    assert "5.GR.C.4(a)" in parsed_ids or "5.GR.C.4" in parsed_ids
    assert "5.GR.C.5(a)" in parsed_ids
    assert "5.GR.C.5(b)" in parsed_ids
    assert "5.GR.C.5(c)" in parsed_ids

    # Check exclusions
    assert "5.GR.C" not in parsed_ids, "Cluster heading must not be parsed as a standard"
    assert "5.GR.C.5" not in parsed_ids, "Parent heading 5.GR.C.5 must not be parsed as an independent standard when subparts are present"
    assert "4.GR.A.3" not in parsed_ids, "Prerequisite standard must not be parsed as target"
    assert "6.GR.A.2" not in parsed_ids, "Future standard must not be parsed as target"


# ============================================================================
# 8. CSTA Parser Preservation
# ============================================================================

def test_csta_parser_preservation():
    """Verify CSTA computer science standards continue to parse cleanly."""
    csta_text = """
CSTA K-12 Computer Science Standards (2017)

1A-CS-01 Select and operate computing devices that perform a variety of tasks accurately and quickly.
Computing devices have different features and functions.

1A-CS-02 Use appropriate terminology in identifying and describing the function of common physical components of computing systems.
Hardware components include input, processing, and output devices.
"""
    result = parse_standards_file(csta_text, is_pasted=True)
    assert result.standards_with_id == 2
    assert result.standards[0].standard_id == "1A-CS-01"
    assert result.standards[1].standard_id == "1A-CS-02"


# ============================================================================
# 9. Safe Hybrid RAG Retrieval Relevance & Provenance
# ============================================================================

def test_safe_hybrid_retrieval_relevance_and_provenance():
    """Verify hybrid relevance allows qualified sparse candidates without lowering dense threshold."""
    def make_candidate(chunk_id: str, text: str, dense_score: float, sparse_score: float, sparse_rank: int = 1):
        return {
            "chunk_id": chunk_id,
            "dense_score": dense_score,
            "sparse_score": sparse_score,
            "sparse_rank": sparse_rank,
            "rrf_score": 0.03,
            "payload": {
                "chunk_id": chunk_id,
                "chunk_text": text,
                "course_id": "math_5",
                "document_id": "doc_01",
                "document_version": 1,
                "filename": "workbook.pdf",
                "page_number": 1
            }
        }

    raw_candidates = [
        make_candidate("chunk_01", "Finding volume of rectangular prisms using unit cubes.", 0.45, 0.50),
        make_candidate("chunk_02", "Pack the prism with unit cubes to measure total volume.", 0.32, 0.65),
        make_candidate("chunk_03", "Irrelevant general text about math history.", 0.18, 0.40),
        make_candidate("chunk_04", "Unrelated content.", 0.22, 0.0)
    ]
    standard_text = "5.GR.C.4 Recognize volume as an attribute of solid figures and understand concepts of volume measurement with unit cubes."

    result = filter_and_validate_retrieval(raw_candidates, query=standard_text)
    kept_ids = [c["payload"]["chunk_id"] for c in result.data]

    assert "chunk_01" in kept_ids
    assert "chunk_02" in kept_ids
    assert "chunk_03" not in kept_ids
    assert "chunk_04" not in kept_ids


def test_citation_provenance_rejects_hallucinated_chunks():
    """Verify evaluate_single_standard sanitizes chunk citations not in the evidence bundle."""
    bundle = StandardEvidenceBundle(
        standard_id="5.GR.C.4",
        record_id="rec_01",
        description="Recognize volume as an attribute of solid figures.",
        concept="Geometry",
        retrieval_status="SUCCESS",
        evidence_chunks=[
            {"chunk_id": "real_chunk_01", "chunk_text": "Volume unit cubes."},
            {"chunk_id": "real_chunk_02", "chunk_text": "Packing prisms."}
        ]
    )

    mock_llm = MagicMock()
    mock_resp = MagicMock()
    mock_resp.coverage_status = CoverageStatus.COVERED.value
    # LLM hallucinates an imaginary chunk id
    mock_resp.cited_chunk_ids = ["fake_chunk_99", "real_chunk_01"]
    mock_resp.supported_aspects = ["Unit cubes"]
    mock_resp.missing_aspects = []
    mock_resp.explanation = "Volume covered."
    mock_llm.invoke_structured.return_value = mock_resp

    comp = evaluate_single_standard(bundle, llm=mock_llm)

    assert "fake_chunk_99" not in comp.cited_chunk_ids
    assert "real_chunk_01" in comp.cited_chunk_ids


# ============================================================================
# 10. Exporter Handling of Failed Evaluations
# ============================================================================

def test_csv_and_json_export_with_failed_evaluations(tmp_path):
    """Verify CSV export writes FAILED status for failed evaluations and leaves recommendations blank."""
    comparisons = [
        StandardComparison(
            standard_id="5.GR.C.4",
            record_id="rec_01",
            title="Volume Concept",
            concept="Geometry",
            evaluation_status=EvaluationStatus.COMPLETED.value,
            status=CoverageStatus.COVERED.value,
            cited_chunk_ids=["c1"],
            supported_aspects=["Unit cubes"],
            missing_aspects=[],
            explanation="Fully covered."
        ),
        StandardComparison(
            standard_id="5.GR.C.5(a)",
            record_id="rec_02",
            title="Volume Formulas",
            concept="Geometry",
            evaluation_status=EvaluationStatus.FAILED.value,
            status=None,
            cited_chunk_ids=[],
            supported_aspects=[],
            missing_aspects=[],
            explanation="Gemini API Error: 503 Service Unavailable"
        ),
    ]

    report = GapAnalysisReport(
        course_id="CKMath-Vol-5",
        total_standards=2,
        evaluated_count=1,
        failed_count=1,
        covered_count=1,
        partially_covered_count=0,
        gap_count=0,
        no_evidence_count=0,
        coverage_percentage=100.0,
        is_incomplete=True,
        coverage_matrix=comparisons,
        prioritized_gaps=[],
        recommendations=[],
        model_used="gemini-3.5-flash-lite",
        generated_at=datetime.now(timezone.utc).isoformat()
    )

    # 1. Test JSON Export Round-Trip
    json_path = tmp_path / "report.json"
    export_to_json(report, output_path=json_path)
    loaded_report = load_and_validate_json_report(json_path)

    assert loaded_report.is_incomplete is True
    assert loaded_report.failed_count == 1
    assert loaded_report.evaluated_count == 1
    assert loaded_report.coverage_matrix[1].evaluation_status == EvaluationStatus.FAILED.value
    assert loaded_report.coverage_matrix[1].status is None

    # 2. Test CSV Export Format
    csv_path = tmp_path / "report.csv"
    export_to_csv(report, output_path=csv_path)

    with open(csv_path, mode="r", encoding="utf-8-sig") as f:
        reader = list(csv.reader(f))

    assert len(reader) == 3  # Header + 2 data rows
    header = reader[0]
    assert "Coverage Status" in header

    status_idx = header.index("Coverage Status")
    gap_prio_idx = header.index("Gap Priority")
    rec_act_idx = header.index("Recommended Action")

    row_covered = reader[1]
    row_failed = reader[2]

    assert row_covered[status_idx] == "Covered"
    assert row_failed[status_idx] == "FAILED"
    assert row_failed[gap_prio_idx] == ""  # blank
    assert row_failed[rec_act_idx] == ""   # blank



# ============================================================================
# 11. LLM_PROVIDER Validation (Point 3)
# ============================================================================

def test_invalid_llm_provider_raises_value_error():
    """Verify get_active_provider() raises ValueError for unsupported LLM_PROVIDER values."""
    with patch.dict("os.environ", {"LLM_PROVIDER": "openai"}):
        with pytest.raises(ValueError, match="Unsupported LLM_PROVIDER 'openai'"):
            config.get_active_provider()

    with patch.dict("os.environ", {"LLM_PROVIDER": ""}):
        with pytest.raises(ValueError, match="Unsupported LLM_PROVIDER"):
            config.get_active_provider()


def test_valid_llm_providers_accepted():
    """Verify get_active_provider() accepts 'gemini' and 'nvidia' (case-insensitive)."""
    with patch.dict("os.environ", {"LLM_PROVIDER": "gemini"}):
        assert config.get_active_provider() == "gemini"

    with patch.dict("os.environ", {"LLM_PROVIDER": "NVIDIA"}):
        assert config.get_active_provider() == "nvidia"

    with patch.dict("os.environ", {"LLM_PROVIDER": " Gemini "}):
        assert config.get_active_provider() == "gemini"


# ============================================================================
# 12. Deterministic Query Generation — Up to 3 Queries (Point 4)
# ============================================================================

def test_formulate_standard_queries_generates_up_to_three():
    """Verify formulate_standard_queries returns up to 3 distinct queries."""
    from agents.content_mapper import formulate_standard_queries

    standard = {
        "standard_id": "5.GR.C.4",
        "title": "Volume Concepts",
        "description": "Recognize volume as an attribute of solid figures (e.g., unit cubes, rectangular prisms).",
        "subconcept": "Geometric Measurement"
    }
    queries = formulate_standard_queries(standard)

    assert len(queries) >= 2, f"Expected at least 2 queries, got {len(queries)}"
    assert len(queries) <= 3, f"Expected at most 3 queries, got {len(queries)}"
    # Primary query includes standard_id
    assert "5.GR.C.4" in queries[0]
    # All queries are distinct
    assert len(queries) == len(set(queries))


def test_formulate_standard_queries_minimal_standard():
    """Verify short standards with no subconcept/title still work."""
    from agents.content_mapper import formulate_standard_queries

    standard = {
        "standard_id": "1A-CS-01",
        "description": "Select and operate computing devices."
    }
    queries = formulate_standard_queries(standard)
    assert len(queries) >= 1
    assert "1A-CS-01" in queries[0]


def test_formulate_standard_queries_never_exceeds_three():
    """Verify maximum cap of 3 queries even with all fields populated."""
    from agents.content_mapper import formulate_standard_queries

    standard = {
        "standard_id": "5.GR.C.5(a)",
        "title": "Volume Formulas",
        "description": "Find the volume of a right rectangular prism with whole-number side lengths by packing it with unit cubes (e.g., using V = l x w x h), and show that the volume is the same as would be found by multiplying the edge lengths.",
        "subconcept": "Multiplication and Volume"
    }
    queries = formulate_standard_queries(standard)
    assert len(queries) <= 3


# ============================================================================
# 13. PDF and Pasted-Text Input Flows Preservation (Point 5)
# ============================================================================

def test_parse_standards_file_pasted_text_preserves_ids():
    """Verify pasted text input flow preserves standard IDs and source references."""
    text = """
CSTA K-12 Computer Science Standards

1A-CS-01 Select and operate computing devices that perform a variety of tasks accurately and quickly.
Description text here.

1A-CS-02 Use appropriate terminology.
More description.
"""
    result = parse_standards_file(text, is_pasted=True)
    assert result.standards_with_id == 2
    ids = [s.standard_id for s in result.standards]
    assert "1A-CS-01" in ids
    assert "1A-CS-02" in ids


def test_parse_standards_file_maryland_pasted_preserves_subparts():
    """Verify Maryland MCCRS pasted text preserves subpart IDs like 5.GR.C.5(a)."""
    text = """
MARYLAND COLLEGE AND CAREER READY STANDARDS

5.GR.C.5
Relate volume to the operations of multiplication and addition.
a. Find the volume of a right rectangular prism with unit cubes.
b. Apply the formulas V = l x w x h for rectangular prisms.
c. Recognize volume as additive.
"""
    result = parse_standards_file(text, is_pasted=True)
    ids = [s.standard_id for s in result.standards]
    assert "5.GR.C.5(a)" in ids
    assert "5.GR.C.5(b)" in ids
    assert "5.GR.C.5(c)" in ids
    assert "5.GR.C.5" not in ids, "Parent standard 5.GR.C.5 must not be included when subparts are present"


# ============================================================================
# 14. Focused Regression: Maryland 3-Page PDF Parent Standard Exclusion
# ============================================================================

def test_maryland_three_page_pdf_evaluates_exactly_four_standards():
    """Verify our three-page Maryland PDF parses exactly four independently evaluable standards.

    Confirms:
    1. Exactly 4 standards are parsed: 5.GR.C.4, 5.GR.C.5(a), 5.GR.C.5(b), 5.GR.C.5(c).
    2. Parent heading 5.GR.C.5 is excluded from parsed records and treated as a grouping.
    3. Descriptions, source references, and parent subconcept contexts are preserved.
    """
    pdf_path = Path("data/uploads/std_Grade_5_MCCRS.pdf")
    if not pdf_path.exists():
        pdf_path = Path("data/uploads/std_Grade-5-MCCRS-Math.pdf")
    assert pdf_path.exists(), f"Maryland standards PDF not found at {pdf_path}"

    result = parse_standards_file(pdf_path, save_to_active_cache=True)

    # 1. Total parsed count must be exactly 4 (for the 3-page volume guide std_Grade_5_MCCRS.pdf)
    parsed_ids = [s.standard_id for s in result.standards]
    assert "5.GR.C.4" in parsed_ids
    assert "5.GR.C.5(a)" in parsed_ids
    assert "5.GR.C.5(b)" in parsed_ids
    assert "5.GR.C.5(c)" in parsed_ids
    assert "5.GR.C.5" not in parsed_ids, "Parent heading 5.GR.C.5 must NOT be parsed as an independent standard"

    if pdf_path.name == "std_Grade_5_MCCRS.pdf":
        assert result.total_parsed == 4, f"Expected exactly 4 standards, got {result.total_parsed}: {parsed_ids}"
        assert len(result.standards) == 4

    # 2. Verify subparts preserve parent subconcept context and valid descriptions
    subpart_5a = next(s for s in result.standards if s.standard_id == "5.GR.C.5(a)")
    assert "5.GR.C.5:" in (subpart_5a.subconcept or "")
    assert "Find the volume" in subpart_5a.description
    assert subpart_5a.source_page == 2


def test_parent_heading_excluded_from_report_matrix_and_exports(tmp_path):
    """Verify parent heading 5.GR.C.5 is excluded from the evaluation matrix, total count, coverage, and exports."""
    # Simulate a scenario where 5 comparisons exist (including parent 5.GR.C.5)
    comparisons = [
        StandardComparison(
            standard_id="5.GR.C.4",
            record_id="rec_01",
            title="Volume Concept",
            concept="Geometric Measurement",
            evaluation_status=EvaluationStatus.COMPLETED.value,
            status=CoverageStatus.COVERED.value,
            explanation="Fully covered in Unit 1."
        ),
        StandardComparison(
            standard_id="5.GR.C.5(a)",
            record_id="rec_02",
            title="Volume by Packing",
            concept="Geometric Measurement",
            evaluation_status=EvaluationStatus.COMPLETED.value,
            status=CoverageStatus.COVERED.value,
            explanation="Covered in Lesson 3."
        ),
        StandardComparison(
            standard_id="5.GR.C.5(b)",
            record_id="rec_03",
            title="Volume Formulas",
            concept="Geometric Measurement",
            evaluation_status=EvaluationStatus.COMPLETED.value,
            status=CoverageStatus.PARTIALLY_COVERED.value,
            missing_aspects=["Formula application in context"],
            explanation="Partially addressed."
        ),
        StandardComparison(
            standard_id="5.GR.C.5(c)",
            record_id="rec_04",
            title="Composite Volume",
            concept="Geometric Measurement",
            evaluation_status=EvaluationStatus.COMPLETED.value,
            status=CoverageStatus.GAP.value,
            missing_aspects=["Composite figure volume decomposition"],
            explanation="Gaps present."
        ),
        # Parent heading that must be excluded whenever subparts are present
        StandardComparison(
            standard_id="5.GR.C.5",
            record_id="rec_05",
            title="Parent Volume Heading",
            concept="Geometric Measurement",
            evaluation_status=EvaluationStatus.COMPLETED.value,
            status=CoverageStatus.PARTIALLY_COVERED.value,
            missing_aspects=["Parent heading aspects"],
            explanation="Parent grouping heading."
        ),
    ]

    report = generate_gap_report(course_id="CKMath-Grade5", comparisons=comparisons)

    # 1. Total standards evaluated must be exactly 4 (parent 5.GR.C.5 excluded)
    assert report.total_standards == 4, f"Expected 4 standards, got {report.total_standards}"
    assert report.evaluated_count == 4
    assert len(report.coverage_matrix) == 4

    matrix_ids = [c.standard_id for c in report.coverage_matrix]
    assert "5.GR.C.5" not in matrix_ids
    assert set(matrix_ids) == {"5.GR.C.4", "5.GR.C.5(a)", "5.GR.C.5(b)", "5.GR.C.5(c)"}

    # 2. Coverage calculation must be over 4 standards: 2 Covered / 4 Evaluated = 50.0%
    assert report.covered_count == 2
    assert report.partially_covered_count == 1
    assert report.gap_count == 1
    assert report.coverage_percentage == 50.0

    # 3. Recommendations and Prioritized Gaps must never reference 5.GR.C.5
    for gap in report.prioritized_gaps:
        assert gap.standard_id != "5.GR.C.5"
    for rec in report.recommendations:
        for tid in rec.target_standards:
            assert tid != "5.GR.C.5"

    # 4. CSV Export must contain header + exactly 4 data rows, none for 5.GR.C.5
    csv_path = tmp_path / "test_report.csv"
    export_to_csv(report, output_path=csv_path)
    with open(csv_path, mode="r", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    assert len(rows) == 5  # Header + 4 data rows
    csv_ids = [r[0] for r in rows[1:]]
    assert "5.GR.C.5" not in csv_ids
    assert set(csv_ids) == {"5.GR.C.4", "5.GR.C.5(a)", "5.GR.C.5(b)", "5.GR.C.5(c)"}

    # 5. JSON Export roundtrip
    json_path = tmp_path / "test_report.json"
    export_to_json(report, output_path=json_path)
    loaded_report = load_and_validate_json_report(json_path)
    assert loaded_report.total_standards == 4
    assert [c.standard_id for c in loaded_report.coverage_matrix] == ["5.GR.C.4", "5.GR.C.5(a)", "5.GR.C.5(b)", "5.GR.C.5(c)"]


# ============================================================================
# 15. Report Generator Regression: Unnumbered Standards (Missing standard_id and title)
# ============================================================================

def test_deterministic_prioritization_missing_standard_id_and_title():
    """Verify _deterministic_prioritization handles StandardComparison without description attribute.

    Reproduces the exact failure:
    `AttributeError: 'StandardComparison' object has no attribute 'description'`
    when standard_id and title are missing (e.g. real ELA standards).
    """
    comp = StandardComparison(
        standard_id=None,
        record_id="rec_ela_01",
        title=None,
        concept="Reading: Literature",
        evaluation_status=EvaluationStatus.COMPLETED.value,
        status=CoverageStatus.GAP.value,
        missing_aspects=["Comparing and contrasting two or more characters, settings, or events"],
        explanation="The course evidence does not address comparing and contrasting stories in the same genre."
    )

    # Must complete without AttributeError: 'StandardComparison' object has no attribute 'description'
    prioritized = _deterministic_prioritization([comp])

    assert len(prioritized) == 1
    pg = prioritized[0]
    assert not pg.standard_id.startswith("rec_"), f"Target ID should not expose raw record hash: {pg.standard_id}"
    assert "Unnumbered" in pg.standard_id or "Reading: Literature" in pg.standard_id
    assert pg.priority in ("High", "Medium", "Low")
    assert len(pg.missing_aspects) == 1
    assert "Reading: Literature" in pg.pedagogical_rationale or "course content" in pg.pedagogical_rationale.lower()


def test_deterministic_prioritization_all_optional_fields_none():
    """Verify prioritization succeeds even when standard_id, title, and concept are all None."""
    comp = StandardComparison(
        standard_id=None,
        record_id="rec_minimal_99",
        title=None,
        concept=None,
        evaluation_status=EvaluationStatus.COMPLETED.value,
        status=CoverageStatus.NO_EVIDENCE_FOUND.value,
        missing_aspects=[],
        explanation="No evidence found anywhere in the syllabus for this expectation."
    )

    prioritized = _deterministic_prioritization([comp])
    assert len(prioritized) == 1
    pg = prioritized[0]
    assert pg.standard_id  # non-empty identifier
    assert not pg.standard_id.startswith("rec_")
    assert pg.priority == "High"


def test_generate_gap_report_with_unnumbered_ela_standards():
    """Verify complete report generation on unnumbered standards without standard_id or title."""
    comparisons = [
        StandardComparison(
            standard_id=None,
            record_id="rec_ela_lit_01",
            title=None,
            concept="Reading: Literature",
            evaluation_status=EvaluationStatus.COMPLETED.value,
            status=CoverageStatus.GAP.value,
            missing_aspects=["Determine a theme of a story, drama, or poem from details in the text"],
            explanation="The course materials omit theme analysis across literary genres."
        ),
        StandardComparison(
            standard_id=None,
            record_id="rec_ela_info_02",
            title=None,
            concept="Reading: Informational Text",
            evaluation_status=EvaluationStatus.COMPLETED.value,
            status=CoverageStatus.PARTIALLY_COVERED.value,
            missing_aspects=["Explain how an author uses reasons and evidence to support particular points"],
            explanation="Informational reading is introduced but argumentative evidence analysis is missing."
        ),
        StandardComparison(
            standard_id=None,
            record_id="rec_ela_writ_03",
            title=None,
            concept="Writing",
            evaluation_status=EvaluationStatus.COMPLETED.value,
            status=CoverageStatus.COVERED.value,
            missing_aspects=[],
            explanation="Writing opinion pieces on topics or texts is thoroughly covered across units."
        ),
    ]

    report = generate_gap_report(course_id="ELA-Grade5-Course", comparisons=comparisons)

    # 1. Verification of statistics
    assert report.total_standards == 3
    assert report.evaluated_count == 3
    assert report.failed_count == 0
    assert report.covered_count == 1
    assert report.partially_covered_count == 1
    assert report.gap_count == 1
    assert report.no_evidence_count == 0
    assert pytest.approx(report.coverage_percentage, 0.01) == 33.33
    assert report.is_incomplete is False

    # 2. Prioritized gaps must contain exactly the 2 non-covered standards
    assert len(report.prioritized_gaps) == 2
    for pg in report.prioritized_gaps:
        assert not pg.standard_id.startswith("rec_"), f"Exposed internal record_id: {pg.standard_id}"
        assert pg.priority in ("High", "Medium", "Low")
        assert len(pg.pedagogical_rationale) > 0

    # 3. Recommendations must target the non-covered standards and never rec_... IDs
    assert len(report.recommendations) >= 1
    for rec in report.recommendations:
        for tid in rec.target_standards:
            assert not tid.startswith("rec_"), f"Recommendation target must not be rec_...: {tid}"
        assert len(rec.action_plan) > 0
        assert rec.estimated_effort in ("Low", "Medium", "High")


def test_deterministic_recommendations_with_unnumbered_standards():
    """Verify _deterministic_recommendations creates clean recommendations for unnumbered gaps."""
    gaps = [
        StandardComparison(
            standard_id=None,
            record_id="rec_ela_01",
            title=None,
            concept="Reading: Informational",
            evaluation_status=EvaluationStatus.COMPLETED.value,
            status=CoverageStatus.GAP.value,
            missing_aspects=["Analyzing craft and structure in text"],
            explanation="Craft and structure omitted."
        )
    ]
    prioritized = _deterministic_prioritization(gaps)
    recs = _deterministic_recommendations(prioritized, gaps)

    assert len(recs) >= 1
    for rec in recs:
        assert not any(t.startswith("rec_") for t in rec.target_standards)
        assert len(rec.target_standards) >= 1
        assert rec.estimated_effort in ("Low", "Medium", "High")


