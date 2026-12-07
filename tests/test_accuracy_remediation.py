"""Regression tests for critical accuracy fixes H1-H6 in Atlas Curriculum Gap Analysis.

Covers:
  H1: Exact coverage status mapping (never 'Not Covered' -> 'Covered'; malformed -> FAILED)
  H2: Unstructured LLM fallback (never Partially Covered; unsupported formats -> FAILED; no fabricated citations)
  H3: Citation validation (only retrieved chunk IDs; no first-2 fallback; empty valid citations -> FAILED)
  H4: Course isolation & document versioning (no Intro-CS-101 default; deterministic doc_id; non-destructive replacement; duplicate detection)
  H5: Subject-agnostic guardrails & recommendations (no CS templates or Grade 5 Math keywords)
  H6: Strict MCP response handling (only SUCCESS / NO_RELEVANT_EVIDENCE_FOUND; RAW_TEXT/EMPTY_RESPONSE/malformed -> technical error)
  Integration: Grade 5 ELA and Grade 5 Math examples from Inputs/ with cross-course isolation and failed-vs-gap separation.
"""

from __future__ import annotations

import inspect
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

import config
from agent_state import (
    CoverageStatus,
    EvaluationStatus,
    StandardComparison,
    StandardEvidenceBundle,
)
from agents.content_mapper import map_course_content
from agents.report_generator import (
    _deterministic_prioritization,
    _deterministic_recommendations,
    generate_gap_report,
)
from agents.standards_comparator import (
    LLMComparisonResponse,
    evaluate_single_standard,
)
from agents_graph import run_curriculum_gap_analysis
from mcp_integration.client import AtlasMCPClient
from rag.document_utils import extract_document_content
from rag.guardrails import filter_and_validate_retrieval
from rag.indexer import CourseIndexer
from rag.rag_pipeline import AtlasRAGPipeline
from rag.standards_parser import StandardRecord, parse_standards_file


def _make_evidence_bundle(
    standard_id: str = "STD-01",
    record_id: str = "rec_01",
    concept: str = "Reading: Informational Text",
    description: str = "Quote accurately from a text when explaining what the text says explicitly.",
    chunk_ids: tuple[str, ...] = ("chunk_a", "chunk_b", "chunk_c"),
) -> StandardEvidenceBundle:
    chunks = [
        {
            "chunk_id": cid,
            "course_id": "course_test",
            "document_id": "doc_test",
            "document_version": 1,
            "filename": "curriculum.pdf",
            "page_number": idx + 1,
            "section_heading": f"Lesson {idx + 1}",
            "chunk_text": f"Evidence passage {cid} demonstrating explicit textual quoting and analysis.",
        }
        for idx, cid in enumerate(chunk_ids)
    ]
    return StandardEvidenceBundle(
        standard_id=standard_id,
        record_id=record_id,
        concept=concept,
        description=description,
        retrieval_status="SUCCESS",
        evidence_chunks=chunks,
    )


# ============================================================================
# H1: Status Mapping Accuracy
# ============================================================================

@pytest.mark.parametrize(
    "raw_status,expected_status",
    [
        ("Covered", CoverageStatus.COVERED.value),
        ("Partially Covered", CoverageStatus.PARTIALLY_COVERED.value),
        ("Gap", CoverageStatus.GAP.value),
        ("No Evidence Found", CoverageStatus.NO_EVIDENCE_FOUND.value),
        ("  Covered  ", CoverageStatus.COVERED.value),
    ],
)
def test_h1_exact_supported_statuses_accepted(raw_status: str, expected_status: str):
    bundle = _make_evidence_bundle()
    mock_llm = MagicMock()
    mock_llm.invoke_structured.return_value = LLMComparisonResponse(
        standard_id="STD-01",
        status=raw_status,
        explanation="Evaluated against retrieved lesson evidence.",
        supported_aspects=["Text evidence"],
        missing_aspects=[],
        cited_chunk_ids=["chunk_a"],
    )

    comp = evaluate_single_standard(bundle, llm=mock_llm)
    assert comp.evaluation_status == EvaluationStatus.COMPLETED.value
    assert comp.status == expected_status


@pytest.mark.parametrize(
    "bad_status",
    [
        "Not Covered",
        "not covered",
        "Uncovered",
        "Partial",
        "No Gap",
        "Missing",
        "Unknown",
        "Invalid Status",
        "",
        "   ",
        None,
        123,
    ],
)
def test_h1_malformed_or_unknown_status_becomes_failed_not_covered_or_no_evidence(bad_status):
    """'Not Covered' must never map to Covered; unknown/malformed statuses must become FAILED."""
    bundle = _make_evidence_bundle()
    mock_llm = MagicMock()
    mock_llm.invoke_structured.return_value = SimpleNamespace(
        status=bad_status,
        explanation="Model output with unsupported status.",
        supported_aspects=["Something"],
        missing_aspects=[],
        cited_chunk_ids=["chunk_a"],
    )

    comp = evaluate_single_standard(bundle, llm=mock_llm)

    assert comp.evaluation_status == EvaluationStatus.FAILED.value
    assert comp.status is None
    assert comp.status != CoverageStatus.COVERED.value
    assert comp.status != CoverageStatus.NO_EVIDENCE_FOUND.value
    assert comp.cited_chunk_ids == []
    assert "unsupported or malformed coverage status" in comp.explanation.lower()


def test_h1_failed_status_remains_separate_from_gaps_in_report():
    comparisons = [
        StandardComparison(
            standard_id="RI.5.1",
            record_id="rec_1",
            concept="Reading",
            evaluation_status=EvaluationStatus.COMPLETED.value,
            status=CoverageStatus.COVERED.value,
            explanation="Covered in Lesson 1.",
            cited_chunk_ids=["chunk_a"],
        ),
        StandardComparison(
            standard_id="RI.5.2",
            record_id="rec_2",
            concept="Reading",
            evaluation_status=EvaluationStatus.COMPLETED.value,
            status=CoverageStatus.GAP.value,
            missing_aspects=["Main idea synthesis"],
            explanation="Only tangential mention.",
            cited_chunk_ids=["chunk_b"],
        ),
        StandardComparison(
            standard_id="RI.5.3",
            record_id="rec_3",
            concept="Reading",
            evaluation_status=EvaluationStatus.FAILED.value,
            status=None,
            explanation="Model returned unsupported status 'Not Covered'.",
            cited_chunk_ids=[],
        ),
    ]

    report = generate_gap_report(course_id="ELA-Test", comparisons=comparisons)
    assert report.total_standards == 3
    assert report.evaluated_count == 2
    assert report.failed_count == 1
    assert report.covered_count == 1
    assert report.gap_count == 1
    assert report.no_evidence_count == 0
    assert report.is_incomplete is True
    assert report.coverage_percentage == 50.0
    assert [g.standard_id for g in report.prioritized_gaps] == ["RI.5.2"]
    for rec in report.recommendations:
        assert "RI.5.3" not in rec.target_standards
        assert "RI.5.1" not in rec.target_standards


# ============================================================================
# H2: Unstructured LLM Fallback
# ============================================================================

def test_h2_unstructured_llm_text_response_marked_failed_with_no_citations():
    """Models without invoke_structured returning prose must never be classified as Partially Covered."""
    bundle = _make_evidence_bundle()

    class UnstructuredOnlyModel:
        def invoke(self, messages):
            return SimpleNamespace(content="The syllabus partially addresses quoting from text in Lesson 1.")

    comp = evaluate_single_standard(bundle, llm=UnstructuredOnlyModel())

    assert comp.evaluation_status == EvaluationStatus.FAILED.value
    assert comp.status is None
    assert comp.status != CoverageStatus.PARTIALLY_COVERED.value
    assert comp.cited_chunk_ids == []
    assert "unstructured or unsupported response" in comp.explanation.lower()


def test_h2_non_text_or_invalid_payload_marked_failed():
    bundle = _make_evidence_bundle()

    class NonTextModel:
        def invoke(self, messages):
            return SimpleNamespace(content=None)

    comp = evaluate_single_standard(bundle, llm=NonTextModel())
    assert comp.evaluation_status == EvaluationStatus.FAILED.value
    assert comp.status is None
    assert comp.cited_chunk_ids == []

    mock_structured = MagicMock()
    mock_structured.invoke_structured.return_value = "raw unstructured string"
    comp2 = evaluate_single_standard(bundle, llm=mock_structured)
    assert comp2.evaluation_status == EvaluationStatus.FAILED.value
    assert comp2.status is None
    assert comp2.cited_chunk_ids == []


def test_h2_base_model_returning_valid_structured_json_is_validated():
    bundle = _make_evidence_bundle()

    class StructuredJsonInvokeModel:
        def invoke(self, messages):
            return SimpleNamespace(
                content=(
                    '{"standard_id": "STD-01", "status": "Covered", '
                    '"explanation": "Explicit quoting taught in Lesson 1.", '
                    '"supported_aspects": ["Explicit quoting"], "missing_aspects": [], '
                    '"cited_chunk_ids": ["chunk_b"]}'
                )
            )

    comp = evaluate_single_standard(bundle, llm=StructuredJsonInvokeModel())
    assert comp.evaluation_status == EvaluationStatus.COMPLETED.value
    assert comp.status == CoverageStatus.COVERED.value
    assert comp.cited_chunk_ids == ["chunk_b"]


# ============================================================================
# H3: Citation Provenance Validation
# ============================================================================

def test_h3_hallucinated_only_citations_fail_without_first_two_fallback():
    """If only fabricated chunk IDs are returned, do not fall back to first 2 chunks; mark FAILED."""
    bundle = _make_evidence_bundle(chunk_ids=("real_c1", "real_c2", "real_c3"))
    mock_llm = MagicMock()
    mock_llm.invoke_structured.return_value = LLMComparisonResponse(
        standard_id="STD-01",
        status="Covered",
        explanation="Covered according to fabricated chunk.",
        supported_aspects=["Quoting"],
        missing_aspects=[],
        cited_chunk_ids=["hallucinated_999", "invented_000"],
    )

    comp = evaluate_single_standard(bundle, llm=mock_llm)
    assert comp.evaluation_status == EvaluationStatus.FAILED.value
    assert comp.status is None
    assert comp.cited_chunk_ids == []
    assert "no valid citations" in comp.explanation.lower()


def test_h3_empty_citations_for_evidence_evaluation_marked_failed():
    bundle = _make_evidence_bundle(chunk_ids=("real_c1", "real_c2"))
    mock_llm = MagicMock()
    mock_llm.invoke_structured.return_value = LLMComparisonResponse(
        standard_id="STD-01",
        status="Partially Covered",
        explanation="Covered in part.",
        supported_aspects=["Part A"],
        missing_aspects=["Part B"],
        cited_chunk_ids=[],
    )

    comp = evaluate_single_standard(bundle, llm=mock_llm)
    assert comp.evaluation_status == EvaluationStatus.FAILED.value
    assert comp.status is None
    assert comp.cited_chunk_ids == []
    assert "citation" in comp.explanation.lower()


def test_h3_mixed_citations_keeps_only_verified_chunks():
    bundle = _make_evidence_bundle(chunk_ids=("real_c1", "real_c2"))
    mock_llm = MagicMock()
    mock_llm.invoke_structured.return_value = LLMComparisonResponse(
        standard_id="STD-01",
        status="Covered",
        explanation="Covered in real_c2.",
        supported_aspects=["All"],
        missing_aspects=[],
        cited_chunk_ids=["fake_c9", "real_c2", "real_c2"],
    )

    comp = evaluate_single_standard(bundle, llm=mock_llm)
    assert comp.evaluation_status == EvaluationStatus.COMPLETED.value
    assert comp.status == CoverageStatus.COVERED.value
    assert comp.cited_chunk_ids == ["real_c2"]


# ============================================================================
# H4: Course Isolation & Document Versioning
# ============================================================================

def test_h4_intro_cs_101_default_removed_from_app():
    app_source = Path("app.py").read_text(encoding="utf-8")
    assert "Intro-CS-101" not in app_source
    assert 'if not input_course_id or not input_course_id.strip():' in app_source


def test_h4_deterministic_document_id_independent_of_content_hash():
    doc_v1 = extract_document_content(
        source="Version 1 syllabus content about poetry.",
        course_id="ELA-5",
        filename="syllabus.txt",
        is_pasted=True,
    )
    doc_v2 = extract_document_content(
        source="Version 2 updated syllabus content about informational texts and evidence.",
        course_id="ELA-5",
        filename="syllabus.txt",
        is_pasted=True,
    )
    doc_other_course = extract_document_content(
        source="Version 1 syllabus content about poetry.",
        course_id="Math-5",
        filename="syllabus.txt",
        is_pasted=True,
    )

    assert doc_v1.document_id == doc_v2.document_id
    assert doc_v1.document_hash != doc_v2.document_hash
    assert doc_v1.document_id != doc_other_course.document_id

    with pytest.raises(ValueError, match="course_id is required"):
        extract_document_content(source="Some text", course_id="", is_pasted=True)


class _DeterministicMockEmbeddingEngine:
    """Offline deterministic embedding engine for ChromaDB isolation and versioning tests."""

    provider_name = "bedrock"
    model_name = config.BEDROCK_EMBEDDING_MODEL_ID
    dimensions = config.DENSE_VECTOR_DIM
    tokenizer = None

    def _embed(self, text: str) -> tuple[np.ndarray, tuple[list[int], list[float]]]:
        lower = text.lower()
        vec = np.zeros(config.DENSE_VECTOR_DIM, dtype=np.float32)
        # Domain-specific orthogonal dimensions
        if any(k in lower for k in ("volume", "prism", "cubic", "unit cube")):
            vec[0] = 1.0
        if any(k in lower for k in ("quote", "inference", "literature", "informational", "theme")):
            vec[1] = 1.0
        if any(k in lower for k in ("photosynthesis", "chloroplast", "biology")):
            vec[2] = 1.0
        if np.linalg.norm(vec) == 0:
            vec[3] = 1.0
        vec = vec / np.linalg.norm(vec)

        words = sorted({abs(hash(w)) % 10000 for w in lower.split() if len(w) >= 3})
        if not words:
            words = [1]
        weights = [1.0 for _ in words]
        return vec, (words, weights)

    def encode_corpus(self, texts, batch_size=None):
        dense = []
        sparse = []
        for t in texts:
            d, s = self._embed(t)
            dense.append(d)
            sparse.append(s)
        return np.vstack(dense), sparse

    def encode_queries(self, queries, batch_size=None):
        return self.encode_corpus(queries, batch_size=batch_size)


def test_h4_pipeline_versioning_duplicate_detection_and_course_isolation(tmp_path):
    qdrant_dir = str(tmp_path / "qdrant")
    indexer = CourseIndexer(qdrant_path=qdrant_dir, collection_name="test_isolation")
    pipeline = AtlasRAGPipeline(
        qdrant_path=qdrant_dir,
        embedding_engine=_DeterministicMockEmbeddingEngine(),
        indexer=indexer,
    )

    try:
        # 1. Index v1 for Course A
        res1 = pipeline.index_course_document(
            source="Unit 1 covers volume of rectangular prisms using unit cubes and multiplication.",
            course_id="Course-A",
            filename="course_a.txt",
            is_pasted=True,
        )
        assert res1["status"] == "success"
        assert res1["document_version"] == 1
        doc_id_a = res1["document_id"]

        # 2. Duplicate detection preserves skip behavior
        res_dup = pipeline.index_course_document(
            source="Unit 1 covers volume of rectangular prisms using unit cubes and multiplication.",
            course_id="Course-A",
            filename="course_a.txt",
            is_pasted=True,
        )
        assert res_dup["status"] == "skipped"
        assert res_dup["reason"] == "duplicate_hash"

        # 3. Same filename, modified content -> version increments to 2 and v1 is pruned after verification
        res2 = pipeline.index_course_document(
            source="Unit 2 updated content covers informational text quoting and inference skills.",
            course_id="Course-A",
            filename="course_a.txt",
            is_pasted=True,
        )
        assert res2["status"] == "success"
        assert res2["document_id"] == doc_id_a
        assert res2["document_version"] == 2
        assert indexer.get_latest_document_version("Course-A", doc_id_a) == 2

        # Old v1 volume content must not leak into Course-A retrieval
        retriever_a = pipeline.get_retriever("Course-A")
        old_hits = retriever_a.hybrid_search("volume rectangular prisms unit cubes", top_k=5)
        assert all("rectangular prisms" not in h["payload"]["chunk_text"] for h in old_hits)
        assert all(h["payload"]["document_version"] == 2 for h in old_hits)

        # 4. Different filename for same Course-A replaces previous run's document after verification
        res3 = pipeline.index_course_document(
            source="Replacement syllabus covering photosynthesis in plant chloroplasts.",
            course_id="Course-A",
            filename="new_course_a.txt",
            is_pasted=True,
        )
        assert res3["status"] == "success"
        assert res3["document_id"] != doc_id_a
        hits_after_replace = retriever_a.hybrid_search("quoting inference informational text", top_k=5)
        assert all(h["payload"]["document_id"] == res3["document_id"] for h in hits_after_replace)

        # 5. Separate course Course-B remains completely isolated from Course-A
        res_b = pipeline.index_course_document(
            source="Math lesson on finding volume of rectangular prisms with unit cubes.",
            course_id="Course-B",
            filename="math_b.txt",
            is_pasted=True,
        )
        assert res_b["status"] == "success"
        retriever_b = pipeline.get_retriever("Course-B")
        b_hits = retriever_b.hybrid_search("volume rectangular prisms", top_k=5)
        assert len(b_hits) == 1
        assert all(h["payload"]["course_id"] == "Course-B" for h in b_hits)
        a_hits = retriever_a.hybrid_search("volume rectangular prisms", top_k=5)
        assert all(h["payload"]["course_id"] == "Course-A" for h in a_hits)
    finally:
        pipeline.close()


def test_h4_failed_indexing_does_not_delete_previous_course_content(tmp_path):
    qdrant_dir = str(tmp_path / "qdrant_safe")
    indexer = CourseIndexer(qdrant_path=qdrant_dir, collection_name="test_safe")
    pipeline = AtlasRAGPipeline(
        qdrant_path=qdrant_dir,
        embedding_engine=_DeterministicMockEmbeddingEngine(),
        indexer=indexer,
    )

    try:
        # Seed initial valid content
        seed = pipeline.index_course_document(
            source="Original validated course material about volume and unit cubes.",
            course_id="Course-Safe",
            filename="syllabus.txt",
            is_pasted=True,
        )
        assert seed["status"] == "success"

        # Case A: Invalid/rejected input leaves original content intact
        rej = pipeline.index_course_document(
            source="   ",
            course_id="Course-Safe",
            filename="syllabus.txt",
            is_pasted=True,
        )
        assert rej["status"] == "rejected"

        # Case B: Failed verification rolls back new version and preserves v1
        orig_verify = indexer.verify_version_indexed
        indexer.verify_version_indexed = lambda *args, **kwargs: False
        try:
            with pytest.raises(RuntimeError, match="Verification failed"):
                pipeline.index_course_document(
                    source="Unverified replacement content that should not erase v1.",
                    course_id="Course-Safe",
                    filename="other_file.txt",
                    is_pasted=True,
                )
        finally:
            indexer.verify_version_indexed = orig_verify

        hits = pipeline.get_retriever("Course-Safe").hybrid_search("volume unit cubes", top_k=5)
        assert len(hits) == 1
        assert hits[0]["payload"]["document_id"] == seed["document_id"]
        assert hits[0]["payload"]["document_version"] == 1
    finally:
        pipeline.close()


# ============================================================================
# H5: Remove Subject-Specific Hardcoding
# ============================================================================

def test_h5_no_hardcoded_cs_templates_or_math_keywords():
    import agents.report_generator as rg
    import rag.guardrails as gr

    rg_src = inspect.getsource(rg._deterministic_recommendations)
    for forbidden_cs in ("Systems & Security", "CIA Triad", "Computing & Society", "strand_templates"):
        assert forbidden_cs not in rg_src

    gr_src = inspect.getsource(gr.filter_and_validate_retrieval)
    for forbidden_math in ("rectangular prism", "unit cube", "cubic centimeters", "associative property"):
        assert forbidden_math not in gr_src


def test_h5_dynamic_recommendations_and_relevance_across_subjects():
    # 1. Dynamic recommendations from standard concepts/missing aspects (ELA & History)
    comparisons = [
        StandardComparison(
            standard_id="RL.5.4",
            record_id="rec_rl54",
            title="Figurative Language",
            concept="Reading: Literature",
            evaluation_status=EvaluationStatus.COMPLETED.value,
            status=CoverageStatus.PARTIALLY_COVERED.value,
            supported_aspects=["Similes in poetry"],
            missing_aspects=["Metaphors in prose", "Context clue analysis"],
            explanation="Covers similes but omits metaphors in prose.",
            cited_chunk_ids=["c1"],
        ),
        StandardComparison(
            standard_id="HIST-5.2",
            record_id="rec_hist",
            title="Primary Source Analysis",
            concept="Civic History",
            evaluation_status=EvaluationStatus.COMPLETED.value,
            status=CoverageStatus.NO_EVIDENCE_FOUND.value,
            missing_aspects=["Evaluating primary historical letters"],
            explanation="No evidence found.",
            cited_chunk_ids=[],
        ),
    ]
    prioritized = _deterministic_prioritization(comparisons)
    recs = _deterministic_recommendations(prioritized, comparisons)

    assert len(recs) == 2
    ela_rec = next(r for r in recs if "RL.5.4" in r.target_standards)
    assert "Reading: Literature" in ela_rec.title
    assert "Metaphors in prose" in ela_rec.suggested_topics
    assert "Similes in poetry" in ela_rec.action_plan

    hist_rec = next(r for r in recs if "HIST-5.2" in r.target_standards)
    assert "Civic History" in hist_rec.title
    assert hist_rec.estimated_effort == "High"

    # 2. Dynamic relevance filtering for non-Math (Biology) without hardcoded terms
    bio_std = StandardRecord(
        record_id="rec_bio",
        standard_id="BIO-1",
        title="Cellular Respiration",
        concept="Life Sciences",
        description="Explain how chloroplasts perform photosynthesis and convert solar energy.",
        source_document="bio.pdf",
        source_page=1,
        raw_text="BIO-1",
    )
    candidates = [
        {
            "point_id": "p_bio",
            "dense_score": 0.31,  # Below 0.40 dense threshold, above 0.25 floor
            "sparse_score": 0.72,
            "sparse_rank": 1,
            "rrf_score": 0.03,
            "payload": {
                "course_id": "bio_course",
                "document_id": "doc_bio",
                "document_version": 1,
                "filename": "bio.pdf",
                "chunk_id": "bio_c1",
                "page_number": 2,
                "chunk_text": "Plant chloroplasts perform photosynthesis to convert solar energy into glucose.",
            },
        }
    ]
    res = filter_and_validate_retrieval(
        candidates=candidates,
        query=bio_std.description,
        standard=bio_std,
        expected_course_id="bio_course",
    )
    assert res.status == "PASSED"
    assert len(res.data) == 1
    assert res.data[0]["payload"]["chunk_id"] == "bio_c1"


# ============================================================================
# H6: MCP Response Handling
# ============================================================================

@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_mcp_response",
    [
        {"status": "RAW_TEXT", "content": "plain text error from stdout"},
        {"status": "EMPTY_RESPONSE", "result": "CallToolResult(content=[])"},
        {"status": "MALFORMED_RESPONSE", "message": "Expected JSON object"},
        {"status": "ERROR", "message": "Qdrant connection locked"},
        {"status": "UNKNOWN_STATUS", "evidence": []},
        {"status": None, "evidence": []},
        {"status": "SUCCESS", "evidence": "not-a-list"},
        {"status": "SUCCESS"},  # missing evidence key
        {"status": "NO_RELEVANT_EVIDENCE_FOUND", "evidence": [{"chunk_id": "c1"}]},
        "unexpected-string-response",
    ],
)
async def test_h6_content_mapper_rejects_non_valid_mcp_outcomes_as_errors(bad_mcp_response):
    """Only SUCCESS and NO_RELEVANT_EVIDENCE_FOUND are valid; all technical failures raise RuntimeError."""
    mock_client = AsyncMock()
    mock_client.call_tool = AsyncMock(return_value=bad_mcp_response)

    standards = [
        {
            "standard_id": "RI.5.1",
            "record_id": "rec_1",
            "description": "Quote accurately from a text when explaining what the text says explicitly.",
        }
    ]

    with pytest.raises(RuntimeError):
        await map_course_content(course_id="ELA-5", standards=standards, client=mock_client)


@pytest.mark.asyncio
async def test_h6_second_query_technical_error_not_masked_by_first_no_match():
    mock_client = AsyncMock()
    mock_client.call_tool = AsyncMock(
        side_effect=[
            {"status": config.EVIDENCE_NO_MATCH_SENTINEL, "evidence": []},
            {"status": "RAW_TEXT", "content": "Traceback: server crash"},
        ]
    )
    standards = [
        {
            "standard_id": "RI.5.1",
            "record_id": "rec_1",
            "description": "Quote accurately from a text (e.g. stories, informational passages) when drawing inferences.",
            "subconcept": "Key Ideas and Details",
        }
    ]

    with pytest.raises(RuntimeError, match="RAW_TEXT"):
        await map_course_content(course_id="ELA-5", standards=standards, client=mock_client)


@pytest.mark.asyncio
async def test_h6_mcp_client_classifies_raw_text_empty_and_malformed_json():
    mock_inner = AsyncMock()
    client = AtlasMCPClient(server_instance=MagicMock())
    client.client = mock_inner

    # 1. RAW_TEXT
    mock_inner.call_tool.return_value = SimpleNamespace(
        isError=False,
        content=[SimpleNamespace(text="Non-JSON server warning")],
    )
    res_raw = await client.call_tool("search_course_content", {"query": "q", "course_id": "c"})
    assert res_raw["status"] == "RAW_TEXT"

    # 2. EMPTY_RESPONSE (empty list)
    mock_inner.call_tool.return_value = SimpleNamespace(isError=False, content=[])
    res_empty = await client.call_tool("search_course_content", {"query": "q", "course_id": "c"})
    assert res_empty["status"] == "EMPTY_RESPONSE"

    # 3. EMPTY_RESPONSE (blank text)
    mock_inner.call_tool.return_value = SimpleNamespace(
        isError=False,
        content=[SimpleNamespace(text="   ")],
    )
    res_blank = await client.call_tool("search_course_content", {"query": "q", "course_id": "c"})
    assert res_blank["status"] == "EMPTY_RESPONSE"

    # 4. MALFORMED_RESPONSE (JSON array instead of object)
    mock_inner.call_tool.return_value = SimpleNamespace(
        isError=False,
        content=[SimpleNamespace(text="[1, 2, 3]")],
    )
    res_list = await client.call_tool("search_course_content", {"query": "q", "course_id": "c"})
    assert res_list["status"] == "MALFORMED_RESPONSE"


@pytest.mark.asyncio
async def test_h6_end_to_end_workflow_fails_on_mcp_raw_text(monkeypatch):
    async def failing_map(*args, **kwargs):
        raise RuntimeError("Course retrieval technical error (status='RAW_TEXT')")

    monkeypatch.setattr("agents.content_mapper.map_course_content", failing_map)

    with pytest.raises(RuntimeError, match="RAW_TEXT"):
        await run_curriculum_gap_analysis(
            course_id="ELA-5",
            active_standards=[{"standard_id": "RI.5.1", "record_id": "rec_1", "description": "Quote accurately."}],
        )


# ============================================================================
# Grade 5 ELA & Grade 5 Mathematics Integration Verification (Inputs/)
# ============================================================================

def test_grade5_ela_and_math_examples_isolated_and_verified(tmp_path):
    ela_std_pdf = Path("Inputs/Grade_5_Common_Core_ELA_Target_Standards.pdf")
    ela_course_pdf = Path("Inputs/Grade_5_ELA_Sample_Curriculum.pdf")
    math_std_pdf = Path("Inputs/Grade 5 MCCRS_Target_Standards_M.pdf")
    math_course_pdf = Path("Inputs/Grade 5 CKMathU1_FindingVolume_M.pdf")

    for p in (ela_std_pdf, ela_course_pdf, math_std_pdf, math_course_pdf):
        assert p.exists(), f"Missing sample file: {p}"

    ela_standards = parse_standards_file(ela_std_pdf)
    assert ela_standards.total_parsed == 12
    assert {s.standard_id for s in ela_standards.standards} == {
        "RI.5.1", "RI.5.2", "RI.5.5", "RI.5.7", "RI.5.8", "RI.5.9",
        "RL.5.4", "W.5.1", "W.5.7", "SL.5.1", "SL.5.5", "L.5.4",
    }

    math_standards = parse_standards_file(math_std_pdf)
    math_ids = [s.standard_id for s in math_standards.standards]
    assert "5.GR.C.4" in math_ids
    assert "5.GR.C.5(a)" in math_ids
    assert "5.GR.C.5(b)" in math_ids
    assert "5.GR.C.5(c)" in math_ids
    assert "5.GR.C.5" not in math_ids

    qdrant_dir = str(tmp_path / "qdrant_subjects")
    indexer = CourseIndexer(qdrant_path=qdrant_dir, collection_name="subjects_test")
    pipeline = AtlasRAGPipeline(
        qdrant_path=qdrant_dir,
        embedding_engine=_DeterministicMockEmbeddingEngine(),
        indexer=indexer,
    )

    try:
        ela_idx = pipeline.index_course_document(ela_course_pdf, course_id="Grade5-ELA")
        math_idx = pipeline.index_course_document(math_course_pdf, course_id="Grade5-Math-U1")
        assert ela_idx["status"] == "success" and ela_idx["chunks_indexed"] > 0
        assert math_idx["status"] == "success" and math_idx["chunks_indexed"] > 0

        # Cross-course isolation check via guardrails
        ela_std_1 = ela_standards.standards[0]
        ela_res = pipeline.retrieve_and_validate_evidence(ela_std_1, course_id="Grade5-ELA", top_k=5)
        assert ela_res.status in ("PASSED", config.EVIDENCE_NO_MATCH_SENTINEL)
        for item in ela_res.data:
            assert item["payload"]["course_id"] == "Grade5-ELA"

        math_std_1 = math_standards.standards[0]
        math_res = pipeline.retrieve_and_validate_evidence(math_std_1, course_id="Grade5-Math-U1", top_k=5)
        assert math_res.status in ("PASSED", config.EVIDENCE_NO_MATCH_SENTINEL)
        for item in math_res.data:
            assert item["payload"]["course_id"] == "Grade5-Math-U1"
    finally:
        pipeline.close()
