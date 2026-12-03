"""Phase 4 Test Suite: Three-Agent LangGraph Workflow.

Verifies:
  1. State Initialization & Pydantic Data Models
  2. Content Mapper queries active standards via MCP client over STDIO
  3. Content Mapper evidence mapping preserves provenance
  4. Content Mapper handles NO_RELEVANT_EVIDENCE_FOUND sentinel
  5. Standards Comparator deterministic triage for No Evidence Found (0 LLM tokens)
  6. Standards Comparator handles Covered, Partially Covered, and Gap with mocked LLM
  7. Non-proof invariant: keyword overlap is not claimed as full coverage
  8. Report Generator metrics, percentages, and gap prioritization (High, Medium, Low)
  9. Report Generator actionable recommendations linked directly to gaps
 10. End-to-end LangGraph StateGraph execution (START to END)
"""

from __future__ import annotations
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from typing import Any, Dict, List

from agent_state import (
    AgentState,
    CoverageStatus,
    CurriculumRecommendation,
    GapAnalysisReport,
    PrioritizedGap,
    StandardComparison,
    StandardEvidenceBundle,
)
from agents.content_mapper import (
    content_mapper_node,
    formulate_standard_query,
    map_course_content,
)
from agents.standards_comparator import (
    COMPARATOR_SYSTEM_PROMPT,
    LLMComparisonResponse,
    compare_standards_evidence,
    evaluate_single_standard,
    standards_comparator_node,
)
from agents.report_generator import (
    generate_gap_report,
    report_generator_node,
)
from agents_graph import (
    create_curriculum_gap_graph,
    run_curriculum_gap_analysis,
)


# ============================================================================
# Test 1: State Initialization & Pydantic Data Models
# ============================================================================
def test_agent_state_and_pydantic_models():
    """Verify instantiation, field validation, and status constraints across all Phase 4 models."""
    # 1. CoverageStatus Enum check
    assert CoverageStatus.COVERED.value == "Covered"
    assert CoverageStatus.PARTIALLY_COVERED.value == "Partially Covered"
    assert CoverageStatus.GAP.value == "Gap"
    assert CoverageStatus.NO_EVIDENCE_FOUND.value == "No Evidence Found"

    # 2. StandardEvidenceBundle model
    bundle = StandardEvidenceBundle(
        standard_id="1B-AP-10",
        record_id="rec_1B-AP-10",
        concept="Algorithms & Programming",
        subconcept="Variables",
        description="Model the way programs store and manipulate data.",
        boundary_statement=None,
        retrieval_status="SUCCESS",
        evidence_chunks=[{"chunk_id": "c1", "chunk_text": "Sample text", "page_number": 2}]
    )
    assert bundle.standard_id == "1B-AP-10"
    assert len(bundle.evidence_chunks) == 1

    # 3. StandardComparison model
    comparison = StandardComparison(
        standard_id="1B-AP-10",
        record_id="rec_1B-AP-10",
        concept="Algorithms & Programming",
        status=CoverageStatus.COVERED.value,
        explanation="Course thoroughly explains variables.",
        supported_aspects=["Variable creation", "Data storage"],
        missing_aspects=[],
        cited_chunk_ids=["c1"]
    )
    assert comparison.status == "Covered"

    # 4. PrioritizedGap model
    gap = PrioritizedGap(
        standard_id="1B-AP-15",
        priority="High",
        missing_aspects=["Loops", "Nested iterations"],
        pedagogical_rationale="Core algorithmic requirement missing completely."
    )
    assert gap.priority == "High"

    # 5. CurriculumRecommendation model
    rec = CurriculumRecommendation(
        recommendation_id="REC-01",
        title="Introduce Iterative Structures",
        target_standards=["1B-AP-15"],
        action_plan="Add dedicated lesson on loops.",
        suggested_topics=["While loops", "For loops"],
        estimated_effort="Medium"
    )
    assert rec.recommendation_id == "REC-01"

    # 6. GapAnalysisReport model
    report = GapAnalysisReport(
        course_id="test_course",
        total_standards=1,
        covered_count=1,
        partially_covered_count=0,
        gap_count=0,
        no_evidence_count=0,
        coverage_percentage=100.0,
        coverage_matrix=[comparison],
        prioritized_gaps=[],
        recommendations=[rec],
        model_used="nvidia/nemotron-3-ultra-550b-a55b",
        generated_at="2026-11-11T12:00:00Z"
    )
    assert report.total_standards == 1
    assert report.coverage_percentage == 100.0


# ============================================================================
# Test 2: Content Mapper retrieves standards via MCP
# ============================================================================
@pytest.mark.asyncio
async def test_content_mapper_retrieves_standards_via_mcp():
    """Verify Agent 1 calls get_standard_items and search_course_content via MCP client."""
    mock_mcp_client = AsyncMock()
    mock_mcp_client.__aenter__.return_value = mock_mcp_client
    mock_mcp_client.__aexit__.return_value = None

    async def mock_call_tool(tool_name: str, args: Dict[str, Any]):
        if tool_name == "get_standard_items":
            return {
                "status": "SUCCESS",
                "count": 1,
                "standards": [
                    {
                        "standard_id": "1B-CS-01",
                        "record_id": "rec_01",
                        "concept": "Computing Systems",
                        "description": "Describe how internal parts of computing devices function.",
                        "boundary_statement": None
                    }
                ]
            }
        elif tool_name == "search_course_content":
            return {
                "status": "SUCCESS",
                "evidence": [
                    {
                        "chunk_id": "chk_001",
                        "chunk_text": "Computers have hardware components like CPU and RAM.",
                        "page_number": 3,
                        "section_heading": "Hardware Basics"
                    }
                ]
            }
        return {"status": "ERROR"}

    mock_mcp_client.call_tool = AsyncMock(side_effect=mock_call_tool)

    bundles = await map_course_content(
        course_id="cs_101",
        standards=None,  # triggers get_standard_items
        client=mock_mcp_client
    )

    assert len(bundles) == 1
    assert bundles[0].standard_id == "1B-CS-01"
    assert bundles[0].retrieval_status == "SUCCESS"
    assert len(bundles[0].evidence_chunks) == 1
    assert bundles[0].evidence_chunks[0]["chunk_id"] == "chk_001"
    assert mock_mcp_client.call_tool.call_count == 2  # 1 for get_standards + 1 for search


# ============================================================================
# Test 3: Content Mapper evidence mapping preserves provenance
# ============================================================================
@pytest.mark.asyncio
async def test_content_mapper_preserves_provenance():
    """Verify retrieved chunk metadata (page, section, source) is intact in bundles."""
    mock_mcp_client = AsyncMock()
    mock_mcp_client.__aenter__.return_value = mock_mcp_client
    mock_mcp_client.__aexit__.return_value = None

    standards = [{
        "standard_id": "1B-NI-05",
        "record_id": "rec_ni_05",
        "concept": "Networks",
        "description": "Model information transmitted as packets.",
    }]

    mock_mcp_client.call_tool.return_value = {
        "status": "SUCCESS",
        "evidence": [
            {
                "chunk_id": "chk_net_42",
                "chunk_text": "Data is broken down into small packets before transmission across networks.",
                "page_number": 14,
                "section_heading": "Packet Switching",
                "document_version": 1,
                "dense_score": 0.82
            }
        ]
    }

    bundles = await map_course_content(
        course_id="networking_basics",
        standards=standards,
        client=mock_mcp_client
    )

    assert len(bundles) == 1
    chunk = bundles[0].evidence_chunks[0]
    assert chunk["chunk_id"] == "chk_net_42"
    assert chunk["page_number"] == 14
    assert chunk["section_heading"] == "Packet Switching"
    assert chunk["dense_score"] == 0.82


# ============================================================================
# Test 4: Content Mapper handles NO_RELEVANT_EVIDENCE_FOUND sentinel
# ============================================================================
@pytest.mark.asyncio
async def test_content_mapper_handles_no_evidence_sentinel():
    """Verify that when MCP returns no match sentinel, bundle records retrieval status."""
    mock_mcp_client = AsyncMock()
    mock_mcp_client.__aenter__.return_value = mock_mcp_client
    mock_mcp_client.__aexit__.return_value = None

    standards = [{
        "standard_id": "1B-DA-07",
        "record_id": "rec_da_07",
        "description": "Organize and present data in various ways.",
    }]

    mock_mcp_client.call_tool.return_value = {
        "status": "NO_RELEVANT_EVIDENCE_FOUND",
        "evidence": [],
        "message": "No course chunks exceeded the relevance threshold of 0.40."
    }

    bundles = await map_course_content(
        course_id="empty_course",
        standards=standards,
        client=mock_mcp_client
    )

    assert len(bundles) == 1
    assert bundles[0].retrieval_status == "NO_RELEVANT_EVIDENCE_FOUND"
    assert len(bundles[0].evidence_chunks) == 0


# ============================================================================
# Test 5: Standards Comparator deterministic triage (0 LLM tokens)
# ============================================================================
def test_standards_comparator_deterministic_triage_zero_llm():
    """Verify standards with no evidence are classified as No Evidence Found without calling LLM."""
    mock_llm = MagicMock()

    bundle_no_match = {
        "standard_id": "1B-AP-99",
        "record_id": "rec_99",
        "concept": "Algorithms",
        "description": "Advanced quantum sorting algorithms.",
        "retrieval_status": "NO_RELEVANT_EVIDENCE_FOUND",
        "evidence_chunks": []
    }

    comparison = evaluate_single_standard(bundle_no_match, llm=mock_llm)

    # 1. Verification of exact status
    assert comparison.status == CoverageStatus.NO_EVIDENCE_FOUND.value
    assert comparison.standard_id == "1B-AP-99"
    assert "No relevant evidence was retrieved" in comparison.explanation

    # 2. Strict invariant: Zero LLM tokens consumed
    mock_llm.invoke.assert_not_called()
    if hasattr(mock_llm, "invoke_structured"):
        mock_llm.invoke_structured.assert_not_called()


# ============================================================================
# Test 6: Standards Comparator handles Covered, Partially Covered, and Gap
# ============================================================================
def test_standards_comparator_handles_covered_partially_gap():
    """Verify mocked LLM structured output assigns Covered, Partially Covered, and Gap."""
    bundle = {
        "standard_id": "1B-AP-10",
        "record_id": "rec_10",
        "concept": "Algorithms",
        "description": "Create programs with variables.",
        "retrieval_status": "SUCCESS",
        "evidence_chunks": [
            {"chunk_id": "c1", "chunk_text": "Variables store values in Python.", "page_number": 5, "section_heading": "Vars"}
        ]
    }

    mock_llm = MagicMock()

    # Case A: Covered
    mock_llm.invoke_structured.return_value = LLMComparisonResponse(
        standard_id="1B-AP-10",
        status="Covered",
        explanation="Variables are taught completely.",
        supported_aspects=["Variable creation", "Manipulation"],
        missing_aspects=[],
        cited_chunk_ids=["c1"]
    )
    comp_covered = evaluate_single_standard(bundle, llm=mock_llm)
    assert comp_covered.status == CoverageStatus.COVERED.value
    assert len(comp_covered.supported_aspects) == 2

    # Case B: Partially Covered
    mock_llm.invoke_structured.return_value = LLMComparisonResponse(
        standard_id="1B-AP-10",
        status="Partially Covered",
        explanation="Introduces variables but lacks manipulation exercises.",
        supported_aspects=["Variable creation"],
        missing_aspects=["Variable manipulation"],
        cited_chunk_ids=["c1"]
    )
    comp_partial = evaluate_single_standard(bundle, llm=mock_llm)
    assert comp_partial.status == CoverageStatus.PARTIALLY_COVERED.value
    assert len(comp_partial.missing_aspects) == 1

    # Case C: Gap
    mock_llm.invoke_structured.return_value = LLMComparisonResponse(
        standard_id="1B-AP-10",
        status="Gap",
        explanation="Only mentions Python syntax without explaining data modeling.",
        supported_aspects=[],
        missing_aspects=["Data modeling", "State management"],
        cited_chunk_ids=["c1"]
    )
    comp_gap = evaluate_single_standard(bundle, llm=mock_llm)
    assert comp_gap.status == CoverageStatus.GAP.value


# ============================================================================
# Test 7: Non-proof invariant: keyword overlap is not claimed as full coverage
# ============================================================================
def test_non_proof_invariant_keyword_overlap_not_full_coverage():
    """Verify system prompt and evaluation reject keyword overlap as full coverage."""
    # 1. System prompt explicitly contains non-proof constraint
    assert "Never grant \"Covered\" based merely on keyword overlap" in COMPARATOR_SYSTEM_PROMPT

    bundle = {
        "standard_id": "1B-IC-18",
        "record_id": "rec_ic_18",
        "concept": "Impacts of Computing",
        "description": "Discuss computing technologies that have changed the world.",
        "retrieval_status": "SUCCESS",
        "evidence_chunks": [
            # Chunk shares keywords ('computing', 'technologies', 'world') but does not teach the concept
            {"chunk_id": "c_noise", "chunk_text": "Around the world, computing devices are manufactured using modern technologies.", "page_number": 1, "section_heading": "Introduction"}
        ]
    }

    mock_llm = MagicMock()
    # LLM correctly recognizes superficial keyword overlap as Gap or Partially Covered, not Covered
    mock_llm.invoke_structured.return_value = LLMComparisonResponse(
        standard_id="1B-IC-18",
        status="Gap",
        explanation="The evidence has keyword overlap regarding computing and technologies but contains no discussion of social impact.",
        supported_aspects=[],
        missing_aspects=["Social impact analysis", "Historical technological change"],
        cited_chunk_ids=["c_noise"]
    )

    comp = evaluate_single_standard(bundle, llm=mock_llm)
    assert comp.status != CoverageStatus.COVERED.value
    assert comp.status == CoverageStatus.GAP.value


# ============================================================================
# Test 8: Report Generator metrics, percentages, and gap prioritization
# ============================================================================
def test_report_generator_aggregates_metrics_and_prioritizes_gaps():
    """Verify calculation of metrics, percentages, and High/Medium/Low prioritization."""
    comparisons = [
        StandardComparison(
            standard_id="S1",
            record_id="rec_s1",
            status=CoverageStatus.COVERED.value,
            explanation="Covered",
            supported_aspects=["All"],
            missing_aspects=[]
        ),
        StandardComparison(
            standard_id="S2",
            record_id="rec_s2",
            status=CoverageStatus.PARTIALLY_COVERED.value,
            explanation="Partially covered",
            supported_aspects=["Basic"],
            missing_aspects=["Advanced"]
        ),
        StandardComparison(
            standard_id="S3",
            record_id="rec_s3",
            status=CoverageStatus.GAP.value,
            explanation="Insufficient evidence",
            supported_aspects=[],
            missing_aspects=["Core skills"]
        ),
        StandardComparison(
            standard_id="S4",
            record_id="rec_s4",
            status=CoverageStatus.NO_EVIDENCE_FOUND.value,
            explanation="No evidence",
            supported_aspects=[],
            missing_aspects=["Everything"]
        ),
    ]

    mock_llm = MagicMock()
    # Mock LLM synthesis returning prioritized gaps
    mock_llm.invoke_structured.return_value = MagicMock(
        prioritized_gaps=[
            PrioritizedGap(standard_id="S4", priority="High", missing_aspects=["Everything"], pedagogical_rationale="Completely absent from course."),
            PrioritizedGap(standard_id="S3", priority="High", missing_aspects=["Core skills"], pedagogical_rationale="Fundamental competency omitted."),
            PrioritizedGap(standard_id="S2", priority="Medium", missing_aspects=["Advanced"], pedagogical_rationale="Needs depth extension."),
        ],
        recommendations=[]
    )

    report = generate_gap_report(
        course_id="test_course_metrics",
        comparisons=comparisons,
        llm=mock_llm
    )

    # 1. Metrics aggregation
    assert report.total_standards == 4
    assert report.covered_count == 1
    assert report.partially_covered_count == 1
    assert report.gap_count == 1
    assert report.no_evidence_count == 1
    assert report.coverage_percentage == 25.0

    # 2. Gap prioritization
    assert len(report.prioritized_gaps) == 3
    priorities = {g.standard_id: g.priority for g in report.prioritized_gaps}
    assert priorities["S4"] == "High"
    assert priorities["S3"] == "High"
    assert priorities["S2"] == "Medium"


# ============================================================================
# Test 9: Report Generator actionable recommendations linked to gaps
# ============================================================================
def test_report_generator_actionable_recommendations_linked_to_gaps():
    """Verify recommendations directly cite target standard gaps with concrete plans."""
    comparisons = [
        StandardComparison(
            standard_id="1B-AP-15",
            record_id="rec_15",
            status=CoverageStatus.NO_EVIDENCE_FOUND.value,
            explanation="No loop evidence found",
            supported_aspects=[],
            missing_aspects=["Loop structures"]
        )
    ]

    mock_llm = MagicMock()
    mock_llm.invoke_structured.return_value = MagicMock(
        prioritized_gaps=[
            PrioritizedGap(
                standard_id="1B-AP-15",
                priority="High",
                missing_aspects=["Loop structures"],
                pedagogical_rationale="Foundational control structure missing."
            )
        ],
        recommendations=[
            CurriculumRecommendation(
                recommendation_id="REC-01",
                title="Integrate Loops and Repetition Module",
                target_standards=["1B-AP-15"],
                action_plan="Develop a 2-week unit covering count-controlled and condition-controlled loops.",
                suggested_topics=["While loops", "For loops", "Loop termination"],
                estimated_effort="High"
            )
        ]
    )

    report = generate_gap_report("prog_fundamentals", comparisons, llm=mock_llm)

    assert len(report.recommendations) >= 1
    rec = report.recommendations[0]
    assert rec.recommendation_id == "REC-01"
    assert "1B-AP-15" in rec.target_standards
    assert len(rec.suggested_topics) == 3
    assert rec.estimated_effort == "High"


# ============================================================================
# Test 10: End-to-end LangGraph StateGraph execution (START to END)
# ============================================================================
@pytest.mark.asyncio
async def test_end_to_end_langgraph_pipeline():
    """Verify execution of full three-agent graph from START to END."""
    graph = create_curriculum_gap_graph()

    mock_mcp_client = AsyncMock()
    mock_mcp_client.__aenter__.return_value = mock_mcp_client
    mock_mcp_client.__aexit__.return_value = None

    # Step 1 mock: Content Mapper returns 2 bundles
    mock_bundles = [
        StandardEvidenceBundle(
            standard_id="CS-01",
            record_id="rec_01",
            concept="Hardware",
            description="Understand computer hardware",
            retrieval_status="SUCCESS",
            evidence_chunks=[{"chunk_id": "c1", "chunk_text": "CPU executes instructions", "page_number": 1, "section_heading": "CPU"}]
        ),
        StandardEvidenceBundle(
            standard_id="CS-02",
            record_id="rec_02",
            concept="Networks",
            description="Understand network protocols",
            retrieval_status="NO_RELEVANT_EVIDENCE_FOUND",
            evidence_chunks=[]
        )
    ]

    mock_comparisons = [
        StandardComparison(
            standard_id="CS-01",
            record_id="rec_01",
            concept="Hardware",
            status=CoverageStatus.COVERED.value,
            explanation="Hardware is covered",
            supported_aspects=["CPU"],
            missing_aspects=[]
        ),
        StandardComparison(
            standard_id="CS-02",
            record_id="rec_02",
            concept="Networks",
            status=CoverageStatus.NO_EVIDENCE_FOUND.value,
            explanation="No network evidence",
            supported_aspects=[],
            missing_aspects=["Protocols"]
        )
    ]

    initial_state: AgentState = {
        "course_id": "e2e_course",
        "active_standards": [{"standard_id": "CS-01"}, {"standard_id": "CS-02"}],
        "mapped_evidence": [],
        "comparison_results": [],
        "final_report": None,
        "workflow_status": "INITIALIZED",
        "errors": []
    }

    with patch("agents.content_mapper.map_course_content", new_callable=AsyncMock) as mock_map, \
         patch("agents.standards_comparator.compare_standards_evidence") as mock_comp, \
         patch("agents.report_generator.get_shared_llm") as mock_llm:

        mock_map.return_value = mock_bundles
        mock_comp.return_value = mock_comparisons

        # Mock LLM for report generator synthesis
        mock_llm_instance = MagicMock()
        mock_llm_instance.invoke_structured.return_value = MagicMock(
            prioritized_gaps=[
                PrioritizedGap(standard_id="CS-02", priority="High", missing_aspects=["Protocols"], pedagogical_rationale="Critical omission.")
            ],
            recommendations=[
                CurriculumRecommendation(
                    recommendation_id="REC-01",
                    title="Add Networking Unit",
                    target_standards=["CS-02"],
                    action_plan="Create networking lessons.",
                    suggested_topics=["Protocols", "Packets"],
                    estimated_effort="Medium"
                )
            ]
        )
        mock_llm.return_value = mock_llm_instance

        # Invoke graph from START
        final_state = await graph.ainvoke(initial_state)

        # Invariants verification
        assert final_state["workflow_status"] == "COMPLETED"
        assert len(final_state["mapped_evidence"]) == 2
        assert len(final_state["comparison_results"]) == 2
        assert final_state["final_report"] is not None

        # Validate final report structure
        report = GapAnalysisReport.model_validate(final_state["final_report"])
        assert report.course_id == "e2e_course"
        assert report.total_standards == 2
        assert report.covered_count == 1
        assert report.no_evidence_count == 1
        assert report.coverage_percentage == 50.0
        assert len(report.prioritized_gaps) == 1
        assert report.prioritized_gaps[0].standard_id == "CS-02"
        assert len(report.recommendations) == 1

