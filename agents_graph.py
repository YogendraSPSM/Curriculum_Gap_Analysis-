"""LangGraph Workflow Orchestrator for Atlas Project 8 (Phase 4).

Coordinates the sequential three-agent curriculum gap analysis pipeline:
  START -> content_mapper -> standards_comparator -> report_generator -> END

All three agents operate in strict sequence:
  Agent 1 (Content Mapper): Queries course content via MCP client over STDIO.
  Agent 2 (Standards Comparator): Compares evidence against standards with deterministic triage.
  Agent 3 (Report Generator): Prioritizes gaps, generates recommendations, and creates final report.
"""

from __future__ import annotations
import asyncio
import logging
from typing import Any, Dict, List, Optional
from langgraph.graph import StateGraph, START, END

from agent_state import AgentState, GapAnalysisReport
from agents.content_mapper import content_mapper_node
from agents.standards_comparator import standards_comparator_node
from agents.report_generator import report_generator_node

logger = logging.getLogger(__name__)


def create_curriculum_gap_graph():
    """Build and compile the three-agent LangGraph workflow."""
    builder = StateGraph(AgentState)

    # 1. Add agent nodes
    builder.add_node("content_mapper", content_mapper_node)
    builder.add_node("standards_comparator", standards_comparator_node)
    builder.add_node("report_generator", report_generator_node)

    # 2. Add sequential transitions
    builder.add_edge(START, "content_mapper")
    builder.add_edge("content_mapper", "standards_comparator")
    builder.add_edge("standards_comparator", "report_generator")
    builder.add_edge("report_generator", END)

    return builder.compile()


async def run_curriculum_gap_analysis(
    course_id: str,
    active_standards: Optional[List[Dict[str, Any]]] = None,
    pipeline: Optional[Any] = None
) -> GapAnalysisReport:
    """Execute the end-to-end curriculum gap analysis pipeline.

    Args:
        course_id: Target course identifier indexed in Qdrant.
        active_standards: Optional pre-loaded list of standard dicts. If None,
                          Content Mapper retrieves them via MCP 'get_standard_items'.
        pipeline: Optional active AtlasRAGPipeline instance for in-process MCP retrieval.

    Returns:
        Validated GapAnalysisReport instance.
    """
    graph = create_curriculum_gap_graph()

    initial_state: AgentState = {
        "course_id": course_id,
        "active_standards": active_standards or [],
        "mapped_evidence": [],
        "comparison_results": [],
        "final_report": None,
        "workflow_status": "INITIALIZED",
        "errors": [],
        "pipeline": pipeline
    }

    logger.info(f"Starting Curriculum Gap Analysis workflow for course '{course_id}'...")
    final_state = await graph.ainvoke(initial_state)

    if final_state.get("workflow_status") == "FAILED":
        errors = final_state.get("errors", ["Unknown pipeline failure"])
        raise RuntimeError(f"Workflow execution failed: {'; '.join(errors)}")

    report_dict = final_state.get("final_report")
    if not report_dict:
        raise RuntimeError("Workflow completed but no final report was produced.")

    return GapAnalysisReport.model_validate(report_dict)


def run_curriculum_gap_analysis_sync(
    course_id: str,
    active_standards: Optional[List[Dict[str, Any]]] = None,
    pipeline: Optional[Any] = None
) -> GapAnalysisReport:
    """Synchronous convenience wrapper for run_curriculum_gap_analysis."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        # If running inside an existing loop (e.g. Jupyter or nested async), use task or new thread
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(
                asyncio.run,
                run_curriculum_gap_analysis(course_id, active_standards, pipeline)
            ).result()
    else:
        return asyncio.run(run_curriculum_gap_analysis(course_id, active_standards, pipeline))

