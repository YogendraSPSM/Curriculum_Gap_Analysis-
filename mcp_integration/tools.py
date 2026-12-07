"""MCP tool handler implementations for Atlas Project 8.

Two read-only tools:
  1. search_course_content — Hybrid retrieval via existing RAG pipeline + Phase 2 guardrails.
  2. get_standard_items — Structured standards from active_standards.json cache.

All handlers reuse existing Phase 1 and Phase 2 modules. No duplicate logic.
"""

from __future__ import annotations
import logging
from typing import Any, Dict, List, Optional

import config
from rag.guardrails import filter_and_validate_retrieval
from rag.standards_parser import load_active_standards, load_active_standard_records

logger = logging.getLogger(__name__)


def handle_search_course_content(
    query: str,
    course_id: str,
    top_k: int = 5,
    pipeline: Optional[Any] = None
) -> Dict[str, Any]:
    """Search indexed course content using hybrid retrieval with Phase 2 guardrails.

    Args:
        query: Search query string.
        course_id: Required unique identifier of the target course in Qdrant.
        top_k: Maximum number of candidate chunks to evaluate.
        pipeline: Optional shared AtlasRAGPipeline instance. When provided, reuses the
                  active vector store and embedding engine without lock conflicts.
                  When None, instantiates a local pipeline and closes it upon completion.

    Returns:
        Structured dict with status, query, course_id, and evidence list.
    """
    # Input validation
    if not query or not query.strip():
        return {"status": "ERROR", "message": "Query cannot be empty."}
    if not course_id or not course_id.strip():
        return {"status": "ERROR", "message": "course_id is required."}

    query = query.strip()
    course_id = course_id.strip()

    owns_pipeline = pipeline is None
    active_pipeline = pipeline

    try:
        if owns_pipeline:
            # Import lazily to avoid initializing pipeline/ChromaDB at module import time
            from rag.rag_pipeline import AtlasRAGPipeline
            active_pipeline = AtlasRAGPipeline()

        retriever = active_pipeline.get_retriever(course_id=course_id)

        # Phase 1 hybrid search (dense + sparse + RRF), scoped to course_id
        raw_candidates = retriever.hybrid_search(query=query, top_k=top_k)

        # Phase 2 relevance and provenance guardrails (uses centralized threshold)
        guardrail_result = filter_and_validate_retrieval(
            candidates=raw_candidates,
            query=query,
            dense_threshold=config.DENSE_RELEVANCE_THRESHOLD,
            expected_course_id=course_id
        )

        if guardrail_result.status == config.EVIDENCE_NO_MATCH_SENTINEL:
            return {
                "status": config.EVIDENCE_NO_MATCH_SENTINEL,
                "query": query,
                "course_id": course_id,
                "total_evaluated": guardrail_result.details.get("evaluated_count", 0),
                "evidence": []
            }

        if guardrail_result.status != "PASSED":
            return {
                "status": "ERROR",
                "message": guardrail_result.error_message or f"Unexpected guardrail status: {guardrail_result.status}"
            }

        if not guardrail_result.data:
            return {
                "status": config.EVIDENCE_NO_MATCH_SENTINEL,
                "query": query,
                "course_id": course_id,
                "total_evaluated": guardrail_result.details.get("evaluated_count", 0),
                "evidence": []
            }

        # Build structured evidence response
        evidence_list = []
        for item in guardrail_result.data:
            payload = item.get("payload", {})
            evidence_list.append({
                "chunk_id": payload.get("chunk_id"),
                "course_id": payload.get("course_id"),
                "document_id": payload.get("document_id"),
                "document_version": payload.get("document_version"),
                "filename": payload.get("filename"),
                "page_number": payload.get("page_number"),
                "section_heading": payload.get("section_heading"),
                "chunk_text": payload.get("chunk_text"),
                "token_count": payload.get("token_count"),
                "dense_score": item.get("dense_score"),
                "sparse_score": item.get("sparse_score"),
                "rrf_score": item.get("rrf_score"),
                "relevance_reason": item.get("relevance_reason"),
                "evidence_status": item.get("evidence_status", "retrieved_candidate"),
                "coverage_proof": False,
            })

        return {
            "status": "SUCCESS",
            "query": query,
            "course_id": course_id,
            "total_found": len(evidence_list),
            "evidence": evidence_list
        }

    except Exception as e:
        logger.error(f"search_course_content error: {e}", exc_info=True)
        return {"status": "ERROR", "message": f"Retrieval failed: {str(e)}"}
    finally:
        # Only close the pipeline if it was created locally by this call
        if owns_pipeline and active_pipeline is not None:
            active_pipeline.close()


def handle_get_standard_items(
    standard_id: Optional[str] = None,
    concept: Optional[str] = None,
    limit: Optional[int] = None
) -> Dict[str, Any]:
    """Retrieve structured standards from the active standards cache.

    Args:
        standard_id: Optional exact official standard ID or internal record_id.
        concept: Optional concept filter (case-insensitive substring match).
        limit: Optional maximum number of items to return.

    Returns:
        Structured dict with status, total_standards, and standards list.
    """
    try:
        cache = load_active_standards()
        if cache is None:
            return {
                "status": "STANDARDS_NOT_LOADED",
                "message": "No standards framework has been loaded. Parse a standards document first.",
                "total_standards": 0,
                "standards": []
            }

        records = cache.get("standards", [])
        if not records:
            return {
                "status": "STANDARDS_NOT_LOADED",
                "message": "Active standards cache is empty.",
                "total_standards": 0,
                "standards": []
            }

        # Apply filters
        filtered = records

        if standard_id:
            sid = standard_id.strip()
            filtered = [
                r for r in filtered
                if (r.get("standard_id") and r["standard_id"].lower() == sid.lower())
                or (r.get("record_id") and r["record_id"].lower() == sid.lower())
            ]

        if concept:
            concept_lower = concept.strip().lower()
            filtered = [
                r for r in filtered
                if r.get("concept") and concept_lower in r["concept"].lower()
            ]

        if limit is not None and limit > 0:
            filtered = filtered[:limit]

        # Build clean output records (exclude raw_text to keep responses concise)
        output_standards = []
        for r in filtered:
            output_standards.append({
                "record_id": r.get("record_id"),
                "standard_id": r.get("standard_id"),
                "title": r.get("title"),
                "concept": r.get("concept"),
                "subconcept": r.get("subconcept"),
                "description": r.get("description"),
                "boundary_statement": r.get("boundary_statement"),
                "grade_or_level": r.get("grade_or_level"),
                "source_document": r.get("source_document"),
                "source_page": r.get("source_page"),
            })

        return {
            "status": "SUCCESS",
            "source_document": cache.get("source_document"),
            "total_standards": len(output_standards),
            "standards": output_standards
        }

    except Exception as e:
        logger.error(f"get_standard_items error: {e}", exc_info=True)
        return {"status": "ERROR", "message": f"Standards retrieval failed: {str(e)}"}

