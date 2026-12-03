"""Agent 1: Content Mapper (Phase 4).

Coordinates course content discovery against active educational standards.
Interacts with the RAG pipeline EXCLUSIVELY via AtlasMCPClient over local STDIO.
Preserves complete provenance, handles NO_RELEVANT_EVIDENCE_FOUND, and avoids
making premature coverage claims (reserved for Agent 2).
"""

from __future__ import annotations
import logging
import re
from typing import Any, Dict, List, Optional

from agent_state import AgentState, StandardEvidenceBundle
import config
from mcp_integration.client import AtlasMCPClient

logger = logging.getLogger(__name__)


def formulate_standard_queries(standard: Dict[str, Any]) -> List[str]:
    """Deterministically construct targeted search queries for a standard.

    Expands standards containing multiple sub-requirements or technical terminology
    into distinct queries without invoking external LLMs.
    """
    sid = standard.get("standard_id")
    title = standard.get("title")
    desc = standard.get("description", "").strip()

    # 1. Primary comprehensive query
    primary_parts = []
    if sid:
        primary_parts.append(f"{sid}:")
    if title:
        primary_parts.append(title)
    if desc:
        primary_parts.append(desc)
    primary_query = " ".join(primary_parts).strip()

    queries = [primary_query] if primary_query else []

    # 2. Focused core expectation query (removes parenthetical 'e.g.' noise)
    if desc and len(desc) > 30:
        clean_desc = re.sub(r"\(e\.g\.[^)]*\)", "", desc).strip()
        clean_desc = " ".join(clean_desc.split())
        if clean_desc and clean_desc != desc and clean_desc not in queries:
            queries.append(clean_desc)

    # 3. Subconcept or parent standard context expansion if present
    subconcept = standard.get("subconcept")
    if subconcept and subconcept not in queries:
        queries.append(subconcept)

    # 4. Title-only focused query when title differs from primary query
    if title and len(queries) < 3:
        title_query = title.strip()
        if title_query and title_query not in queries:
            queries.append(title_query)

    return queries[:3]


def formulate_standard_query(standard: Dict[str, Any]) -> str:
    """Construct an effective search query from standard attributes (backwards compatibility)."""
    queries = formulate_standard_queries(standard)
    return queries[0] if queries else ""


async def map_course_content(
    course_id: str,
    standards: Optional[List[Dict[str, Any]]] = None,
    client: Optional[AtlasMCPClient] = None,
    pipeline: Optional[Any] = None
) -> List[StandardEvidenceBundle]:
    """Map course content against target standards using AtlasMCPClient.
    
    When pipeline is provided, connects in-process to an MCPServer reusing that
    pipeline instance. Otherwise, defaults to client over local STDIO.
    """
    bundles: List[StandardEvidenceBundle] = []

    # If client is not injected, instantiate a new connection
    owns_client = client is None
    if client is not None:
        mcp_client = client
    elif pipeline is not None:
        from mcp_integration.server import create_mcp_server
        server = create_mcp_server(pipeline=pipeline)
        mcp_client = AtlasMCPClient(server_instance=server)
    else:
        mcp_client = AtlasMCPClient()

    try:
        if owns_client:
            await mcp_client.__aenter__()

        # 1. Retrieve active standards if not provided
        target_standards = standards
        if not target_standards:
            std_resp = await mcp_client.call_tool("get_standard_items", {})
            if std_resp.get("status") != "SUCCESS":
                raise RuntimeError(
                    f"Failed to retrieve standards via MCP: {std_resp.get('message', std_resp)}"
                )
            target_standards = std_resp.get("standards", [])

        if not target_standards:
            logger.warning("No active standards found to map.")
            return []

        logger.info(f"Mapping {len(target_standards)} standards against course '{course_id}'...")

        # 2. Query course content for each standard
        for std in target_standards:
            queries = formulate_standard_queries(std)
            combined_chunks: Dict[str, Dict[str, Any]] = {}
            last_status = config.EVIDENCE_NO_MATCH_SENTINEL

            for query in queries:
                search_args = {
                    "query": query,
                    "course_id": course_id,
                    "top_k": 5
                }

                search_resp = await mcp_client.call_tool("search_course_content", search_args)
                status = search_resp.get("status", "ERROR")

                # Infrastructure error propagation: never treat retrieval errors as valid empty evidence
                if status == "ERROR":
                    err_msg = search_resp.get("message", "Unknown retrieval error from MCP tool.")
                    sid = std.get("standard_id", std.get("record_id", "unknown"))
                    logger.error(f"Retrieval error for standard '{sid}': {err_msg}")
                    raise RuntimeError(f"Course retrieval error for standard '{sid}': {err_msg}")

                if status == "SUCCESS":
                    last_status = "SUCCESS"

                for chunk in search_resp.get("evidence", []):
                    cid = chunk.get("chunk_id")
                    if cid and cid not in combined_chunks:
                        combined_chunks[cid] = chunk

            evidence = list(combined_chunks.values())[:7]
            bundle_status = "SUCCESS" if evidence else config.EVIDENCE_NO_MATCH_SENTINEL

            bundle = StandardEvidenceBundle(
                standard_id=std.get("standard_id"),
                record_id=std.get("record_id", f"rec_{std.get('standard_id', 'unknown')}"),
                concept=std.get("concept"),
                subconcept=std.get("subconcept"),
                description=std.get("description", ""),
                boundary_statement=std.get("boundary_statement"),
                retrieval_status=bundle_status,
                evidence_chunks=evidence
            )
            bundles.append(bundle)

        logger.info(f"Completed mapping: {len(bundles)} standard evidence bundles created.")
        return bundles

    finally:
        if owns_client:
            await mcp_client.__aexit__(None, None, None)


async def content_mapper_node(state: AgentState) -> Dict[str, Any]:
    """LangGraph node function for Agent 1: Content Mapper."""
    course_id = state.get("course_id")
    if not course_id:
        return {
            "workflow_status": "FAILED",
            "errors": state.get("errors", []) + ["Content Mapper: Missing required course_id in state."]
        }

    try:
        bundles = await map_course_content(
            course_id=course_id,
            standards=state.get("active_standards"),
            pipeline=state.get("pipeline")
        )

        return {
            "mapped_evidence": [b.model_dump() for b in bundles],
            "workflow_status": "MAPPING_DONE"
        }
    except Exception as e:
        logger.error(f"Content Mapper node error: {e}", exc_info=True)
        return {
            "workflow_status": "FAILED",
            "errors": state.get("errors", []) + [f"Content Mapper failure: {str(e)}"]
        }

