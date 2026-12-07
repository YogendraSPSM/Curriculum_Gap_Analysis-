"""Atlas MCP Server — Phase 3 MCP Integration.

Registers two read-only tools over local STDIO transport:
  - search_course_content: Hybrid retrieval with Phase 2 guardrails.
  - get_standard_items: Structured standards from active_standards.json.

Uses official MCP Python SDK v2 (mcp==2.3.0).
All diagnostic logging goes to stderr to keep stdout pure for JSON-RPC.
"""

from __future__ import annotations
import json
import logging
import sys
from pathlib import Path
from typing import Any, Optional

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mcp.server import MCPServer

from mcp_integration.tools import handle_search_course_content, handle_get_standard_items

# Route ALL logging to stderr so stdout is reserved for JSON-RPC protocol frames
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    stream=sys.stderr
)
logger = logging.getLogger(__name__)


def create_mcp_server(pipeline: Optional[Any] = None) -> MCPServer:
    """Create and configure the Atlas MCP server with both tools registered.

    Args:
        pipeline: Optional shared AtlasRAGPipeline instance. When provided (e.g. in-process
                  from the backend), tools reuse the active vector DB client without lock conflicts.
                  When None, tools create and manage their own pipeline instance per call.
    """

    server = MCPServer(
        name="atlas-curriculum-mcp-server",
        version="0.3.0",
        description="Atlas Curriculum Gap Analysis — MCP tools for course content search and standards lookup."
    )

    @server.tool(
        name="search_course_content",
        description=(
            "Search indexed course content using hybrid retrieval (dense + sparse + RRF) "
            "with relevance and provenance guardrails. Returns structured evidence chunks "
            "with source metadata. Returns NO_RELEVANT_EVIDENCE_FOUND when no relevant "
            "evidence is found. Does not modify course data."
        )
    )
    def search_course_content(
        query: str,
        course_id: str,
        top_k: int = 5
    ) -> str:
        """Search course content by query.

        Args:
            query: Search query (natural language, keywords, or standard description).
            course_id: Unique identifier of the target course in Qdrant.
            top_k: Maximum number of candidate chunks to evaluate (default 5).
        """
        result = handle_search_course_content(
            query=query,
            course_id=course_id,
            top_k=top_k,
            pipeline=pipeline
        )
        return json.dumps(result, default=str)

    @server.tool(
        name="get_standard_items",
        description=(
            "Retrieve structured educational standards from the active standards framework. "
            "Supports optional filtering by official standard ID or concept. "
            "Returns STANDARDS_NOT_LOADED if no standards have been parsed yet. "
            "Read-only: does not modify standards data."
        )
    )
    def get_standard_items(
        standard_id: Optional[str] = None,
        concept: Optional[str] = None,
        limit: Optional[int] = None
    ) -> str:
        """Retrieve parsed standards from the active cache.

        Args:
            standard_id: Optional exact official standard ID or internal record_id.
            concept: Optional concept filter (case-insensitive substring match).
            limit: Optional maximum number of items to return.
        """
        result = handle_get_standard_items(
            standard_id=standard_id,
            concept=concept,
            limit=limit
        )
        return json.dumps(result, default=str)

    return server


def main():
    """Entry point for running the MCP server over STDIO."""
    logger.info("Starting Atlas MCP server on STDIO transport...")
    server = create_mcp_server()
    server.run(transport="stdio")


if __name__ == "__main__":
    main()

