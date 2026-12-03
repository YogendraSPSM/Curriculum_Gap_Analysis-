"""Atlas Project 8 — MCP Integration Package (Phase 3).

Exposes two read-only MCP tools over local STDIO transport:
  - search_course_content: Hybrid retrieval with Phase 2 guardrails.
  - get_standard_items: Structured standards from active_standards.json cache.
"""

from mcp_integration.server import create_mcp_server
from mcp_integration.client import AtlasMCPClient
from mcp_integration.tools import handle_search_course_content, handle_get_standard_items

__all__ = [
    "create_mcp_server",
    "AtlasMCPClient",
    "handle_search_course_content",
    "handle_get_standard_items"
]
