"""Test suite for Atlas Project 8 — Phase 3 MCP Integration.

Covers the 10 mandated Phase 3 test scenarios:
1. Server initialization and tool registration.
2. Genuine STDIO client-server communication using MCP SDK v2.
3. Tool discovery and schema verification.
4. Keyword retrieval via MCP tool with course_id filtering.
5. Semantic retrieval via MCP tool with course_id filtering.
6. Unrelated query guardrail via MCP returning NO_RELEVANT_EVIDENCE_FOUND.
7. Evidence provenance and non-proof invariant (coverage_proof=False).
8. Active standards retrieval via MCP tool (all 19 CSTA standards).
9. Standards filtering (standard_id, concept) and STANDARDS_NOT_LOADED handling.
10. Read-only invariants and input validation error handling.
"""

import json
import pytest
from pathlib import Path

import config
from mcp_integration.server import create_mcp_server
from mcp_integration.client import AtlasMCPClient
from mcp_integration.tools import handle_search_course_content, handle_get_standard_items
from rag.standards_parser import load_active_standards, parse_standards_file, ACTIVE_STANDARDS_CACHE_PATH


@pytest.fixture(scope="module", autouse=True)
def setup_active_standards():
    """Ensure active_standards.json contains the 19 CSTA standards for MCP tests."""
    csta_pdf = Path("data/uploads/csta_grade5_standards.pdf")
    if csta_pdf.exists():
        parse_standards_file(csta_pdf, save_to_active_cache=True)


# ============================================================================
# Scenario 1: Server Initialization
# ============================================================================

@pytest.mark.asyncio
async def test_server_initialization():
    """Verify MCPServer instantiates cleanly with both tools registered."""
    server = create_mcp_server()
    assert server.name == "atlas-curriculum-mcp-server"

    # List registered tools on the server
    tool_list = await server.list_tools()
    tool_names = [t.name for t in tool_list]
    assert "search_course_content" in tool_names
    assert "get_standard_items" in tool_names
    assert len(tool_names) == 2


# ============================================================================
# Scenario 2 & 3: Genuine STDIO Client Connection and Tool Discovery
# ============================================================================

@pytest.mark.asyncio
async def test_client_stdio_handshake():
    """Verify genuine STDIO subprocess communication and handshake using SDK v2."""
    async with AtlasMCPClient() as client:
        assert client.client is not None
        # Verify server info received during handshake
        info = client.client.server_info
        assert info is not None
        assert info.name == "atlas-curriculum-mcp-server"


@pytest.mark.asyncio
async def test_tool_discovery():
    """Verify tool discovery returns expected schemas and descriptions."""
    async with AtlasMCPClient() as client:
        tools = await client.list_tools()
        tool_names = [t["name"] for t in tools]
        assert "search_course_content" in tool_names
        assert "get_standard_items" in tool_names

        # Check schemas
        search_tool = next(t for t in tools if t["name"] == "search_course_content")
        assert "Search indexed course content" in search_tool["description"]

        standards_tool = next(t for t in tools if t["name"] == "get_standard_items")
        assert "Retrieve structured educational standards" in standards_tool["description"]


# ============================================================================
# Scenario 4: Keyword Retrieval via MCP
# ============================================================================

def test_keyword_retrieval_via_mcp():
    """Verify exact keyword query retrieves Unit 1 Variables evidence."""
    res = handle_search_course_content(
        query="E5-PRO-VD-06: Use variables to store, compare, and modify data within a program",
        course_id="csta_multi_section_course",
        top_k=2
    )
    assert res["status"] == "SUCCESS"
    assert res["course_id"] == "csta_multi_section_course"
    assert res["total_found"] >= 1

    top_evidence = res["evidence"][0]
    assert "Unit 1: Programming Fundamentals" in top_evidence["section_heading"]
    assert "variables" in top_evidence["chunk_text"].lower()
    assert top_evidence["dense_score"] > 0.40


# ============================================================================
# Scenario 5: Semantic Retrieval via MCP
# ============================================================================

def test_semantic_retrieval_via_mcp():
    """Verify paraphrased query retrieves Unit 2 Debugging evidence."""
    res = handle_search_course_content(
        query="Systematic debugging and tracking variable values to find and fix errors in software",
        course_id="csta_multi_section_course",
        top_k=2
    )
    assert res["status"] == "SUCCESS"
    assert res["course_id"] == "csta_multi_section_course"
    assert res["total_found"] >= 1

    top_evidence = res["evidence"][0]
    assert "Unit 2: Code Quality and Maintenance" in top_evidence["section_heading"]
    assert "debugging" in top_evidence["chunk_text"].lower()
    assert top_evidence["dense_score"] > 0.40


# ============================================================================
# Scenario 6: Unrelated Query Guardrail via MCP
# ============================================================================

def test_unrelated_query_guardrail_via_mcp():
    """Verify out-of-domain query returns NO_RELEVANT_EVIDENCE_FOUND."""
    res = handle_search_course_content(
        query="Photosynthesis and cellular energy production in green plant chloroplasts",
        course_id="csta_multi_section_course",
        top_k=2
    )
    assert res["status"] == config.EVIDENCE_NO_MATCH_SENTINEL
    assert res["course_id"] == "csta_multi_section_course"
    assert res["evidence"] == []
    assert res["total_evaluated"] >= 1


# ============================================================================
# Scenario 7: Evidence Provenance and Non-Proof Invariant
# ============================================================================

def test_evidence_provenance_and_non_proof_invariant():
    """Verify retrieved evidence preserves full provenance and coverage_proof=False."""
    res = handle_search_course_content(
        query="Wired and wireless transmission media in networks",
        course_id="csta_multi_section_course",
        top_k=1
    )
    assert res["status"] == "SUCCESS"
    assert len(res["evidence"]) == 1

    ev = res["evidence"][0]
    # Check essential provenance fields
    assert ev["course_id"] == "csta_multi_section_course"
    assert ev["document_id"] is not None
    assert ev["document_version"] >= 1
    assert ev["filename"] is not None
    assert ev["page_number"] >= 1
    assert ev["section_heading"] is not None
    assert ev["chunk_id"] is not None
    assert len(ev["chunk_text"]) >= config.MIN_CHUNK_TEXT_LENGTH

    # Explicit Non-Proof Invariants
    assert ev["coverage_proof"] is False
    assert ev["evidence_status"] == "retrieved_candidate"


# ============================================================================
# Scenario 8: Active Standards Retrieval via MCP
# ============================================================================

def test_standards_retrieval_via_mcp():
    """Verify get_standard_items retrieves all active standards from active_standards.json."""
    res = handle_get_standard_items()
    assert res["status"] == "SUCCESS"
    assert res["total_standards"] == 19
    assert len(res["standards"]) == 19

    # Verify first standard structure
    first = res["standards"][0]
    assert first["standard_id"] == "E5-ALG-PS-01"
    assert first["concept"] == "Algorithms & Design"
    assert first["subconcept"] == "Algorithmic Problem Solving"
    assert len(first["description"]) > 20
    assert first["source_page"] == 1


# ============================================================================
# Scenario 9: Standards Filtering and STANDARDS_NOT_LOADED Handling
# ============================================================================

def test_standards_filtering_and_not_loaded_via_mcp(monkeypatch, tmp_path):
    # 1. Filter by exact standard_id
    res_id = handle_get_standard_items(standard_id="E5-PRO-VD-06")
    assert res_id["status"] == "SUCCESS"
    assert res_id["total_standards"] == 1
    assert res_id["standards"][0]["standard_id"] == "E5-PRO-VD-06"
    assert res_id["standards"][0]["concept"] == "Programming"

    # 2. Filter by concept
    res_concept = handle_get_standard_items(concept="Programming")
    assert res_concept["status"] == "SUCCESS"
    assert res_concept["total_standards"] == 5
    for s in res_concept["standards"]:
        assert s["concept"] == "Programming"

    # 3. Limit parameter
    res_limit = handle_get_standard_items(limit=3)
    assert res_limit["status"] == "SUCCESS"
    assert res_limit["total_standards"] == 3

    # 4. STANDARDS_NOT_LOADED when cache file is absent
    non_existent = tmp_path / "absent_standards.json"
    import rag.standards_parser as sp
    monkeypatch.setattr(sp, "ACTIVE_STANDARDS_CACHE_PATH", non_existent)

    res_empty = handle_get_standard_items()
    assert res_empty["status"] == "STANDARDS_NOT_LOADED"
    assert res_empty["total_standards"] == 0
    assert res_empty["standards"] == []


# ============================================================================
# Scenario 10: Read-Only Invariants and Input Validation
# ============================================================================

@pytest.mark.asyncio
async def test_read_only_invariants_and_error_handling():
    """Verify tool calls do not alter storage and handle invalid inputs gracefully."""
    # Check invalid input handling
    res_no_query = handle_search_course_content(query="", course_id="csta_multi_section_course")
    assert res_no_query["status"] == "ERROR"
    assert "Query cannot be empty" in res_no_query["message"]

    res_no_course = handle_search_course_content(query="test", course_id="")
    assert res_no_course["status"] == "ERROR"
    assert "course_id is required" in res_no_course["message"]

    # Verify STDIO end-to-end tool call execution through AtlasMCPClient
    async with AtlasMCPClient() as client:
        call_res = await client.call_tool(
            name="get_standard_items",
            arguments={"standard_id": "E5-SYS-NT-14"}
        )
        assert call_res["status"] == "SUCCESS"
        assert call_res["total_standards"] == 1
        assert call_res["standards"][0]["standard_id"] == "E5-SYS-NT-14"
        assert call_res["standards"][0]["concept"] == "Systems & Security"

    # Verify read-only invariant: active_standards.json still intact with 19 items
    cache = load_active_standards()
    assert cache is not None
    assert cache["total_standards"] == 19

