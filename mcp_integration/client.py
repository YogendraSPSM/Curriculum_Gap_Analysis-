"""Atlas MCP Client — Phase 3 MCP Integration.

Provides a reusable async client wrapper (AtlasMCPClient) using the official
Python MCP SDK v2 (`mcp==2.3.0`). Supports connecting to the Atlas MCP server
over local STDIO transport or in-memory, discovering tools, and invoking them
with structured parameter passing and output parsing.
"""

from __future__ import annotations
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from mcp.client import Client
from mcp.client.stdio import StdioServerParameters

import config

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class AtlasMCPClient:
    """Async client for interacting with the Atlas MCP server."""

    def __init__(
        self,
        server_script: Optional[Union[str, Path]] = None,
        python_executable: Optional[str] = None,
        env: Optional[Dict[str, str]] = None,
        server_instance: Optional[Any] = None
    ):
        """Initialize the client with either STDIO server parameters or an in-memory server.

        Args:
            server_script: Path to the server script (defaults to mcp_integration/server.py).
            python_executable: Python interpreter to run the server script (defaults to sys.executable).
            env: Environment variables for the subprocess.
            server_instance: Optional in-memory MCPServer instance for direct testing.
        """
        self.server_instance = server_instance
        self.client: Optional[Client] = None

        if self.server_instance is not None:
            # In-memory server connection
            self.client = Client(self.server_instance)
        else:
            # STDIO subprocess server connection
            script_path = Path(server_script or (PROJECT_ROOT / "mcp_integration" / "server.py")).resolve()
            executable = python_executable or sys.executable

            subprocess_env = dict(os.environ)
            # Ensure project root is in PYTHONPATH
            existing_pythonpath = subprocess_env.get("PYTHONPATH", "")
            subprocess_env["PYTHONPATH"] = (
                f"{PROJECT_ROOT}{os.pathsep}{existing_pythonpath}"
                if existing_pythonpath else str(PROJECT_ROOT)
            )
            if env:
                subprocess_env.update(env)

            self.server_params = StdioServerParameters(
                command=executable,
                args=[str(script_path)],
                env=subprocess_env
            )
            self.client = Client(self.server_params)

    async def __aenter__(self) -> AtlasMCPClient:
        """Establish connection to the MCP server."""
        if self.client is None:
            raise RuntimeError("MCP client is not initialized.")
        await self.client.__aenter__()
        logger.info("Connected to Atlas MCP server.")
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Close connection to the MCP server."""
        if self.client is not None:
            await self.client.__aexit__(exc_type, exc_val, exc_tb)
            logger.info("Disconnected from Atlas MCP server.")

    async def list_tools(self) -> List[Dict[str, Any]]:
        """List registered tools from the MCP server.

        Returns:
            List of tool dictionaries containing name, description, and inputSchema.
        """
        if self.client is None:
            raise RuntimeError("Client is not connected. Use 'async with' context.")

        result = await self.client.list_tools()
        tools_list = []
        for t in result.tools:
            tools_list.append({
                "name": t.name,
                "description": t.description,
                "inputSchema": getattr(t, "inputSchema", None)
            })
        return tools_list

    async def call_tool(
        self,
        name: str,
        arguments: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Invoke a registered MCP tool and parse its structured response.

        Args:
            name: Tool name ('search_course_content' or 'get_standard_items').
            arguments: Dictionary of arguments matching the tool schema.

        Returns:
            Parsed dictionary of the tool's structured output.
        """
        if self.client is None:
            raise RuntimeError("Client is not connected. Use 'async with' context.")

        call_args = arguments or {}
        result = await self.client.call_tool(name=name, arguments=call_args)

        is_error = bool(getattr(result, "isError", False))

        # Extract text content from the MCP result
        if result.content and len(result.content) > 0:
            first_block = result.content[0]
            raw_text = getattr(first_block, "text", None)
            if not isinstance(raw_text, str) or not raw_text.strip():
                return {
                    "status": "EMPTY_RESPONSE",
                    "message": "MCP tool returned empty response text.",
                    "result": str(result),
                }
            try:
                parsed = json.loads(raw_text)
            except (json.JSONDecodeError, TypeError):
                return {
                    "status": "RAW_TEXT",
                    "content": raw_text,
                    "message": "MCP tool returned non-JSON raw text response.",
                }

            if not isinstance(parsed, dict):
                return {
                    "status": "MALFORMED_RESPONSE",
                    "content": parsed,
                    "message": f"Expected JSON object from MCP tool, got {type(parsed).__name__}.",
                }

            if is_error and parsed.get("status") in (None, "SUCCESS", config.EVIDENCE_NO_MATCH_SENTINEL):
                return {
                    "status": "ERROR",
                    "message": parsed.get("message") or raw_text,
                    "raw_response": parsed,
                }
            return parsed

        return {
            "status": "EMPTY_RESPONSE",
            "message": "MCP tool returned empty response content.",
            "result": str(result),
        }

