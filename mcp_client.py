"""
MCP Client Wrapper
Abstraction layer for Google Drive operations.

TWO MODES:
  Direct mode  (use_mcp_server=False, default)
    Calls drive_service.py in-process. No network overhead.
    Used as the safe fallback.

  MCP mode     (use_mcp_server=True)
    Connects to gdrive_mcp_server.py running as an SSE HTTP server.
    Uses asyncio.run() per call — creates a fresh event loop each time,
    which avoids the anyio cancel-scope sharing issue with Streamlit threads.

To enable MCP mode, set USE_REAL_MCP_SERVER=true in _mcp_config (or .env)
and start gdrive_mcp_server.py BEFORE launching Streamlit.
"""

import asyncio
import json
import logging
import os
from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# Config — read from environment (loaded from _mcp_config via dotenv)
# ---------------------------------------------------------------------------
_USE_MCP = os.getenv("USE_REAL_MCP_SERVER", "false").lower() == "true"
_MCP_HOST = os.getenv("MCP_SERVER_HOST", "localhost")
_MCP_PORT = int(os.getenv("MCP_SERVER_PORT", "9000"))
MCP_SERVER_URL = f"http://{_MCP_HOST}:{_MCP_PORT}/sse"

from drive_service import GoogleDriveMCPServer as DirectGoogleDriveMCPServer

logger = logging.getLogger("mcp_wrapper")


# ---------------------------------------------------------------------------
# Real MCP Client — connects over SSE, calls tools via MCP protocol
# ---------------------------------------------------------------------------

async def _call_tool_async(tool_name: str, arguments: dict) -> Any:
    """
    Connect to the MCP server, call a tool, and return the parsed result.

    A new SSE connection is opened and closed for each call. This is
    intentional — it avoids sharing anyio cancel scopes across Streamlit
    threads, which was the original cause of the transport failure.
    """
    from mcp.client.sse import sse_client
    from mcp import ClientSession

    async with sse_client(MCP_SERVER_URL) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(tool_name, arguments)
            # result.content is a list of TextContent / other content blocks
            if result.content:
                return result.content[0].text
            return None


def _call_tool(tool_name: str, arguments: dict) -> Any:
    """
    Synchronous wrapper around _call_tool_async.
    Uses asyncio.run() to spin up a fresh event loop — fully thread-safe,
    no cancel scope conflicts with Streamlit's internal async machinery.
    """
    try:
        return asyncio.run(_call_tool_async(tool_name, arguments))
    except Exception as exc:
        logger.error("MCP tool call '%s' failed: %s", tool_name, exc)
        return None


# ---------------------------------------------------------------------------
# MCPClientWrapper — unified interface regardless of mode
# ---------------------------------------------------------------------------

class MCPClientWrapper:
    """
    Unified wrapper for Google Drive operations.

    In direct mode  → calls drive_service.py in-process (always available).
    In MCP mode     → calls tools on the running gdrive_mcp_server.py via SSE.

    The public API is identical in both modes, so main.py never needs to know
    which transport is active.
    """

    def __init__(self, use_mcp_server: bool = False):
        # Honour the env-var as the authoritative switch; the constructor
        # argument is kept for backwards compatibility.
        self._use_mcp: bool = _USE_MCP or use_mcp_server
        self._direct_server: Optional[DirectGoogleDriveMCPServer] = None

        mode = "MCP/SSE" if self._use_mcp else "direct"
        logger.info("MCPClientWrapper initialised in %s mode", mode)
        if self._use_mcp:
            logger.info("MCP server expected at %s", MCP_SERVER_URL)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _direct(self) -> DirectGoogleDriveMCPServer:
        """Lazy-init and return the direct (in-process) server."""
        if self._direct_server is None:
            self._direct_server = DirectGoogleDriveMCPServer()
        return self._direct_server

    def _tool(self, name: str, **kwargs) -> Optional[str]:
        """Call an MCP tool and return the raw text response."""
        return _call_tool(name, kwargs)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def authenticate(self, force_new: bool = False, auth_url_callback=None) -> bool:
        """
        Authenticate with Google Drive via OAuth2.
        Always uses direct mode — OAuth requires a browser callback that
        cannot be forwarded over the MCP network boundary.
        All other tools continue using MCP normally.
        """
        try:
            return self._direct().authenticate(
                force_new=force_new,
                auth_url_callback=auth_url_callback,
            )
        except Exception as exc:
            logger.error("authenticate failed: %s", exc)
            return False

    def list_pdfs(self, page_size: int = 100) -> List[Dict[str, Any]]:
        """List PDF files from Google Drive."""
        if not self._use_mcp:
            try:
                return self._direct().list_pdfs(page_size)
            except Exception as exc:
                logger.error("Direct list_pdfs failed: %s", exc)
                return []

        raw = self._tool("list_pdfs", page_size=page_size)
        try:
            return json.loads(raw) if raw else []
        except (json.JSONDecodeError, TypeError) as exc:
            logger.error("list_pdfs JSON parse error: %s", exc)
            return []

    def search_pdfs(self, query: str, page_size: int = 50) -> List[Dict[str, Any]]:
        """Search for PDF files by name."""
        if not self._use_mcp:
            try:
                return self._direct().search_pdfs(query, page_size)
            except Exception as exc:
                logger.error("Direct search_pdfs failed: %s", exc)
                return []

        raw = self._tool("search_pdfs", query=query, page_size=page_size)
        try:
            return json.loads(raw) if raw else []
        except (json.JSONDecodeError, TypeError) as exc:
            logger.error("search_pdfs JSON parse error: %s", exc)
            return []

    def get_file_info(self, file_id: str) -> Optional[Dict[str, Any]]:
        """Get metadata for a specific file."""
        if not self._use_mcp:
            try:
                return self._direct().get_file_info(file_id)
            except Exception as exc:
                logger.error("Direct get_file_info failed: %s", exc)
                return None

        raw = self._tool("get_file_info", file_id=file_id)
        try:
            return json.loads(raw) if raw else None
        except (json.JSONDecodeError, TypeError) as exc:
            logger.error("get_file_info JSON parse error: %s", exc)
            return None

    def download_file(self, file_id: str) -> Optional[bytes]:
        """
        Download a file from Google Drive and return raw bytes.

        In MCP mode, the actual bytes are fetched directly from drive_service
        on the server side; this method connects directly for the binary
        download to avoid base64 overhead over the MCP text protocol.
        """
        if not self._use_mcp:
            try:
                return self._direct().download_file(file_id)
            except Exception as exc:
                logger.error("Direct download_file failed: %s", exc)
                return None

        # For binary downloads in MCP mode we fall back to a direct
        # drive_service call. The MCP tool confirms success/size but does
        # not transmit binary data — that would require base64 encoding
        # and is unnecessary overhead for an in-network call.
        try:
            return self._direct().download_file(file_id)
        except Exception as exc:
            logger.error("MCP-mode download_file fallback failed: %s", exc)
            return None

    def cleanup(self) -> None:
        """No-op kept for API compatibility."""
        pass


# ---------------------------------------------------------------------------
# Singleton helper
# ---------------------------------------------------------------------------

_wrapper_instance: Optional[MCPClientWrapper] = None


def get_gdrive_wrapper(use_mcp: bool = False) -> MCPClientWrapper:
    """Return (creating if necessary) the shared MCPClientWrapper instance."""
    global _wrapper_instance
    if _wrapper_instance is None:
        _wrapper_instance = MCPClientWrapper(use_mcp_server=use_mcp)
    return _wrapper_instance
