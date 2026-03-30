"""
Google Drive MCP Server (FastMCP)
Exposes Google Drive operations as MCP tools.

Transport: SSE (HTTP + Server-Sent Events)
Run this file directly BEFORE starting Streamlit:
    python gdrive_mcp_server.py

The server will start on http://localhost:9000
Streamlit (mcp_client.py) connects to it at http://localhost:9000/sse
"""

import json
import os

from mcp.server.fastmcp import FastMCP
from drive_service import get_gdrive_server

# ---------------------------------------------------------------------------
# Server config — reads from environment or _mcp_config defaults
# ---------------------------------------------------------------------------
MCP_HOST = os.getenv("MCP_SERVER_HOST", "localhost")
MCP_PORT = int(os.getenv("MCP_SERVER_PORT", "9000"))

# Initialise FastMCP server and the shared Drive service
mcp = FastMCP("Google Drive MCP", host=MCP_HOST, port=MCP_PORT)
service = get_gdrive_server()


# ---------------------------------------------------------------------------
# MCP Tools — each decorated function becomes a callable tool for any
# MCP client (Streamlit via mcp_client.py, or an AI agent like Claude)
# ---------------------------------------------------------------------------

@mcp.tool()
def authenticate() -> str:
    """Authenticate with Google Drive using OAuth2."""
    print("\n[MCP TOOL CALLED] ▶ authenticate()")
    success = service.authenticate()
    result = "Authentication successful" if success else "Authentication failed"
    print(f"[MCP TOOL RESULT] ◀ authenticate() → {result}\n")
    return result


@mcp.tool()
def list_pdfs(page_size: int = 100) -> str:
    """List PDF files from Google Drive. Returns a JSON array of file objects."""
    print(f"\n[MCP TOOL CALLED] ▶ list_pdfs(page_size={page_size})")
    files = service.list_pdfs(page_size)
    print(f"[MCP TOOL RESULT] ◀ list_pdfs() → {len(files)} file(s) returned\n")
    return json.dumps(files)


@mcp.tool()
def search_pdfs(query: str, page_size: int = 50) -> str:
    """Search for PDF files by name. Returns a JSON array of matching file objects."""
    print(f"\n[MCP TOOL CALLED] ▶ search_pdfs(query='{query}', page_size={page_size})")
    files = service.search_pdfs(query, page_size)
    print(f"[MCP TOOL RESULT] ◀ search_pdfs() → {len(files)} match(es) found\n")
    return json.dumps(files)


@mcp.tool()
def get_file_info(file_id: str) -> str:
    """Get metadata for a specific Google Drive file. Returns a JSON object."""
    print(f"\n[MCP TOOL CALLED] ▶ get_file_info(file_id='{file_id}')")
    info = service.get_file_info(file_id)
    name = info.get("name", "unknown") if info else "N/A"
    print(f"[MCP TOOL RESULT] ◀ get_file_info() → '{name}'\n")
    return json.dumps(info)


@mcp.tool()
def download_file(file_id: str) -> str:
    """
    Download a file from Google Drive.
    Returns a JSON object with 'success' bool and 'size_bytes' int.
    Note: actual bytes are handled internally; this confirms the download succeeded.
    """
    print(f"\n[MCP TOOL CALLED] ▶ download_file(file_id='{file_id}')")
    data = service.download_file(file_id)
    if data is None:
        print(f"[MCP TOOL RESULT] ◀ download_file() → FAILED\n")
        return json.dumps({"success": False, "size_bytes": 0})
    print(f"[MCP TOOL RESULT] ◀ download_file() → success, {len(data):,} bytes\n")
    return json.dumps({"success": True, "size_bytes": len(data)})


# ---------------------------------------------------------------------------
# Entry point — run with SSE transport (HTTP server, thread-safe)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print(f"[MCP Server] Starting on http://{MCP_HOST}:{MCP_PORT}")
    print(f"[MCP Server] SSE endpoint: http://{MCP_HOST}:{MCP_PORT}/sse")
    print(f"[MCP Server] Tools: authenticate, list_pdfs, search_pdfs, get_file_info, download_file")
    mcp.run(transport="sse")
