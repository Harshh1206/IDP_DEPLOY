"""
start.py — Project Startup Script
Launches the MCP server first, waits for it to be ready,
then starts the FastAPI + React app via uvicorn.

Usage:
    python start.py
"""

import subprocess
import sys
import time
import socket
import os

MCP_HOST = os.getenv("MCP_SERVER_HOST", "localhost")
MCP_PORT = int(os.getenv("MCP_SERVER_PORT", "9000"))
APP_PORT = int(os.getenv("APP_PORT", "8000"))
MAX_WAIT = 20


def wait_for_port(host, port, label, timeout=MAX_WAIT):
    print(f"[start.py] Waiting for {label} on {host}:{port} ...")
    for i in range(timeout):
        try:
            with socket.create_connection((host, port), timeout=1):
                print(f"[start.py] {label} is ready ✓")
                return True
        except (OSError, ConnectionRefusedError):
            time.sleep(1)
            print(f"[start.py]   ... still waiting ({i+1}/{timeout})")
    return False


def main():
    print("=" * 60)
    print("  Intelligent Document Processor — Cloud Startup")
    print("=" * 60)

    # Allow cloud hosts to override the port
    final_port = os.getenv("PORT", str(APP_PORT))
    is_prod    = os.getenv("RAILWAY_ENVIRONMENT") or os.getenv("RENDER")
    
    # Step 1 — Start MCP server
    print("\n[1/2] Starting MCP server (gdrive_mcp_server.py) ...")
    mcp_proc = subprocess.Popen([sys.executable, "gdrive_mcp_server.py"])

    # Skip long wait in cloud if needed, but standard check is fine
    if not wait_for_port(MCP_HOST, MCP_PORT, "MCP server"):
        print("[start.py] ERROR: MCP server did not start in time.")
        mcp_proc.terminate()
        sys.exit(1)

    # Step 2 — Start FastAPI app
    print(f"\n[2/2] Starting FastAPI app on port {final_port} ...")
    
    cmd = [
        sys.executable, "-m", "uvicorn",
        "main:app",
        "--host", "0.0.0.0",
        "--port", str(final_port),
    ]
    if not is_prod:
        cmd.append("--reload")

    try:
        subprocess.run(cmd)
    except KeyboardInterrupt:
        print("\n[start.py] Shutting down...")
    finally:
        mcp_proc.terminate()
        print("[start.py] MCP server stopped.")


if __name__ == "__main__":
    main()
