"""
Google Drive Service
Handles authentication, listing PDFs, and downloading files from Google Drive
"""

import os
import sys
import socket
import wsgiref.simple_server
import wsgiref.util
from io import BytesIO
from typing import Any, Optional

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload


class GoogleDriveMCPServer:
    """Google Drive Service for OAuth2 auth, listing, searching, and downloading PDFs"""

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    SCOPES = ['https://www.googleapis.com/auth/drive.readonly']
    TOKEN_PATH = os.path.join(BASE_DIR, 'token.json')
    CREDENTIALS_PATH = os.path.join(BASE_DIR, 'credentials.json')

    def __init__(self):
        self.creds: Optional[Credentials] = None
        self.service = None
        sys.stderr.write(f"[DEBUG] BASE_DIR: {self.BASE_DIR}\n")
        sys.stderr.write(f"[DEBUG] CREDENTIALS_PATH: {self.CREDENTIALS_PATH}\n")
        sys.stderr.write(f"[DEBUG] TOKEN_PATH: {self.TOKEN_PATH}\n")
        sys.stderr.write(f"[DEBUG] Credentials exists: {os.path.exists(self.CREDENTIALS_PATH)}\n")
        sys.stderr.write(f"[DEBUG] Token exists: {os.path.exists(self.TOKEN_PATH)}\n")

    def authenticate(self, force_new: bool = False, auth_url_callback=None) -> bool:
        """
        Authenticate with Google Drive using OAuth2.

        Args:
            force_new: If True, delete existing token to force a fresh login.
            auth_url_callback: Optional callback that receives the auth URL string.

        Returns:
            True if authentication succeeded, False otherwise.
        """
        # Allow HTTP redirect for local OAuth testing
        os.environ['OAUTHLIB_INSECURE_TRANSPORT'] = '1'

        if force_new and os.path.exists(self.TOKEN_PATH):
            sys.stderr.write("[DEBUG] Deleting existing token for fresh login\n")
            os.remove(self.TOKEN_PATH)
            self.creds = None

        # Load existing credentials
        if os.path.exists(self.TOKEN_PATH):
            self.creds = Credentials.from_authorized_user_file(self.TOKEN_PATH, self.SCOPES)

        # Refresh or obtain new credentials
        if not self.creds or not self.creds.valid:
            if self.creds and self.creds.expired and self.creds.refresh_token:
                try:
                    self.creds.refresh(Request())
                except Exception as e:
                    sys.stderr.write(f"[DEBUG] Token refresh failed: {e}\n")
                    self.creds = None

            if not self.creds:
                if not os.path.exists(self.CREDENTIALS_PATH):
                    sys.stderr.write("[ERROR] credentials.json not found\n")
                    return False

                flow = InstalledAppFlow.from_client_secrets_file(
                    self.CREDENTIALS_PATH, self.SCOPES
                )

                if auth_url_callback:
                    # Find a free port dynamically
                    sock = socket.socket()
                    sock.bind(('localhost', 0))
                    port = sock.getsockname()[1]
                    sock.close()

                    redirect_uri = f'http://localhost:{port}/'
                    flow.redirect_uri = redirect_uri
                    auth_url, _ = flow.authorization_url(prompt='consent')

                    # Notify caller of the URL before blocking
                    auth_url_callback(auth_url)

                    # WSGI app that captures the OAuth redirect URI
                    authorization_response = None

                    def simple_app(environ, start_response):
                        nonlocal authorization_response
                        # Capture any GET to "/" (the redirect target)
                        if environ.get("PATH_INFO") == "/":
                            authorization_response = wsgiref.util.request_uri(environ)
                            start_response("200 OK", [("Content-type", "text/plain")])
                            return [b"Authentication successful! You can close this window."]
                        # Gracefully handle favicon / other browser requests
                        start_response("404 Not Found", [("Content-type", "text/plain")])
                        return [b"Not found"]

                    httpd = wsgiref.simple_server.make_server('localhost', port, simple_app)
                    httpd.timeout = 120  # 2-minute timeout for user to complete login

                    # Loop until we receive the actual OAuth callback (browsers may
                    # send a favicon request before the real redirect)
                    while not authorization_response:
                        httpd.handle_request()

                    if authorization_response:
                        flow.fetch_token(authorization_response=authorization_response)
                        self.creds = flow.credentials
                    else:
                        sys.stderr.write("[ERROR] Did not receive OAuth callback\n")
                        return False
                else:
                    self.creds = flow.run_local_server(port=0)

            # Persist token for future runs
            with open(self.TOKEN_PATH, 'w') as token_file:
                token_file.write(self.creds.to_json())

        # Build the Drive API service
        try:
            self.service = build('drive', 'v3', credentials=self.creds)
            return True
        except Exception as e:
            sys.stderr.write(f"[ERROR] Failed to build Drive service: {e}\n")
            return False

    def list_pdfs(self, page_size: int = 100) -> list[dict[str, Any]]:
        """
        List all PDF files in Google Drive.

        Args:
            page_size: Maximum number of files to return.

        Returns:
            List of file dicts with id, name, size, modified, and link.
        """
        if not self.service:
            if not self.authenticate():
                return []

        try:
            results = self.service.files().list(
                q="mimeType='application/pdf' and trashed=false",
                pageSize=page_size,
                fields="files(id, name, size, modifiedTime, webViewLink)",
                orderBy="modifiedTime desc"
            ).execute()

            return [
                {
                    'id': f['id'],
                    'name': f['name'],
                    'size': int(f.get('size', 0)),
                    'modified': f.get('modifiedTime', ''),
                    'link': f.get('webViewLink', '')
                }
                for f in results.get('files', [])
            ]
        except Exception as e:
            sys.stderr.write(f"[ERROR] Error listing PDFs: {e}\n")
            return []

    def download_file(self, file_id: str) -> Optional[bytes]:
        """
        Download a file from Google Drive.

        Args:
            file_id: Google Drive file ID.

        Returns:
            File content as bytes, or None on failure.
        """
        if not self.service:
            if not self.authenticate():
                return None

        try:
            request = self.service.files().get_media(fileId=file_id)
            file_buffer = BytesIO()
            downloader = MediaIoBaseDownload(file_buffer, request)

            done = False
            while not done:
                status, done = downloader.next_chunk()
                if status:
                    sys.stderr.write(f"[DEBUG] Download {int(status.progress() * 100)}%\n")

            file_buffer.seek(0)
            return file_buffer.read()
        except Exception as e:
            sys.stderr.write(f"[ERROR] Error downloading file {file_id}: {e}\n")
            return None

    def get_file_info(self, file_id: str) -> Optional[dict[str, Any]]:
        """
        Get metadata for a specific file.

        Args:
            file_id: Google Drive file ID.

        Returns:
            File metadata dict or None on failure.
        """
        if not self.service:
            if not self.authenticate():
                return None

        try:
            file = self.service.files().get(
                fileId=file_id,
                fields="id, name, size, modifiedTime, mimeType, webViewLink"
            ).execute()

            return {
                'id': file['id'],
                'name': file['name'],
                'size': int(file.get('size', 0)),
                'modified': file.get('modifiedTime', ''),
                'mime_type': file.get('mimeType', ''),
                'link': file.get('webViewLink', '')
            }
        except Exception as e:
            sys.stderr.write(f"[ERROR] Error getting file info for {file_id}: {e}\n")
            return None

    def search_pdfs(self, query: str, page_size: int = 50) -> list[dict[str, Any]]:
        """
        Search for PDF files by name.

        Args:
            query: Search term to match against file names.
            page_size: Maximum number of results.

        Returns:
            List of matching file dicts.
        """
        if not self.service:
            if not self.authenticate():
                return []

        try:
            # Escape single quotes in the query to avoid Drive API syntax errors
            safe_query = query.replace("'", "\\'")
            search_query = (
                f"mimeType='application/pdf' and trashed=false "
                f"and name contains '{safe_query}'"
            )

            results = self.service.files().list(
                q=search_query,
                pageSize=page_size,
                fields="files(id, name, size, modifiedTime, webViewLink)",
                orderBy="modifiedTime desc"
            ).execute()

            return [
                {
                    'id': f['id'],
                    'name': f['name'],
                    'size': int(f.get('size', 0)),
                    'modified': f.get('modifiedTime', ''),
                    'link': f.get('webViewLink', '')
                }
                for f in results.get('files', [])
            ]
        except Exception as e:
            sys.stderr.write(f"[ERROR] Error searching PDFs: {e}\n")
            return []

    def is_authenticated(self) -> bool:
        """Return True if the Drive service is initialised."""
        return self.service is not None


# ---------------------------------------------------------------------------
# Singleton helper
# ---------------------------------------------------------------------------

_gdrive_server: Optional[GoogleDriveMCPServer] = None


def get_gdrive_server() -> GoogleDriveMCPServer:
    """Return (creating if necessary) the shared GoogleDriveMCPServer instance."""
    global _gdrive_server
    if _gdrive_server is None:
        _gdrive_server = GoogleDriveMCPServer()
    return _gdrive_server