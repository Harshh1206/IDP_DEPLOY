"""
FastAPI Backend — Intelligent Document Processor
Replaces Streamlit. Serves index.html and exposes REST API
consumed by the React frontend.
"""

import os
import base64
import logging
import tempfile
import threading
import warnings
import re as _re
from datetime import datetime, timezone
from typing import Any, Dict, List

warnings.filterwarnings("ignore", category=ResourceWarning)
logging.getLogger('googleapiclient.discovery_cache').setLevel(logging.WARNING)

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from groq import Groq
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sqlalchemy import Column, DateTime, Integer, String, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

from mcp_client import get_gdrive_wrapper
from agents.orchestrator import run_agent
from agents.retrieval_agent import add_to_vector_collection, fetch_all_chunks_for_file
from voice.stt import transcribe_audio
from voice.tts import synthesize_speech

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL   = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    # Use local default for dev, but warn if it's missing entirely
    DATABASE_URL = "postgresql+psycopg2://postgres:password@localhost:5432/idp"
    print(f"[main.py] WARNING: DATABASE_URL not set, defaulting to local PostgreSQL")
groq_client = Groq(api_key=GROQ_API_KEY)

# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------
engine       = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(bind=engine)
Base         = declarative_base()

class FileMeta(Base):
    __tablename__ = "files"
    id          = Column(Integer, primary_key=True)
    file_name   = Column(String, unique=True, index=True, nullable=False)
    file_size   = Column(Integer, nullable=False)
    uploaded_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    source      = Column(String, default="upload")

Base.metadata.create_all(bind=engine)

# ---------------------------------------------------------------------------
# In-memory state (single-user demo)
# ---------------------------------------------------------------------------
state: Dict[str, Any] = {
    "active_files":  set(),
    "chat_history":  [],
    "voice_history": [],
    "gdrive_auth": {
        "url": None, "done": False,
        "success": False, "error": None, "in_progress": False,
    },
}
gdrive = get_gdrive_wrapper(use_mcp=False)

# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(title="IDP API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
SUMMARY_PROMPT = """You are a senior research analyst producing a comprehensive, expert-grade document summary. Your goal is to give the reader a thorough, precise understanding of the document.

Produce a structured summary with ALL of the following sections:

**Document Overview**
A precise 3-5 sentence description of what this document is, its purpose, scope, and intended audience.

**Core Arguments & Central Thesis**
What is the document fundamentally arguing, proposing, or demonstrating? Explain the central thesis or purpose in detail.

**Key Topics & Themes**
Identify and explain the 4-7 major topics, themes, or subject areas covered. For each, give a 2-3 sentence explanation of how the document treats it.

**Critical Facts, Figures & Evidence**
List the most important specific data points, statistics, findings, case studies, or concrete evidence presented. Be precise — include specific numbers, names, or findings where available.

**Methodologies or Frameworks Used**
Describe any methodologies, frameworks, models, or analytical approaches the document employs.

**Key Conclusions & Outcomes**
What are the document's main conclusions, results, or final positions? What does it ultimately establish or recommend?

**Implications & Recommendations**
What actions, changes, or further work does the document suggest or imply? Who should act on this and how?

**Limitations & Gaps**
What does the document acknowledge as its own limitations, open questions, or areas needing further work?

**Key Terms & Definitions**
Define the 3-5 most important domain-specific or technical terms introduced or used throughout the document.

Rules:
- Use ONLY the provided document content — never hallucinate or add external information
- Be specific and precise — vague summaries are unacceptable
- Use **bold** for key terms and section headers
- Use clear bullet points under each section
- If a section cannot be filled from the document, write "Not addressed in the provided content" rather than guessing"""

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def sanitize_filename(filename: str) -> str:
    name, ext = os.path.splitext(filename)
    name = _re.sub(r'[^\w]', '_', name)
    name = _re.sub(r'_+', '_', name).strip('_')
    return name + ext

def process_document(content: bytes) -> list:
    with tempfile.NamedTemporaryFile("wb", suffix=".pdf", delete=False) as tmp:
        tmp.write(content)
        tmp_path = tmp.name
    try:
        docs     = PyMuPDFLoader(tmp_path).load()
        splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=150)
        return splitter.split_documents(docs)
    finally:
        os.unlink(tmp_path)

def summarize_text(text: str) -> str:
    response = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": SUMMARY_PROMPT},
            {"role": "user",   "content": text},
        ],
        temperature=0.2, max_tokens=3500,
    )
    return response.choices[0].message.content

# ---------------------------------------------------------------------------
# Routes — UI
# ---------------------------------------------------------------------------
@app.get("/")
def serve_ui():
    return FileResponse("index.html")

@app.get("/api/health")
def health():
    return {"status": "ok"}

# ---------------------------------------------------------------------------
# Routes — Files
# ---------------------------------------------------------------------------
@app.get("/api/files")
def get_files():
    return {"files": sorted(list(state["active_files"]))}

@app.delete("/api/files/clear")
def clear_files():
    state["active_files"].clear()
    state["chat_history"].clear()
    state["voice_history"].clear()
    return {"ok": True}

@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)):
    content   = await file.read()
    file_name = sanitize_filename(file.filename)
    splits    = process_document(content)
    if not splits:
        raise HTTPException(400, f"{file.filename}: no text extracted")
    db = SessionLocal()
    try:
        if not db.query(FileMeta).filter_by(file_name=file_name).first():
            db.add(FileMeta(file_name=file_name, file_size=len(content),
                            uploaded_at=datetime.now(timezone.utc), source="upload"))
            db.commit()
    finally:
        db.close()
    add_to_vector_collection(splits, file_name)
    state["active_files"].add(file_name)
    return {"ok": True, "file_name": file_name, "chunks": len(splits)}

# ---------------------------------------------------------------------------
# Routes — Chat
# ---------------------------------------------------------------------------
class ChatRequest(BaseModel):
    message: str
    mode:    str = "normal"

@app.post("/api/chat")
def chat(req: ChatRequest):
    if not state["active_files"]:
        return {"response": "Please load some documents first.", "sources": []}
    state["chat_history"].append({"role": "user", "content": req.message})
    result = run_agent(
        query=req.message, mode=req.mode, is_voice=False,
        active_files=state["active_files"], chat_history=state["chat_history"],
    )
    state["chat_history"].append({"role": "assistant", "content": result["response"]})
    return {"response": result["response"], "sources": result["source_files"]}

@app.delete("/api/chat/clear")
def clear_chat():
    state["chat_history"].clear()
    return {"ok": True}

# ---------------------------------------------------------------------------
# Routes — Voice
# ---------------------------------------------------------------------------
@app.post("/api/voice")
async def voice_endpoint(audio: UploadFile = File(...), mode: str = Form("debate")):
    if not state["active_files"]:
        raise HTTPException(400, "No documents loaded")
    audio_bytes = await audio.read()
    mime_type   = audio.content_type or "audio/webm"
    transcript  = transcribe_audio(audio_bytes, mime_type)
    if not transcript:
        raise HTTPException(400, "Could not transcribe audio")
    state["voice_history"].append({"role": "user", "content": transcript})
    result = run_agent(
        query=transcript, mode=mode, is_voice=True,
        active_files=state["active_files"], chat_history=state["voice_history"],
    )
    response_text = result["response"]
    tts_text      = result.get("tts_response") or response_text   # clean text for TTS
    state["voice_history"].append({"role": "assistant", "content": response_text})
    audio_out = synthesize_speech(tts_text)   # feed clean prose to TTS
    audio_b64 = base64.b64encode(audio_out).decode() if audio_out else ""
    return {"transcript": transcript, "response": response_text,
            "audio_b64": audio_b64, "sources": result["source_files"]}

@app.delete("/api/voice/clear")
def clear_voice():
    state["voice_history"].clear()
    return {"ok": True}

# ---------------------------------------------------------------------------
# Routes — Summarize
# ---------------------------------------------------------------------------
@app.post("/api/summarize")
def summarize():
    if not state["active_files"]:
        return {"summaries": []}
    summaries = []
    for file in sorted(state["active_files"]):
        chunks = fetch_all_chunks_for_file(file, limit=50)   # fetch up to 50 chunks for rich summaries
        if chunks:
            combined = "\n\n".join(chunks)
            summary  = summarize_text(combined)
            summaries.append({"file": file, "summary": summary})
    return {"summaries": summaries}

# ---------------------------------------------------------------------------
# Routes — Google Drive
# ---------------------------------------------------------------------------
@app.get("/api/gdrive/status")
def gdrive_status():
    auth = state["gdrive_auth"]
    try:
        authenticated = gdrive._direct().is_authenticated()
    except Exception:
        authenticated = False
    return {"authenticated": authenticated, "in_progress": auth["in_progress"],
            "url": auth["url"], "done": auth["done"],
            "success": auth["success"], "error": auth["error"]}

@app.post("/api/gdrive/auth")
def gdrive_auth_start():
    auth = state["gdrive_auth"]
    auth.update({"url": None, "done": False, "success": False, "error": None, "in_progress": True})
    def _do_auth():
        def _url_cb(url: str):
            auth["url"] = url
        try:
            ok = gdrive.authenticate(force_new=True, auth_url_callback=_url_cb)
            auth["success"] = ok
            if not ok:
                auth["error"] = "Authentication failed — check credentials.json"
        except Exception as exc:
            auth["success"] = False
            auth["error"]   = str(exc)
        finally:
            auth["done"]        = True
            auth["in_progress"] = False
    threading.Thread(target=_do_auth, daemon=True).start()
    return {"ok": True}

@app.get("/api/gdrive/list")
def gdrive_list(page_size: int = 100):
    return {"files": gdrive.list_pdfs(page_size)}

@app.get("/api/gdrive/search")
def gdrive_search(q: str, page_size: int = 50):
    return {"files": gdrive.search_pdfs(q, page_size)}

class GDriveImportRequest(BaseModel):
    files: List[Dict[str, Any]]

@app.post("/api/gdrive/import")
def gdrive_import(req: GDriveImportRequest):
    imported = []
    db = SessionLocal()
    try:
        for fi in req.files:
            file_bytes = gdrive.download_file(fi["id"])
            if not file_bytes:
                continue
            file_name = sanitize_filename(fi["name"])
            splits    = process_document(file_bytes)
            if not splits:
                continue
            if not db.query(FileMeta).filter_by(file_name=file_name).first():
                db.add(FileMeta(file_name=file_name, file_size=fi.get("size", 0),
                                uploaded_at=datetime.now(timezone.utc), source="gdrive"))
                db.commit()
            add_to_vector_collection(splits, file_name)
            state["active_files"].add(file_name)
            imported.append(file_name)
    finally:
        db.close()
    return {"ok": True, "imported": imported}
