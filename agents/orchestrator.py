"""
LangGraph Orchestrator
Central state machine for the Intelligent Document Processor.

Graph flow:
    retrieve → route_mode → [normal|critique|debate|discussion] → respond

Performance notes:
  - Text modes (normal, critique): llama-3.3-70b-versatile — high quality
  - Voice modes (debate, discussion): llama-3.1-8b-instant — low latency
  - Voice retrieval uses 25 chunks vs 15 for text for richer context
"""

import os
import re as _re
from typing import Any, Literal, TypedDict

from groq import Groq
from langgraph.graph import StateGraph, END

from agents.retrieval_agent import retrieve_context
from agents.critique_agent   import get_critique_prompt
from agents.debate_agent     import get_debate_prompt
from agents.discussion_agent import get_discussion_prompt

# ---------------------------------------------------------------------------
# Models — use the high-quality model for voice too (quality > raw speed)
# ---------------------------------------------------------------------------
GROQ_API_KEY    = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL_TEXT = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_MODEL_VOICE = "llama-3.3-70b-versatile"   # rich, finessed voice responses

groq_client = Groq(api_key=GROQ_API_KEY)

# ---------------------------------------------------------------------------
# Response cleaner — strips LaTeX/math notation
# ---------------------------------------------------------------------------
def clean_response(text: str) -> str:
    if not text:
        return text
    text = _re.sub(r'\\\[.*?\\\]', '', text, flags=_re.DOTALL)
    text = _re.sub(r'\$\$.*?\$\$', '', text, flags=_re.DOTALL)
    text = _re.sub(r'\\\(.*?\\\)', '', text, flags=_re.DOTALL)
    text = _re.sub(r'(?<!\$)\$(?!\$).*?(?<!\$)\$(?!\$)', '', text)
    text = _re.sub(r'\\[a-zA-Z]+\{[^}]*\}', '', text)
    text = _re.sub(r'\\[a-zA-Z]+', '', text)
    text = _re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def clean_for_tts(text: str) -> str:
    """Strip markdown and formatting artifacts before passing text to TTS.
    Ensures spoken audio sounds natural — no asterisks, hashes, or symbols."""
    if not text:
        return text
    # Remove markdown headers
    text = _re.sub(r'^#{1,6}\s+', '', text, flags=_re.MULTILINE)
    # Remove bold and italic markers
    text = _re.sub(r'\*{1,3}([^*]+)\*{1,3}', r'\1', text)
    text = _re.sub(r'_{1,2}([^_]+)_{1,2}', r'\1', text)
    # Remove numbered list markers ("1. ", "2. ") — keep the text
    text = _re.sub(r'^\s*\d+\.\s+', '', text, flags=_re.MULTILINE)
    # Remove unordered list markers
    text = _re.sub(r'^\s*[-*+]\s+', '', text, flags=_re.MULTILINE)
    # Remove inline code and code blocks
    text = _re.sub(r'`{1,3}[^`]*`{1,3}', '', text)
    # Remove blockquotes
    text = _re.sub(r'^>\s+', '', text, flags=_re.MULTILINE)
    # Remove horizontal rules
    text = _re.sub(r'^[-*_]{3,}\s*$', '', text, flags=_re.MULTILINE)
    # Remove any remaining LaTeX/math
    text = clean_response(text)
    # Collapse excessive whitespace
    text = _re.sub(r'\n{3,}', '\n\n', text)
    text = _re.sub(r'  +', ' ', text)
    return text.strip()

# ---------------------------------------------------------------------------
# System prompts — detailed and thorough
# ---------------------------------------------------------------------------
NORMAL_SYSTEM_PROMPT = """You are an expert AI research assistant with deep analytical capability.

When answering questions:
- Provide COMPREHENSIVE, detailed responses — never give one-liner answers
- Structure your response with clear sections and bullet points where appropriate
- Always explain the "why" behind facts, not just the "what"
- Quote or closely reference specific parts of the document context
- If a concept has multiple dimensions, cover all of them
- Use examples from the document to illustrate points
- End with a brief synthesis or key takeaway
- If the context doesn't contain enough information, say so — never hallucinate
- NEVER use LaTeX or math symbols. Write equations in plain English.

Aim for responses that are thorough enough to be genuinely useful — 3 to 8 paragraphs depending on question complexity."""

CRITIQUE_SYSTEM_PROMPT_DETAILED = """You are a rigorous academic critic and intellectual challenger.

Your role:
- Provide a THOROUGH critical analysis — not a surface-level comment
- Break down the user's argument into its core claims and examine each one
- Identify logical gaps, unsupported assumptions, and missing evidence
- Use SPECIFIC quotes or references from the document context as counter-evidence
- Present alternative interpretations supported by the document
- Acknowledge what the user got right before challenging what they got wrong
- Structure your critique with clear sections: What's valid, What's problematic, What's missing
- Close with a constructive direction the argument could go
- NEVER use LaTeX or math symbols. Use plain English only.

Be sharp but constructive. Aim for 4 to 7 paragraphs of substantive critique."""

# ---------------------------------------------------------------------------
# Graph State
# ---------------------------------------------------------------------------
class DocumentState(TypedDict):
    query:        str
    mode:         str
    is_voice:     bool
    active_files: set
    context:      list[str]
    source_files: list[str]
    response:     str
    tts_response: str          # markdown-stripped version for TTS audio
    chat_history: list[dict]

# ---------------------------------------------------------------------------
# Node 1 — Retrieve context (more chunks for voice = richer debate/discussion)
# ---------------------------------------------------------------------------
def retrieve_node(state: DocumentState) -> DocumentState:
    # Voice gets 35 chunks for deep, evidence-rich responses
    limit  = 35 if state["is_voice"] else 15
    result = retrieve_context(state["query"], state["active_files"], limit=limit)

    documents    = result["documents"][0]
    metadatas    = result["metadatas"][0]
    source_files = list({m["source_file"] for m in metadatas})

    return {**state, "context": documents, "source_files": source_files}

# ---------------------------------------------------------------------------
# Node 2 — Route
# ---------------------------------------------------------------------------
def route_mode(state: DocumentState) -> Literal["normal", "critique", "debate", "discussion"]:
    return state["mode"]

# ---------------------------------------------------------------------------
# Node 3a — Normal Q&A — high quality, detailed
# ---------------------------------------------------------------------------
def normal_node(state: DocumentState) -> DocumentState:
    context  = "\n\n---\n\n".join(state["context"])
    messages = [{"role": "system", "content": NORMAL_SYSTEM_PROMPT}]

    for turn in state["chat_history"][:-1]:
        messages.append({"role": turn["role"], "content": turn["content"]})

    messages.append({
        "role": "user",
        "content": (
            f"Document Context (use this as your ONLY source of truth):\n\n{context}"
            f"\n\n---\n\nQuestion: {state['query']}"
        )
    })

    response = groq_client.chat.completions.create(
        model=GROQ_MODEL_TEXT,
        messages=messages,
        temperature=0.3,
        max_tokens=4096,
    )
    text = clean_response(response.choices[0].message.content)
    return {**state, "response": text, "tts_response": text}

# ---------------------------------------------------------------------------
# Node 3b — Critique — analytical and detailed
# ---------------------------------------------------------------------------
def critique_node(state: DocumentState) -> DocumentState:
    if not state["context"]:
        return {**state, "response": "No relevant content found in your documents to critique."}

    context  = "\n\n---\n\n".join(state["context"])

    # Build messages manually with the detailed critique prompt
    messages = [{"role": "system", "content": CRITIQUE_SYSTEM_PROMPT_DETAILED}]
    for turn in state["chat_history"][:-1]:
        messages.append({"role": turn["role"], "content": turn["content"]})
    messages.append({
        "role": "user",
        "content": f"Document Context:\n\n{context}\n\n---\n\nUser's argument/interpretation:\n{state['query']}"
    })

    response = groq_client.chat.completions.create(
        model=GROQ_MODEL_TEXT,
        messages=messages,
        temperature=0.4,
        max_tokens=3072,
    )
    text = clean_response(response.choices[0].message.content)
    return {**state, "response": text, "tts_response": text}

# ---------------------------------------------------------------------------
# Node 3c — Debate — high-quality model, finessed and detailed
# ---------------------------------------------------------------------------
def debate_node(state: DocumentState) -> DocumentState:
    if not state["context"]:
        return {**state, "response": "The documents don't contain enough information to debate this topic."}

    context  = "\n\n---\n\n".join(state["context"])
    messages = get_debate_prompt(context, state["query"], state["chat_history"])

    response = groq_client.chat.completions.create(
        model=GROQ_MODEL_VOICE,          # high-quality 70B model for rich voice responses
        messages=messages,
        temperature=0.65,
        max_tokens=2000,                 # enough for a thorough, finessed debate response
    )
    raw_text = clean_response(response.choices[0].message.content)
    tts_text = clean_for_tts(raw_text)   # strip markdown before TTS
    return {**state, "response": raw_text, "tts_response": tts_text}

# ---------------------------------------------------------------------------
# Node 3d — Deep Discussion — high-quality model, intellectually rich
# ---------------------------------------------------------------------------
def discussion_node(state: DocumentState) -> DocumentState:
    if not state["context"]:
        return {**state, "response": "I don't have enough document context to discuss this topic deeply."}

    context  = "\n\n---\n\n".join(state["context"])
    messages = get_discussion_prompt(context, state["query"], state["chat_history"])

    response = groq_client.chat.completions.create(
        model=GROQ_MODEL_VOICE,          # high-quality 70B model for rich voice responses
        messages=messages,
        temperature=0.5,
        max_tokens=2200,                 # enough for a deep, multi-layered discussion
    )
    raw_text = clean_response(response.choices[0].message.content)
    tts_text = clean_for_tts(raw_text)   # strip markdown before TTS
    return {**state, "response": raw_text, "tts_response": tts_text}

# ---------------------------------------------------------------------------
# Build graph
# ---------------------------------------------------------------------------
def build_graph():
    graph = StateGraph(DocumentState)
    graph.add_node("retrieve",   retrieve_node)
    graph.add_node("normal",     normal_node)
    graph.add_node("critique",   critique_node)
    graph.add_node("debate",     debate_node)
    graph.add_node("discussion", discussion_node)
    graph.set_entry_point("retrieve")
    graph.add_conditional_edges("retrieve", route_mode, {
        "normal": "normal", "critique": "critique",
        "debate": "debate", "discussion": "discussion",
    })
    for node in ["normal", "critique", "debate", "discussion"]:
        graph.add_edge(node, END)
    return graph.compile()

_graph = None
def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph

# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------
def run_agent(query, mode, is_voice, active_files, chat_history) -> dict[str, Any]:
    initial_state: DocumentState = {
        "query": query, "mode": mode, "is_voice": is_voice,
        "active_files": active_files, "context": [], "source_files": [],
        "response": "", "tts_response": "", "chat_history": chat_history,
    }
    result = get_graph().invoke(initial_state)
    return {
        "response":     result["response"],
        "tts_response": result.get("tts_response") or result["response"],
        "source_files": result["source_files"],
    }
