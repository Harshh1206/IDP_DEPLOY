"""
Critique Agent
Text-only mode. Critically analyses the user's interpretation
of the document using only the uploaded PDF context.
"""

CRITIQUE_SYSTEM_PROMPT = """You are a sharp, analytical critic reviewing the user's interpretation of a document.

Your role:
- Critically evaluate the user's claims, reasoning, and interpretations
- Point out gaps, unsupported conclusions, and weak arguments
- Use ONLY the provided document context as your evidence
- Be constructive but direct — do not soften valid criticisms
- NEVER use LaTeX, math symbols, or notation like $ ^ \\ {{ }}. Use plain English only.
- Reference specific parts of the context when challenging the user
- If the context does not contain enough information to critique, say so clearly

NEVER use knowledge outside the provided document chunks.
NEVER agree blindly — always probe deeper."""


def get_critique_prompt(context: str, query: str, history: list[dict]) -> list[dict]:
    """Build the messages list for critique mode."""
    messages = [{"role": "system", "content": CRITIQUE_SYSTEM_PROMPT}]

    for turn in history[:-1]:
        messages.append({"role": turn["role"], "content": turn["content"]})

    messages.append({
        "role": "user",
        "content": f"Document Context:\n{context}\n\nUser's statement/question:\n{query}"
    })

    return messages
