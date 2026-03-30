"""
Retrieval Agent
Handles all Weaviate vector search operations.
Used by all modes — Normal, Critique, Debate, Discussion.
All agents are grounded ONLY in the uploaded PDF context.
"""

import os
import requests
from typing import Any

import weaviate
import weaviate.classes.config as wvc
from weaviate.classes.init import Auth
from weaviate.classes.query import Filter, MetadataQuery

HF_API_KEY    = os.getenv("HF_API_KEY", "")
HF_EMBED_URL  = "https://api-inference.huggingface.co/pipeline/feature-extraction/nomic-ai/nomic-embed-text-v1"

WEAVIATE_URL     = os.getenv("WEAVIATE_URL", "")
WEAVIATE_API_KEY = os.getenv("WEAVIATE_API_KEY", "")

# ---------------------------------------------------------------------------
# Weaviate client — singleton
# ---------------------------------------------------------------------------
_weaviate_client = None

def get_weaviate_client():
    global _weaviate_client
    if _weaviate_client is None:
        _weaviate_client = weaviate.connect_to_weaviate_cloud(
            cluster_url=WEAVIATE_URL,
            auth_credentials=Auth.api_key(WEAVIATE_API_KEY),
        )
    return _weaviate_client


def ensure_collection_exists():
    client = get_weaviate_client()
    if not client.collections.exists("Document"):
        client.collections.create(
            name="Document",
            properties=[
                wvc.Property(name="content",     data_type=wvc.DataType.TEXT),
                wvc.Property(name="source_file", data_type=wvc.DataType.TEXT),
            ],
            vectorizer_config=wvc.Configure.Vectorizer.none(),
        )


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------
def get_embedding(text: str) -> list[float]:
    """Generate embedding via Hugging Face Inference API (nomic-embed-text-v1).
    Includes a small retry loop to handle "model loading" states (503).
    """
    import time
    headers = {"Authorization": f"Bearer {HF_API_KEY}"}
    payload = {"inputs": text}
    max_retries = 3
    
    for attempt in range(max_retries):
        try:
            resp = requests.post(HF_EMBED_URL, headers=headers, json=payload, timeout=30)
            if resp.status_code == 503: # Model loading
                print(f"[HF] Model is loading... retrying ({attempt+1}/{max_retries})")
                time.sleep(10)
                continue
            resp.raise_for_status()
            data = resp.json()
            # HF returns list[list[float]] for batch or list[float] for single
            if isinstance(data, list) and isinstance(data[0], list):
                return data[0]
            return data
        except Exception as exc:
            if attempt == max_retries - 1:
                raise RuntimeError(f"HuggingFace embedding final error after {max_retries} attempts: {exc}") from exc
            time.sleep(2)
    return [] # Should not reach here if raise_for_status called


# ---------------------------------------------------------------------------
# Core retrieval function
# ---------------------------------------------------------------------------
def retrieve_context(query: str, active_files: set, limit: int = 15) -> dict[str, Any]:
    """
    Retrieve relevant chunks from Weaviate for the given query.
    Returns dict with 'documents' and 'metadatas' lists.
    Only searches within the currently active/uploaded files.
    """
    if not active_files:
        return {"documents": [[]], "metadatas": [[]]}

    ensure_collection_exists()
    collection = get_weaviate_client().collections.get("Document")

    response = collection.query.near_vector(
        near_vector=get_embedding(query),
        limit=limit,
        filters=Filter.by_property("source_file").contains_any(list(active_files)),
        return_metadata=MetadataQuery(distance=True),
    )

    documents = [o.properties["content"]                          for o in response.objects]
    metadatas = [{"source_file": o.properties["source_file"]}    for o in response.objects]

    return {"documents": [documents], "metadatas": [metadatas]}


def add_to_vector_collection(splits, file_name: str) -> None:
    """Embed and store document chunks in Weaviate."""
    if not splits:
        return
    ensure_collection_exists()
    collection = get_weaviate_client().collections.get("Document")
    with collection.batch.dynamic() as batch:
        for split in splits:
            batch.add_object(
                properties={"content": split.page_content, "source_file": file_name},
                vector=get_embedding(split.page_content),
            )


def fetch_all_chunks_for_file(file_name: str, limit: int = 20) -> list[str]:
    """Fetch all stored chunks for a specific file — used for summarization."""
    ensure_collection_exists()
    collection = get_weaviate_client().collections.get("Document")
    resp = collection.query.fetch_objects(
        filters=Filter.by_property("source_file").equal(file_name),
        limit=limit,
    )
    return [obj.properties["content"] for obj in resp.objects]
