"""Three embedding models behind one interface.

Usage:
    emb = get_embedder("e5-large")
    vectors = emb.embed_documents(["...", "..."])
    query_vector = emb.embed_query("...")

Some models were trained with a prefix that tells them whether a text is a
question or a document. Leaving the prefix out silently lowers quality.
"""
from functools import lru_cache

import httpx
import numpy as np

from app.config import EMBED_DEVICE, OLLAMA_URL


class Embedder:
    def __init__(self, name, table, dim, query_prefix="", doc_prefix=""):
        self.name = name
        self.table = table        # pgvector table that stores this model's vectors
        self.dim = dim            # vector length; must match the table column
        self.query_prefix = query_prefix
        self.doc_prefix = doc_prefix

    def embed_documents(self, texts: list[str]) -> list[np.ndarray]:
        return self._checked([self.doc_prefix + t for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._checked([self.query_prefix + text])[0]

    def _checked(self, texts: list[str]) -> list[np.ndarray]:
        vectors = self._embed(texts)
        for v in vectors:
            if len(v) != self.dim:   # fail loudly instead of storing garbage
                raise ValueError(f"{self.name}: got {len(v)} dims, expected {self.dim}")
        return vectors

    def _embed(self, texts: list[str]) -> list[np.ndarray]:
        raise NotImplementedError   # each backend implements this


class HuggingFaceEmbedder(Embedder):
    """Runs a Hugging Face model in this Python process."""

    def __init__(self, hf_id, **kwargs):
        super().__init__(**kwargs)
        from sentence_transformers import SentenceTransformer  # slow import, so here
        self.model = SentenceTransformer(hf_id, device=EMBED_DEVICE)

    def _embed(self, texts):
        return list(self.model.encode(texts, batch_size=16, normalize_embeddings=True))


class OllamaEmbedder(Embedder):
    """Asks the local Ollama server for embeddings over HTTP."""

    def __init__(self, ollama_model, **kwargs):
        super().__init__(**kwargs)
        self.ollama_model = ollama_model

    def _embed(self, texts):
        r = httpx.post(f"{OLLAMA_URL}/api/embed", timeout=120,
                       json={"model": self.ollama_model, "input": texts})
        r.raise_for_status()
        return [np.array(v, dtype=np.float32) for v in r.json()["embeddings"]]


# name -> how to build it. Prefixes come from each model's documentation.
MODELS = {
    # BGE-M3: no prefix needed for dense retrieval.
    "bge-m3": lambda: HuggingFaceEmbedder(
        "BAAI/bge-m3", name="bge-m3", table="emb_bge_m3", dim=1024),
    # multilingual-e5: "query: " for questions, "passage: " for documents.
    "e5-large": lambda: HuggingFaceEmbedder(
        "intfloat/multilingual-e5-large", name="e5-large", table="emb_e5_large",
        dim=1024, query_prefix="query: ", doc_prefix="passage: "),
    # nomic-embed-text (mainly English): "search_query: " / "search_document: ".
    "nomic": lambda: OllamaEmbedder(
        "nomic-embed-text", name="nomic", table="emb_nomic", dim=768,
        query_prefix="search_query: ", doc_prefix="search_document: "),
}


@lru_cache(maxsize=None)   # load each model once per process
def get_embedder(name: str) -> Embedder:
    if name not in MODELS:
        raise ValueError(f"unknown embedding model {name!r}; choose from {list(MODELS)}")
    return MODELS[name]()
