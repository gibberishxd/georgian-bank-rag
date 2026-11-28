"""Prefix and dimension logic, tested with a fake backend (no model download)."""
import numpy as np
import pytest

from app.embeddings import Embedder


class FakeEmbedder(Embedder):
    def __init__(self, **kwargs):
        super().__init__(name="fake", table="emb_fake", dim=3, **kwargs)
        self.seen = []

    def _embed(self, texts):
        self.seen.extend(texts)
        return [np.zeros(self.dim) for _ in texts]


def test_query_and_document_prefixes_are_added():
    emb = FakeEmbedder(query_prefix="query: ", doc_prefix="passage: ")
    emb.embed_query("რა არის?")
    emb.embed_documents(["ტექსტი"])
    assert emb.seen == ["query: რა არის?", "passage: ტექსტი"]


def test_wrong_vector_size_is_rejected():
    emb = FakeEmbedder()
    emb._embed = lambda texts: [np.zeros(5) for _ in texts]
    with pytest.raises(ValueError, match="expected 3"):
        emb.embed_query("x")
