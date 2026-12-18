import math
from pathlib import Path
import sys

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from index_bm25 import BM25Index
from index_dense import DenseIndex
from app.services.hybrid_search import HybridSearcher, reciprocal_rank_fusion


def hit(chunk_id):
    return {"chunk_id": chunk_id, "citation": f"[{chunk_id}]", "title": chunk_id, "text": chunk_id, "score": 99.0}


def chunk(chunk_id, text, tokens):
    return {"chunk_id": chunk_id, "paper_id": chunk_id, "chunk_index": 0, "title": "", "text": text, "tokens": tokens}


CHUNKS = [
    chunk("A", "photon laser", ["photon", "laser"]),
    chunk("B", "light beam", ["light", "beam"]),
    chunk("C", "atom trap", ["atom", "trap"]),
]


def encoder(texts):
    """Fake embeddings that know "photon" and "light" mean the same."""
    return np.array([[("photon" in t) + ("light" in t), "atom" in t, 0.1] for t in texts], dtype=np.float32)


def make_searcher(**options):
    dense = DenseIndex(CHUNKS, model_name="fake", query_prefix="", encoder=encoder)
    return HybridSearcher(BM25Index(CHUNKS), dense, **options)


def test_rrf_scores_and_order():
    results = reciprocal_rank_fusion({"bm25": [hit("A"), hit("B")], "dense": [hit("B"), hit("C")]})
    assert [r["chunk_id"] for r in results] == ["B", "A", "C"]
    assert math.isclose(results[0]["score"], 1 / 62 + 1 / 61)
    assert math.isclose(results[1]["score"], 1 / 61)
    assert results[0]["ranks"] == {"bm25": 2, "dense": 1}


def test_rrf_ties_are_stable_and_input_is_unchanged():
    first, second = hit("B"), hit("A")
    results = reciprocal_rank_fusion({"bm25": [first], "dense": [second]})
    assert [r["chunk_id"] for r in results] == ["A", "B"]
    assert first["score"] == 99.0


def test_rrf_weights():
    rankings = {"bm25": [hit("A")], "dense": [hit("B")]}
    assert reciprocal_rank_fusion(rankings, {"bm25": 1, "dense": 2})[0]["chunk_id"] == "B"
    assert [r["chunk_id"] for r in reciprocal_rank_fusion(rankings, {"bm25": 1, "dense": 0})] == ["A"]


def test_hybrid_finds_exact_words_and_meaning():
    results = make_searcher().search("photon", top_k=2)
    assert [r["chunk_id"] for r in results] == ["A", "B"]  # B shares no word with the query
    assert "bm25" in results[0]["ranks"] and "bm25" not in results[1]["ranks"]


def test_empty_query_and_top_k():
    assert make_searcher().search("  ") == []
    assert make_searcher().search("photon", top_k=0) == []
    assert len(make_searcher().search("photon", top_k=1)) == 1


def test_indexes_from_different_chunks_are_rejected():
    dense = DenseIndex(CHUNKS[:2], model_name="fake", query_prefix="", encoder=encoder)
    with pytest.raises(ValueError):
        HybridSearcher(BM25Index(CHUNKS), dense)
