"""Qdrant must give the same results as the file indexes. Runs Qdrant in memory: no server, no model download."""
import math
from pathlib import Path
import random
import sys

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

import index_qdrant
from index_bm25 import BM25Index
from index_dense import DenseIndex
from index_qdrant import QdrantIndex, bm25_document_vector, open_client, term_id
from preprocess import tokenize
from app import config
from app.services.hybrid_search import HybridSearcher
from app.services.qdrant_search import QdrantSearcher

WORDS = ("photon laser light beam atom trap noise entanglement decoherence qubit spin cavity field "
         "measurement state channel kraus operator vacuum squeezed gate error").split()
QUERIES = ["photon laser", "noise destroys entanglement", "kraus operator channel channel", "qubit gate error",
           "squeezed vacuum state", "atom", "nothing matches xyzzy"]


def make_chunks(count=40, seed=7):
    """Chunks of different lengths with repeated words, so k1, b and IDF all matter."""
    rng = random.Random(seed)
    chunks = []
    for number in range(count):
        text = " ".join(rng.choice(WORDS) for _ in range(rng.randint(3, 30)))
        chunks.append({"chunk_id": f"p{number % 7}#{number}", "paper_id": f"p{number % 7}",
                       "chunk_index": number, "title": f"Paper {number % 7}", "text": text,
                       "tokens": tokenize(text)})
    return chunks


def encoder(texts):
    """Fake embeddings: one number per word, so similar texts get similar vectors."""
    return np.array([[text.count(word) for word in WORDS] for text in texts], dtype=np.float32) + 0.01


def make_index(chunks=None, **options):
    index = QdrantIndex(open_client(path=":memory:"), encoder=encoder)
    index.build(make_chunks() if chunks is None else chunks, model_name="fake", **options)
    return index


def scores(results):
    return [(hit["chunk_id"], hit["score"]) for hit in results]


def tie_order(results):
    """Scores equal in the first 5 decimals are ties: float32 rounding may order them either way."""
    return sorted(results, key=lambda hit: (-round(hit["score"], 5), hit["chunk_id"]))


def assert_same_results(expected, actual):
    assert len(actual) == len(expected)
    expected, actual = tie_order(expected), tie_order(actual)
    assert [hit["chunk_id"] for hit in actual] == [hit["chunk_id"] for hit in expected]
    for want, got in zip(expected, actual):
        assert math.isclose(got["score"], want["score"], rel_tol=1e-5, abs_tol=1e-5)
        assert got["text"] == want["text"] and got["title"] == want["title"]
        assert got["paper_id"] == want["paper_id"] and got["citation"] == want["citation"]


@pytest.mark.parametrize("query", QUERIES)
def test_bm25_matches_our_bm25(query):
    chunks = make_chunks()
    assert_same_results(BM25Index(chunks).search(query, top_k=50), make_index(chunks).search_bm25(query, top_k=50))


def test_bm25_uses_our_k1_and_b():
    chunks = make_chunks()
    expected = BM25Index(chunks)
    expected.set_parameters(0.9, 0.4)
    actual = make_index(chunks, k1=0.9, b=0.4)
    assert_same_results(expected.search("noise noise state", top_k=50), actual.search_bm25("noise noise state", top_k=50))


@pytest.mark.parametrize("query", QUERIES)
def test_dense_matches_our_dense_search(query):
    chunks = make_chunks()
    expected = DenseIndex(chunks, model_name="fake", query_prefix="", encoder=encoder)
    assert_same_results(expected.search(query, top_k=50), make_index(chunks).search_dense(query, top_k=50))


@pytest.mark.parametrize("query", QUERIES)
def test_hybrid_matches_file_hybrid_search(query):
    chunks = make_chunks()
    files = HybridSearcher(BM25Index(chunks), DenseIndex(chunks, model_name="fake", query_prefix="", encoder=encoder))
    qdrant = QdrantSearcher(make_index(chunks))
    expected, actual = files.search(query, top_k=10), qdrant.search(query, top_k=10)
    assert_same_results(expected, actual)
    assert [hit["ranks"] for hit in actual] == [hit["ranks"] for hit in expected]


def test_weights_can_turn_a_search_off():
    index = make_index()
    only_bm25 = QdrantSearcher(index, dense_weight=0).search("photon", top_k=50)
    assert only_bm25 and all(set(hit["ranks"]) == {"bm25"} for hit in only_bm25)
    assert QdrantSearcher(index).search("  ") == [] and QdrantSearcher(index).search("photon", top_k=0) == []


def test_vectors_of_the_dense_index_file_are_reused(tmp_path):
    chunks = make_chunks()
    saved = DenseIndex(chunks, model_name="fake", query_prefix="", encoder=encoder)
    saved.save(tmp_path / "dense.npz")

    def no_model(texts):
        raise AssertionError("every vector should come from the file")

    index = QdrantIndex(open_client(path=":memory:"), encoder=no_model)
    index.build(chunks, model_name="fake", dense_index_path=tmp_path / "dense.npz")
    assert index.client.count(index.collection).count == len(chunks)


def test_add_replaces_and_adds_chunks_without_rebuilding():
    chunks = make_chunks()
    index = make_index(chunks)
    average = index.settings["avg_doc_length"]
    changed = {**chunks[0], "text": "xenon", "tokens": tokenize("xenon")}
    new = {**chunks[1], "chunk_id": "new#0", "text": "xenon xenon", "tokens": tokenize("xenon xenon")}
    index.add([changed, new])

    assert index.client.count(index.collection).count == len(chunks) + 1
    assert {hit["chunk_id"] for hit in index.search_bm25("xenon", top_k=5)} == {chunks[0]["chunk_id"], "new#0"}
    assert index.settings["avg_doc_length"] == average


def test_chunks_without_text_or_tokens_are_skipped():
    chunks = make_chunks(5) + [{"chunk_id": "empty#0", "text": " ", "tokens": []}]
    assert make_index(chunks).client.count("chunks").count == 5


def test_document_weights_follow_the_bm25_formula():
    vector = bm25_document_vector(["spin", "spin", "gate"], k1=1.5, b=0.75, avg_doc_length=6)
    weights = dict(zip(vector.indices, vector.values))
    length_norm = 1 - 0.75 + 0.75 * 3 / 6
    assert math.isclose(weights[term_id("spin")], 2 * 2.5 / (2 + 1.5 * length_norm))
    assert math.isclose(weights[term_id("gate")], 1 * 2.5 / (1 + 1.5 * length_norm))


def test_words_with_the_same_hash_are_rejected(monkeypatch):
    monkeypatch.setattr(index_qdrant, "term_id", lambda term: 1)
    with pytest.raises(ValueError, match="same hash"):
        make_index()


def test_missing_collection_is_reported():
    with pytest.raises(FileNotFoundError, match="--build"):
        QdrantSearcher(QdrantIndex(open_client(path=":memory:"), encoder=encoder))


def test_search_backend_setting(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    monkeypatch.setattr(config, "ENV_FILE", env_file)
    monkeypatch.delenv("SEARCH_BACKEND", raising=False)
    monkeypatch.setattr(config.read_setting, "__defaults__", (None, env_file))
    assert config.search_backend() == "files"
    env_file.write_text("SEARCH_BACKEND=Qdrant\n", encoding="utf-8")
    assert config.search_backend() == "qdrant"
    env_file.write_text("SEARCH_BACKEND=elastic\n", encoding="utf-8")
    with pytest.raises(ValueError):
        config.search_backend()


def test_localhost_becomes_127_0_0_1():
    """On Windows, requests to localhost wait ~2 s for IPv6 first."""
    client = open_client("http://localhost:6333")
    assert "127.0.0.1" in client.init_options["url"]
