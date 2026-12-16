import json
import math
from pathlib import Path
import sys
import tempfile

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import index_dense
from scripts.index_dense import BGE_QUERY_PREFIX, DenseIndex, default_query_prefix, make_passage

FIXTURE_CHUNKS = [
    {
        "chunk_id": "D1",
        "paper_id": "paper_001",
        "chunk_index": 0,
        "title": "Quantum Physics",
        "text": "Quantum quantum physics",
        "tokens": ["quantum", "quantum", "physics"]
    },
    {
        "chunk_id": "D2",
        "paper_id": "paper_002",
        "chunk_index": 0,
        "title": "Quantum Computing",
        "text": "Quantum computing",
        "tokens": ["quantum", "computing"]
    },
    {
        "chunk_id": "D3",
        "paper_id": "paper_003",
        "chunk_index": 0,
        "title": "Physics Experiment",
        "text": "Physics experiment",
        "tokens": ["physics", "experiment"]
    }
]

VOCABULARY = ["quantum", "physics", "computing", "experiment"]


def word_count_encoder(texts):
    return np.array([[text.lower().count(word) for word in VOCABULARY] for text in texts], dtype=np.float32)


def make_index(chunks=FIXTURE_CHUNKS, **options):
    options.setdefault("query_prefix", "")
    return DenseIndex(chunks, model_name="fake-model", encoder=word_count_encoder, **options)


def close(actual, expected):
    return math.isclose(actual, expected, rel_tol=1e-5, abs_tol=1e-5)


def raises(error_type, function):
    try:
        function()
    except error_type:
        return True
    return False


def test_vectors_have_length_one():
    index = make_index()
    assert index.total_docs == 3
    assert index.embeddings.shape == (3, len(VOCABULARY))
    assert np.allclose(np.linalg.norm(index.embeddings, axis=1), 1.0)


def test_cosine_ranking():
    index = make_index()
    hits = index.search("quantum", top_k=3)
    assert [hit["chunk_id"] for hit in hits] == ["D1", "D2", "D3"]
    assert close(hits[0]["score"], 3 / math.sqrt(13))
    assert close(hits[1]["score"], 1 / math.sqrt(2))
    assert close(hits[2]["score"], 0.0)

    hits = index.search("quantum computing", top_k=1)
    assert len(hits) == 1
    assert hits[0]["chunk_id"] == "D2"
    assert close(hits[0]["score"], 1.0)


def test_result_format_matches_other_indexes():
    hit = make_index().search("quantum", top_k=1)[0]
    assert set(hit) == {"chunk_id", "citation", "paper_id", "chunk_index", "title", "score", "text"}
    assert hit["citation"] == "[D1]"
    assert hit["paper_id"] == "paper_001"
    assert hit["text"] == "Quantum quantum physics"
    json.dumps(hit)


def test_ties_are_broken_by_chunk_id():
    chunks = [{"chunk_id": name, "title": "", "text": "quantum"} for name in ["C", "A", "D", "B"]]
    hits = make_index(chunks).search("quantum", top_k=2)
    assert [hit["chunk_id"] for hit in hits] == ["A", "B"]


def test_matches_full_sort_on_random_vectors():
    rng = np.random.default_rng(42)
    vectors = rng.normal(size=(200, 16))
    chunks = [{"chunk_id": f"R{i:03}", "title": "", "text": str(i)} for i in range(200)]
    index = DenseIndex(chunks, encoder=lambda texts: vectors[[int(text) for text in texts]], query_prefix="")

    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    for query_row in range(20):
        expected = np.argsort(-(unit @ unit[query_row]))[:10]
        hits = index.search(str(query_row), top_k=10)
        assert [hit["chunk_id"] for hit in hits] == [f"R{i:03}" for i in expected]


def test_title_and_query_prefix():
    assert make_passage("My Title", "Some passage.") == "My Title\n\nSome passage."
    assert make_passage("My Title", "My Title\n\nAbstract.") == "My Title\n\nAbstract."
    assert make_passage(None, "Some passage.") == "Some passage."

    assert default_query_prefix("BAAI/bge-small-en-v1.5") == BGE_QUERY_PREFIX
    assert default_query_prefix("sentence-transformers/all-MiniLM-L6-v2") == ""

    seen = []

    def recording_encoder(texts):
        seen.append(list(texts))
        return word_count_encoder(texts)

    index = DenseIndex(FIXTURE_CHUNKS[:1], encoder=recording_encoder, query_prefix="find: ")
    index.search("quantum")
    assert seen == [["Quantum Physics\n\nQuantum quantum physics"], ["find: quantum"]]


def test_edge_cases():
    index = make_index()
    assert index.search("   ") == []
    assert index.search("quantum", top_k=0) == []
    assert len(index.search("quantum", top_k=100)) == 3
    assert raises(TypeError, lambda: index.search(["quantum"]))
    assert make_index([]).search("quantum") == []

    assert make_index(FIXTURE_CHUNKS + [{"chunk_id": "EMPTY", "text": " "}]).total_docs == 3
    assert raises(ValueError, lambda: make_index(FIXTURE_CHUNKS + [FIXTURE_CHUNKS[0]]))


def test_build_from_jsonl_and_save_load():
    with tempfile.TemporaryDirectory() as folder:
        tmp_path = Path(folder)
        chunks_file = tmp_path / "chunks.jsonl"
        chunks = [dict(FIXTURE_CHUNKS[0], title="Schrödinger ρ")] + FIXTURE_CHUNKS[1:]
        chunks_file.write_text(
            "\n".join(json.dumps(chunk, ensure_ascii=False) for chunk in chunks) + "\n", encoding="utf-8"
        )

        built = make_index(chunks_file, query_prefix="find: ")
        index_file = tmp_path / "nested" / "dense_index.npz"
        built.save(index_file)

        loaded = DenseIndex(model_name="fake-model", encoder=word_count_encoder)
        loaded.load(index_file)
        assert loaded.model_name == "fake-model"
        assert loaded.query_prefix == "find: "
        assert loaded.doc_metadata["D1"]["title"] == "Schrödinger ρ"
        assert loaded.search("quantum computing") == built.search("quantum computing")

        assert raises(FileNotFoundError, lambda: DenseIndex().load(tmp_path / "missing.npz"))
        assert raises(FileNotFoundError, lambda: DenseIndex().build(tmp_path / "missing.jsonl"))
        assert raises(ValueError, lambda: built.save(tmp_path / "dense_index.json"))


def test_stopped_build_resumes():
    chunks = [{"chunk_id": f"R{i}", "title": "", "text": f"quantum {'physics ' * i}"} for i in range(10)]
    calls = []

    def encoder_that_stops(texts):
        if len(calls) == 2:
            raise KeyboardInterrupt
        calls.append(len(texts))
        return word_count_encoder(texts)

    def counting_encoder(texts):
        calls.append(len(texts))
        return word_count_encoder(texts)

    original_part_size = index_dense.PART_SIZE
    index_dense.PART_SIZE = 4
    try:
        with tempfile.TemporaryDirectory() as folder:
            progress = Path(folder) / "dense_index.progress.npz"
            stopped = DenseIndex(model_name="fake-model", encoder=encoder_that_stops)
            assert raises(KeyboardInterrupt, lambda: stopped.build(chunks, progress))
            assert calls == [4, 4]

            calls.clear()
            resumed = DenseIndex(model_name="fake-model", encoder=counting_encoder)
            resumed.build(chunks, progress)
            assert calls == [2]
            assert np.array_equal(resumed.embeddings, make_index(chunks).embeddings)

            calls.clear()
            DenseIndex(model_name="fake-model", encoder=counting_encoder).build(chunks[1:], progress)
            assert calls == [4, 4, 1]
            calls.clear()
            DenseIndex(model_name="other-model", encoder=counting_encoder).build(chunks[1:], progress)
            assert calls == [4, 4, 1]
    finally:
        index_dense.PART_SIZE = original_part_size


def test_load_rejects_other_index_files():
    with tempfile.TemporaryDirectory() as folder:
        fake_json = Path(folder) / "bm25_index.json"
        fake_json.write_text(json.dumps({"model": "bm25"}), encoding="utf-8")
        assert raises(ValueError, lambda: DenseIndex().load(fake_json))

        fake_npz = Path(folder) / "other.npz"
        np.savez(fake_npz, something=np.zeros(3))
        assert raises(ValueError, lambda: DenseIndex().load(fake_npz))


def test_rejects_vectors_of_another_size():
    index = make_index()
    index._encoder = lambda texts: np.ones((len(texts), 7), dtype=np.float32)
    assert raises(ValueError, lambda: index.search("quantum"))


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
    print("All dense index and search tests passed!")
