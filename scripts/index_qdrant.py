"""Qdrant index for both BM25 and dense search over paper chunks.

Qdrant stores every chunk once, with two vectors and its citation details:
  - "dense": the chunk's embedding (the same model as index_dense.py)
  - "bm25":  a sparse vector with one weight per stemmed word of the chunk
  - payload: chunk_id, paper_id, chunk_index, title, text

Our own BM25 method (index_bm25.py) decides the numbers; Qdrant only multiplies and adds them:
  - document weight of term t in chunk d (computed here, when the chunk is stored):
        tf_part(t, d) = tf * (k1 + 1) / (tf + k1 * (1 - b + b * |d| / avgdl))
  - query weight of term t: how many times t is in the question (computed here, at search time)
  - IDF(t) = ln(1 + (N - DF(t) + 0.5) / (DF(t) + 0.5)), computed by Qdrant ("idf" modifier); the same
    formula as index_bm25.py
  - score = sum over query terms of  query weight * IDF(t) * tf_part(t, d)  = our BM25 score

Words become sparse-vector positions through a 32-bit hash of the stem, so no vocabulary file is needed.
k1, b, the average chunk length and the embedding model are saved in the collection's metadata.

Start Qdrant (see docker-compose.yml), then:
    python scripts/index_qdrant.py --build                      # reuses the vectors of data/dense_index.npz
    python scripts/index_qdrant.py --query "how does noise destroy entanglement?"
    python scripts/index_qdrant.py --add data/new.chunks.jsonl  # add or update chunks, no rebuild
Without QDRANT_URL in .env, the index is kept in the data/qdrant folder (local mode, for development).
"""
import argparse
from collections import Counter
import hashlib
import json
import math
import re
from pathlib import Path
import sys
import threading
import uuid

import numpy as np
from qdrant_client import QdrantClient, models

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from index_bm25 import DEFAULT_B, DEFAULT_K1
from index_dense import (DEFAULT_BATCH_SIZE, DEFAULT_CHUNKS, DEFAULT_INDEX as DEFAULT_DENSE_INDEX, DEFAULT_MODEL,
                         PART_SIZE, DenseIndex, make_passage)
from preprocess import tokenize

DEFAULT_COLLECTION = "chunks"
DEFAULT_PATH = PROJECT_ROOT / "data" / "qdrant"
DENSE = "dense"
BM25 = "bm25"
TERM_HASH = "blake2b-32"
UPLOAD_BATCH = 256
SNIPPET_LENGTH = 220
# Fixed namespace, so a chunk_id always becomes the same point id and storing it again replaces it
POINT_NAMESPACE = uuid.UUID("6f1b6f5e-2a4c-4c1e-9d1e-6a0d2b5f9c11")


def term_id(term: str) -> int:
    """Position of a stemmed word in the sparse vectors: "entangl" -> a fixed number below 2**32."""
    return int.from_bytes(hashlib.blake2b(term.encode("utf-8"), digest_size=4).digest(), "big")


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(POINT_NAMESPACE, chunk_id))


def term_counts(tokens: list[str]) -> dict[int, int]:
    """Count each term, keyed by its position. Two different words must not share a position."""
    counts, owners = {}, {}
    for term, count in Counter(tokens).items():
        position = term_id(term)
        if owners.setdefault(position, term) != term:
            raise ValueError(f"The words {owners[position]!r} and {term!r} have the same hash. "
                             "Change TERM_HASH and rebuild.")
        counts[position] = count
    return counts


def bm25_document_vector(tokens: list[str], k1: float, b: float, avg_doc_length: float) -> models.SparseVector:
    length_norm = 1.0 - b + b * len(tokens) / avg_doc_length
    counts = term_counts(tokens)
    return models.SparseVector(
        indices=list(counts),
        values=[tf * (k1 + 1.0) / (tf + k1 * length_norm) for tf in counts.values()],
    )


def bm25_query_vector(tokens: list[str]) -> models.SparseVector:
    counts = term_counts(tokens)
    return models.SparseVector(indices=list(counts), values=[float(count) for count in counts.values()])


def read_chunks(chunks_input):
    """Chunks from a JSONL file or a list. Chunks without text or tokens cannot be searched both ways."""
    if isinstance(chunks_input, (str, Path)):
        path = Path(chunks_input)
        if not path.exists():
            raise FileNotFoundError(f"Chunks file not found at: {path}")
        with path.open(encoding="utf-8") as lines:
            records = [json.loads(line) for line in lines if line.strip()]
    else:
        records = list(chunks_input)

    chunks, seen = [], set()
    for record in records:
        if not (record.get("text") or "").strip() or not record.get("tokens"):
            continue
        if record["chunk_id"] in seen:
            raise ValueError(f"Duplicate chunk_id found: {record['chunk_id']}")
        seen.add(record["chunk_id"])
        chunks.append(record)
    return chunks


def open_client(url: str | None = None, path: Path | None = DEFAULT_PATH, api_key: str | None = None) -> QdrantClient:
    """A Qdrant server when url is given, otherwise local mode in a folder (or ":memory:")."""
    if url:
        # On Windows, "localhost" is tried over IPv6 first and every request waits ~2 s before falling back
        # to IPv4, where Docker publishes Qdrant
        url = re.sub(r"^(https?://)localhost(?=[:/]|$)", r"\g<1>127.0.0.1", url.strip())
        return QdrantClient(url=url, api_key=api_key or None)
    if str(path) == ":memory:":
        return QdrantClient(":memory:")
    Path(path).mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(path))


def is_local(client: QdrantClient) -> bool:
    """Local mode searches every vector anyway, and is not safe to use from several threads at once."""
    options = client.init_options
    return bool(options.get("path")) or options.get("location") == ":memory:"


class QdrantIndex:
    def __init__(self, client: QdrantClient, collection: str = DEFAULT_COLLECTION, encoder=None,
                 batch_size: int = DEFAULT_BATCH_SIZE, exact: bool = True):
        self.client = client
        self.collection = collection
        self.encoder = encoder          # texts -> vectors; None loads the model named in the metadata
        self.batch_size = batch_size
        self.exact = exact              # compare the question with every vector, like index_dense.py
        self.local = is_local(client)
        self.lock = threading.Lock()    # the embedding model handles one request at a time
        self._dense = None
        self._settings = None

    # ---------------------------------------------------------------- settings and embeddings

    @property
    def settings(self) -> dict:
        """k1, b, average chunk length and embedding model, saved when the index was built."""
        if self._settings is None:
            if not self.client.collection_exists(self.collection):
                raise FileNotFoundError(f"Qdrant has no collection {self.collection!r}. "
                                        "Build it first: python scripts/index_qdrant.py --build")
            self._settings = self.client.get_collection(self.collection).config.metadata or {}
            if self._settings.get("term_hash") != TERM_HASH:
                raise ValueError(f"Collection {self.collection!r} was not built by index_qdrant.py.")
        return self._settings

    def dense_model(self, model_name: str, query_prefix: str | None = None) -> DenseIndex:
        """DenseIndex is only used here to load the model and turn text into normalized vectors."""
        if self._dense is None or self._dense.model_name != model_name:
            self._dense = DenseIndex(model_name=model_name, query_prefix=query_prefix,
                                     encoder=self.encoder, batch_size=self.batch_size)
        return self._dense

    def embed_chunks(self, chunks: list[dict], model_name: str, reuse: dict[str, np.ndarray]) -> list[np.ndarray]:
        dense = self.dense_model(model_name)
        vectors = [reuse.get(chunk["chunk_id"]) for chunk in chunks]
        missing = [i for i, vector in enumerate(vectors) if vector is None]
        if missing:
            print(f"[*] Embedding {len(missing)} chunks with {model_name}...", flush=True)
        for start in range(0, len(missing), PART_SIZE):
            part = missing[start:start + PART_SIZE]
            encoded = dense.encode([make_passage(chunks[i].get("title"), chunks[i]["text"]) for i in part])
            for i, vector in zip(part, encoded):
                vectors[i] = vector
            if len(missing) > PART_SIZE:
                print(f"    Embedded {min(start + PART_SIZE, len(missing))} of {len(missing)} chunks", flush=True)
        return vectors

    # ---------------------------------------------------------------- building

    def build(self, chunks_input, model_name: str = DEFAULT_MODEL, k1: float = DEFAULT_K1, b: float = DEFAULT_B,
              dense_index_path: Path | None = None):
        """Replace the collection with these chunks. Vectors of a dense index file are reused when it matches."""
        chunks = read_chunks(chunks_input)
        if not chunks:
            raise ValueError("No chunks with text and tokens to index.")
        term_counts([term for chunk in chunks for term in set(chunk["tokens"])])  # no two words share a hash

        reuse = {}
        if dense_index_path and Path(dense_index_path).exists():
            saved = DenseIndex()
            saved.load(dense_index_path)
            if saved.model_name == model_name:
                reuse = dict(zip(saved.chunk_ids, saved.embeddings))
                print(f"    -> Reusing {len(reuse)} vectors; only new chunks are embedded.")
            else:
                print(f"[!] {dense_index_path} was made with {saved.model_name}, not {model_name}: not reused.")
        vectors = self.embed_chunks(chunks, model_name, reuse)

        settings = {
            "term_hash": TERM_HASH,
            "k1": k1,
            "b": b,
            "avg_doc_length": sum(len(chunk["tokens"]) for chunk in chunks) / len(chunks),
            "embedding_model": model_name,
            "query_prefix": self.dense_model(model_name).query_prefix,
        }
        print(f"[*] Creating Qdrant collection {self.collection!r}...")
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            self.collection,
            vectors_config={DENSE: models.VectorParams(size=len(vectors[0]), distance=models.Distance.COSINE)},
            # One shard, so IDF is counted over all chunks
            sparse_vectors_config={BM25: models.SparseVectorParams(modifier=models.Modifier.IDF)},
            shard_number=1,
            metadata=settings,
        )
        if not self.local:  # payload indexes only exist on a server
            self.client.create_payload_index(self.collection, "paper_id", models.PayloadSchemaType.KEYWORD)
        self._settings = None
        self.upload(chunks, vectors, settings)

    def add(self, chunks_input):
        """Add new chunks, or replace chunks with the same chunk_id. The saved average length is kept."""
        settings = self.settings
        chunks = read_chunks(chunks_input)
        if not chunks:
            return
        vectors = self.embed_chunks(chunks, settings["embedding_model"], {})
        self.upload(chunks, vectors, settings)

    def upload(self, chunks: list[dict], vectors: list[np.ndarray], settings: dict):
        for start in range(0, len(chunks), UPLOAD_BATCH):
            points = []
            for chunk, vector in zip(chunks[start:start + UPLOAD_BATCH], vectors[start:start + UPLOAD_BATCH]):
                sparse = bm25_document_vector(chunk["tokens"], settings["k1"], settings["b"], settings["avg_doc_length"])
                points.append(models.PointStruct(
                    id=point_id(chunk["chunk_id"]),
                    vector={DENSE: np.asarray(vector, dtype=np.float32).tolist(), BM25: sparse},
                    payload={
                        "chunk_id": chunk["chunk_id"],
                        "paper_id": chunk.get("paper_id"),
                        "chunk_index": chunk.get("chunk_index"),
                        "title": chunk.get("title"),
                        "text": chunk["text"],
                    },
                ))
            self.client.upsert(self.collection, points, wait=True)
            print(f"    Stored {min(start + UPLOAD_BATCH, len(chunks))} of {len(chunks)} chunks", flush=True)

    # ---------------------------------------------------------------- searching

    def _query(self, query, using: str, top_k: int, search_params=None) -> list[dict]:
        points = self.client.query_points(self.collection, query=query, using=using, limit=top_k,
                                          search_params=None if self.local else search_params,
                                          with_payload=True).points
        # Equal scores are ordered by chunk_id, as in index_bm25.py and index_dense.py. Scores are rounded
        # first: Qdrant computes in float32, so equal scores can differ in the last digits.
        points = sorted(points, key=lambda point: (-round(point.score, 6), point.payload["chunk_id"]))
        return [{
            "chunk_id": point.payload["chunk_id"],
            "citation": f"[{point.payload['chunk_id']}]",
            "paper_id": point.payload.get("paper_id"),
            "chunk_index": point.payload.get("chunk_index"),
            "title": point.payload.get("title"),
            "score": round(point.score, 6),
            "text": point.payload.get("text", ""),
        } for point in points]

    def search_bm25(self, query: str, top_k: int = 5) -> list[dict]:
        tokens = tokenize(query)
        if not tokens or top_k < 1:
            return []
        self.settings  # fails clearly when the collection is missing
        return self._query(bm25_query_vector(tokens), BM25, top_k)

    def encode_query(self, query: str) -> np.ndarray:
        settings = self.settings
        dense = self.dense_model(settings["embedding_model"], settings["query_prefix"])
        return dense.encode([dense.query_prefix + query.strip()])[0]

    def search_dense(self, query: str, top_k: int = 5) -> list[dict]:
        if not query.strip() or top_k < 1:
            return []
        return self.search_vector(self.encode_query(query), top_k)

    def search_vector(self, query_vector: np.ndarray, top_k: int = 5) -> list[dict]:
        """Dense search with a question that is already embedded."""
        return self._query(np.asarray(query_vector, dtype=np.float32).tolist(), DENSE, top_k,
                           models.SearchParams(exact=self.exact))

    def summary(self):
        settings = self.settings
        print("\n" + "=" * 60)
        print("QDRANT INDEX SUMMARY")
        print("=" * 60)
        print(f"Collection             : {self.collection} ({'local folder' if self.local else 'server'})")
        print(f"Chunks                 : {self.client.count(self.collection).count}")
        print(f"Embedding model        : {settings['embedding_model']}")
        print(f"BM25 k1, b             : {settings['k1']}, {settings['b']}")
        print(f"Average chunk length   : {settings['avg_doc_length']:.2f} tokens")
        print(f"Dense search           : {'exact' if self.exact or self.local else 'approximate (HNSW)'}")
        print("=" * 60 + "\n")


def format_search_results(results: list[dict], title: str):
    print(f"\n{title}")
    if not results:
        print("    No matching documents found.")
    for position, hit in enumerate(results, start=1):
        snippet = hit["text"].strip().replace("\n", " ")
        if len(snippet) > SNIPPET_LENGTH:
            snippet = snippet[:SNIPPET_LENGTH] + "..."
        print(f"[{position}] Score: {hit['score']:.4f} | Citation: {hit['citation']}")
        print(f"    Title  : {hit['title'] or 'Untitled'}")
        print(f"    Passage: {snippet}")


def main():
    # Windows cannot print symbols like "ρ" to a file or pipe without this
    sys.stdout.reconfigure(encoding="utf-8")
    sys.path.insert(0, str(PROJECT_ROOT / "backend"))
    from app.config import qdrant_settings

    defaults = qdrant_settings()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build", action="store_true", help="Replace the collection with all chunks")
    parser.add_argument("--add", type=Path, metavar="CHUNKS", help="Add or update the chunks of this JSONL file")
    parser.add_argument("--query", help="Search with BM25 and dense search")
    parser.add_argument("--verify", action="store_true", help="Print a summary of the collection")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS, help="Chunks JSONL for --build")
    parser.add_argument("--dense-index", type=Path, default=DEFAULT_DENSE_INDEX,
                        help="Reuse the vectors of this dense index with --build (default: data/dense_index.npz)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Embedding model for --build (default: {DEFAULT_MODEL})")
    parser.add_argument("--k1", type=float, default=DEFAULT_K1)
    parser.add_argument("--b", type=float, default=DEFAULT_B)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--url", default=defaults["url"], help="Qdrant server, e.g. http://127.0.0.1:6333 "
                        "(default: QDRANT_URL in .env; without it, local mode in --path)")
    parser.add_argument("--path", type=Path, default=defaults["path"], help="Folder for local mode")
    parser.add_argument("--collection", default=defaults["collection"])
    args = parser.parse_args()

    if not (args.build or args.add or args.query or args.verify):
        parser.print_help()
        return
    if args.k1 < 0 or not 0 <= args.b <= 1 or math.isnan(args.k1):
        parser.error("k1 must be 0 or more, and b between 0 and 1")

    client = open_client(args.url, args.path, defaults["api_key"])
    index = QdrantIndex(client, args.collection, batch_size=args.batch_size, exact=defaults["exact"])
    if args.build:
        print(f"[*] Indexing chunks from {args.chunks}...")
        index.build(args.chunks, args.model, args.k1, args.b, args.dense_index)
    if args.add:
        print(f"[*] Adding chunks from {args.add}...")
        index.add(args.add)
    if args.build or args.add or args.verify:
        index.summary()
    if args.query:
        format_search_results(index.search_bm25(args.query, args.top_k), f"BM25 results for \"{args.query}\"")
        format_search_results(index.search_dense(args.query, args.top_k), f"Dense results for \"{args.query}\"")


if __name__ == "__main__":
    main()
