import argparse
import hashlib
import heapq
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHUNKS = PROJECT_ROOT / "data" / "physics-quant-ph.chunks.jsonl"
DEFAULT_INDEX = PROJECT_ROOT / "data" / "dense_index.npz"
DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_BATCH_SIZE = 8
PART_SIZE = 512
SNIPPET_LENGTH = 220

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def default_query_prefix(model_name: str) -> str:
    is_english_bge = model_name.startswith("BAAI/bge-") and "-en" in model_name
    return BGE_QUERY_PREFIX if is_english_bge else ""


def make_passage(title: str | None, text: str) -> str:
    title = title or ""
    return text if text.startswith(title) else f"{title}\n\n{text}"


def normalize_rows(vectors) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(lengths, 1e-12)


def empty_vectors() -> np.ndarray:
    return np.zeros((0, 0), dtype=np.float32)


def read_chunks(chunks_path: Path):
    if not chunks_path.exists():
        raise FileNotFoundError(f"Chunks file not found at: {chunks_path}")
    with chunks_path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def load_progress(progress_path: Path, identity: str) -> np.ndarray | None:
    if not progress_path.exists():
        return None
    with np.load(progress_path, allow_pickle=False) as saved:
        return saved["embeddings"] if str(saved["identity"]) == identity else None


def save_progress(progress_path: Path, identity: str, embeddings: np.ndarray):
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = progress_path.with_name("tmp-" + progress_path.name)
    np.savez(temporary, embeddings=embeddings, identity=identity)
    temporary.replace(progress_path)


class SentenceTransformerEncoder:
    def __init__(self, model_name: str, batch_size: int = DEFAULT_BATCH_SIZE):
        from sentence_transformers import SentenceTransformer

        print(f"[*] Loading embedding model {model_name} (downloaded on first use)...", flush=True)
        self.model = SentenceTransformer(model_name)
        self.batch_size = batch_size

    def __call__(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            show_progress_bar=False,
        )


class DenseIndexer:
    def __init__(self, chunks=None, model_name: str = DEFAULT_MODEL, query_prefix: str | None = None,
                 encoder=None, batch_size: int = DEFAULT_BATCH_SIZE):
        self.model_name = model_name
        self.query_prefix = default_query_prefix(model_name) if query_prefix is None else query_prefix
        self.batch_size = batch_size
        self._encoder = encoder

        self.chunk_ids = []
        self.embeddings = empty_vectors()
        self.doc_metadata = {}

        if chunks is not None:
            self.build(chunks)

    @property
    def total_docs(self) -> int:
        return len(self.chunk_ids)

    def encode(self, texts: list[str]) -> np.ndarray:
        if self._encoder is None:
            self._encoder = SentenceTransformerEncoder(self.model_name, self.batch_size)
        vectors = normalize_rows(self._encoder(texts))
        if len(vectors) != len(texts):
            raise ValueError(f"Encoder returned {len(vectors)} vectors for {len(texts)} texts.")
        return vectors

    def encode_passages(self, passages: list[str], progress_path: Path | None = None) -> np.ndarray:
        if not passages:
            return empty_vectors()

        total = len(passages)
        identity = hashlib.sha256(json.dumps([self.model_name, passages]).encode("utf-8")).hexdigest()
        embeddings = load_progress(progress_path, identity) if progress_path else None
        if embeddings is not None:
            print(f"[*] Resuming: {len(embeddings)} of {total} chunks were already embedded.", flush=True)

        done = 0 if embeddings is None else len(embeddings)
        for start in range(done, total, PART_SIZE):
            vectors = self.encode(passages[start:start + PART_SIZE])
            embeddings = vectors if embeddings is None else np.concatenate([embeddings, vectors])
            if progress_path:
                save_progress(progress_path, identity, embeddings)
            if total > PART_SIZE:
                print(f"    Embedded {len(embeddings)} of {total} chunks", flush=True)
        return embeddings

    def build(self, chunks_input, progress_path: Path | None = None):
        if isinstance(chunks_input, (str, Path)):
            chunks_input = read_chunks(Path(chunks_input))

        passages = []
        metadata = {}
        for record in chunks_input:
            chunk_id = record["chunk_id"]
            text = record.get("text") or ""
            if not text.strip():
                continue
            if chunk_id in metadata:
                raise ValueError(f"Duplicate chunk_id found: {chunk_id}")

            passages.append(make_passage(record.get("title"), text))
            metadata[chunk_id] = {
                "paper_id": record.get("paper_id"),
                "chunk_index": record.get("chunk_index"),
                "title": record.get("title"),
                "text": text,
            }

        self.embeddings = self.encode_passages(passages, progress_path)
        self.chunk_ids = list(metadata)
        self.doc_metadata = metadata

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        if not isinstance(query, str):
            raise TypeError("query must be a raw string (dense search does not use stemmed tokens).")
        if not query.strip() or self.total_docs == 0 or top_k < 1:
            return []

        query_vector = self.encode([self.query_prefix + query.strip()])[0]
        if len(query_vector) != self.embeddings.shape[1]:
            raise ValueError(f"Query vector has {len(query_vector)} dimensions, but the index has "
                             f"{self.embeddings.shape[1]}. Rebuild the index with the same model.")

        scores = (self.embeddings @ query_vector).tolist()
        best = heapq.nsmallest(top_k, zip(scores, self.chunk_ids), key=lambda item: (-item[0], item[1]))
        return [self._make_result(chunk_id, score) for score, chunk_id in best]

    def _make_result(self, chunk_id: str, score: float) -> dict:
        metadata = self.doc_metadata[chunk_id]
        return {
            "chunk_id": chunk_id,
            "citation": f"[{chunk_id}]",
            "paper_id": metadata["paper_id"],
            "chunk_index": metadata["chunk_index"],
            "title": metadata["title"],
            "score": round(score, 6),
            "text": metadata["text"],
        }

    def save(self, index_path: Path):
        index_path = Path(index_path)
        if index_path.suffix != ".npz":
            raise ValueError("Use a .npz filename for the dense index.")
        index_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"[*] Saving index to {index_path}...")

        info = {
            "model": "dense",
            "version": "1.0",
            "embedding_model": self.model_name,
            "query_prefix": self.query_prefix,
            "total_docs": self.total_docs,
            "chunk_ids": self.chunk_ids,
            "doc_metadata": self.doc_metadata,
        }
        info_bytes = np.frombuffer(json.dumps(info, ensure_ascii=False).encode("utf-8"), dtype=np.uint8)
        np.savez(index_path, embeddings=self.embeddings, info=info_bytes)

        file_size_mb = index_path.stat().st_size / (1024 * 1024)
        print(f"    -> Saved successfully ({file_size_mb:.2f} MB).")

    def load(self, index_path: Path):
        index_path = Path(index_path)
        if not index_path.exists():
            raise FileNotFoundError(f"Index file not found at: {index_path}")
        if index_path.suffix != ".npz":
            raise ValueError(f"{index_path} is not a dense index file.")

        print(f"[*] Loading index from {index_path}...")
        with np.load(index_path, allow_pickle=False) as data:
            if "info" not in data or "embeddings" not in data:
                raise ValueError(f"{index_path} is not a dense index file.")
            info = json.loads(data["info"].tobytes().decode("utf-8"))
            embeddings = data["embeddings"]

        if info["embedding_model"] != self.model_name:
            self._encoder = None
        self.model_name = info["embedding_model"]
        self.query_prefix = info["query_prefix"]
        self.chunk_ids = info["chunk_ids"]
        self.doc_metadata = info["doc_metadata"]
        self.embeddings = embeddings
        print(f"    -> Successfully loaded index: {self.total_docs} chunks, model {self.model_name}.")

    def summary(self):
        print("\n" + "=" * 60)
        print("DENSE INDEX SUMMARY")
        print("=" * 60)
        print(f"Embedding Model        : {self.model_name}")
        print(f"Query Prefix           : {self.query_prefix!r}")
        print(f"Total Chunks (N)       : {self.total_docs}")
        print(f"Vector Dimensions      : {self.embeddings.shape[1]}")
        print(f"Vectors Memory         : {self.embeddings.nbytes / (1024 * 1024):.2f} MB")
        if self.total_docs:
            lengths = np.linalg.norm(self.embeddings, axis=1)
            print(f"Vector Length ||v||    : min={lengths.min():.4f}, max={lengths.max():.4f} (should be 1)")
        print("=" * 60 + "\n")

    def inspect_document(self, chunk_id: str, neighbours: int = 3):
        print(f"\n[Document Verification: '{chunk_id}']")
        if chunk_id not in self.doc_metadata:
            print(f"  Chunk '{chunk_id}' not found in index.")
            return

        metadata = self.doc_metadata[chunk_id]
        row = self.chunk_ids.index(chunk_id)
        vector = self.embeddings[row]
        print(f"  Paper ID     : {metadata['paper_id']}")
        print(f"  Chunk Index  : {metadata['chunk_index']}")
        print(f"  Title        : {metadata['title']}")
        print(f"  Vector       : {np.round(vector[:5], 4).tolist()}... ({len(vector)} numbers)")
        print(f"  Text Snippet : {metadata['text'][:160]}...")

        print("  Closest Chunks:")
        scores = self.embeddings @ vector
        closest = [other for other in np.argsort(-scores) if other != row][:neighbours]
        for other in closest:
            other_id = self.chunk_ids[other]
            title = self.doc_metadata[other_id]["title"] or "No Title"
            print(f"    - {scores[other]:.4f}  {other_id:<25} {title[:50]}")


DenseIndex = DenseIndexer


def format_search_results(results: list[dict], query: str):
    print("\n" + "=" * 70)
    print(f"DENSE SEARCH RESULTS FOR: \"{query}\"")
    print("=" * 70)
    if not results:
        print("No matching documents found.")

    for rank, hit in enumerate(results, start=1):
        snippet = hit["text"].strip().replace("\n", " ")
        if len(snippet) > SNIPPET_LENGTH:
            snippet = snippet[:SNIPPET_LENGTH] + "..."
        print(f"\n[{rank}] Score: {hit['score']:.5f} | Citation: {hit['citation']}")
        print(f"    Title  : {hit['title'] or 'Untitled'}")
        print(f"    Passage: {snippet}")
    print("\n" + "=" * 70 + "\n")


def run_interactive(indexer: DenseIndexer, top_k: int):
    print("\n" + "=" * 60)
    print("INTERACTIVE DENSE CITATION SEARCH")
    print("Type your question/query and press Enter. Type 'exit' to quit.")
    print("=" * 60)
    while True:
        try:
            query = input("\nQuery: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if query.lower() in ("", "exit", "quit", "q"):
            break
        format_search_results(indexer.search(query, top_k=top_k), query)


def build_and_save(indexer: DenseIndexer, chunks_path: Path, index_path: Path):
    print(f"[*] Embedding chunk records from: {chunks_path}...")
    progress_path = index_path.with_suffix(".progress.npz")
    indexer.build(chunks_path, progress_path)
    print(f"    -> Embedded {indexer.total_docs} chunks.")
    indexer.save(index_path)
    progress_path.unlink(missing_ok=True)


def main():
    # Windows cannot print symbols like "ρ" to a file or pipe without this
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Dense (embedding) index and semantic search over paper chunks.")
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS, help="Path to preprocessed chunks JSONL")
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX, help="Path to dense index .npz")
    parser.add_argument("--build", action="store_true", help="Embed all chunks and save the index")
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help=f"Embedding model, only used with --build (default: {DEFAULT_MODEL})")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
                        help=f"Chunks embedded at once (default: {DEFAULT_BATCH_SIZE}; try 32 or more on a GPU)")
    parser.add_argument("--verify", action="store_true", help="Load index and print summary verification")
    parser.add_argument("--doc", type=str, help="Inspect a specific chunk_id (e.g. --doc arxiv:0704.0034#0)")
    parser.add_argument("--query", type=str, help="Query string to search in the index")
    parser.add_argument("--top-k", type=int, default=5, help="Number of top search results to retrieve (default: 5)")
    parser.add_argument("--interactive", action="store_true", help="Start interactive search prompt")
    args = parser.parse_args()

    if not (args.build or args.verify or args.doc or args.query or args.interactive):
        parser.print_help()
        return
    if args.index.suffix != ".npz":
        parser.error("--index must be a .npz file")

    indexer = DenseIndexer(model_name=args.model, batch_size=args.batch_size)
    if args.build:
        build_and_save(indexer, args.chunks, args.index)
    else:
        indexer.load(args.index)

    if args.build or args.verify:
        indexer.summary()
    if args.doc:
        indexer.inspect_document(args.doc)
    if args.query:
        format_search_results(indexer.search(args.query, top_k=args.top_k), args.query)
    if args.interactive:
        run_interactive(indexer, args.top_k)


if __name__ == "__main__":
    main()
