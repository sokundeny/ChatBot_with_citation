"""Hybrid search: combine BM25 (matches words) and dense search (matches meaning).

BM25 and cosine scores are on different scales, so they cannot be added. Reciprocal Rank Fusion (RRF)
uses only each chunk's position in the two result lists:

    RRF(chunk) = sum over the lists that contain it of  weight / (k + rank)      (rank starts at 1)

A chunk that both searches rank high wins. k = 60 is the usual value; a larger k makes the difference
between the top ranks smaller.

Build both indexes first, from the same chunks file:
    python scripts/index_bm25.py --build
    python scripts/index_dense.py --build

Then, from the backend folder:
    python -m app.services.hybrid_search --query "how does noise destroy entanglement?"
"""
import argparse
import sys
import threading
from pathlib import Path

from ..config import SCRIPTS_FOLDER

# The index classes live next to the scripts that build the indexes
sys.path.insert(0, str(SCRIPTS_FOLDER))

from index_bm25 import DEFAULT_INDEX as DEFAULT_BM25_INDEX, BM25Index
from index_dense import DEFAULT_INDEX as DEFAULT_DENSE_INDEX, DenseIndex

RRF_K = 60
CANDIDATES = 50  # results taken from each search before they are combined
SNIPPET_LENGTH = 220


def reciprocal_rank_fusion(rankings: dict[str, list[dict]], weights: dict[str, float] | None = None,
                           k: int = RRF_K) -> list[dict]:
    """Combine ranked result lists, e.g. {"bm25": [...], "dense": [...]}, into one list, best first.

    Each result keeps its usual keys; "score" becomes the RRF score, and "ranks" tells where each
    search placed the chunk, e.g. {"bm25": 3, "dense": 1}.
    """
    combined = {}
    for name, hits in rankings.items():
        weight = 1.0 if weights is None else weights[name]
        if weight == 0:
            continue
        for rank, hit in enumerate(hits, start=1):
            entry = combined.setdefault(hit["chunk_id"], {**hit, "score": 0.0, "ranks": {}})
            entry["score"] += weight / (k + rank)
            entry["ranks"][name] = rank
    # Equal scores are ordered by chunk_id, so results are always the same
    return sorted(combined.values(), key=lambda hit: (-hit["score"], hit["chunk_id"]))


class HybridSearcher:
    def __init__(self, bm25: BM25Index, dense: DenseIndex, bm25_weight: float = 1.0, dense_weight: float = 1.0):
        # Indexes built from different chunk files would cite text that the other one does not have
        if set(bm25.doc_metadata) != set(dense.doc_metadata):
            raise ValueError("The BM25 and dense indexes contain different chunks. "
                             "Rebuild both from the same chunks file.")
        self.bm25 = bm25
        self.dense = dense
        self.weights = {"bm25": bm25_weight, "dense": dense_weight}
        self.lock = threading.Lock()  # browser tabs can search at once; the embedding model handles one at a time

    @classmethod
    def from_files(cls, bm25_path: Path = DEFAULT_BM25_INDEX, dense_path: Path = DEFAULT_DENSE_INDEX, **options):
        bm25, dense = BM25Index(), DenseIndex()
        bm25.load(bm25_path)
        dense.load(dense_path)
        return cls(bm25, dense, **options)

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        if not query.strip() or top_k < 1:
            return []
        candidates = max(CANDIDATES, top_k)
        with self.lock:
            rankings = {
                "bm25": self.bm25.search(query, top_k=candidates),
                "dense": self.dense.search(query, top_k=candidates),
            }
        return reciprocal_rank_fusion(rankings, self.weights)[:top_k]


def format_search_results(results: list[dict], query: str):
    print("\n" + "=" * 70)
    print(f"HYBRID SEARCH RESULTS FOR: \"{query}\"")
    print("=" * 70)
    if not results:
        print("No matching documents found.")
    for position, hit in enumerate(results, start=1):
        ranks = ", ".join(f"{name} #{hit['ranks'][name]}" if name in hit["ranks"] else f"{name} -"
                          for name in ("bm25", "dense"))
        snippet = hit["text"].strip().replace("\n", " ")
        if len(snippet) > SNIPPET_LENGTH:
            snippet = snippet[:SNIPPET_LENGTH] + "..."
        print(f"\n[{position}] Score: {hit['score']:.5f} ({ranks}) | Citation: {hit['citation']}")
        print(f"    Title  : {hit['title'] or 'Untitled'}")
        print(f"    Passage: {snippet}")
    print("\n" + "=" * 70 + "\n")


def main():
    # Windows cannot print symbols like "ρ" to a file or pipe without this
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--query", required=True, help="Question to search for")
    parser.add_argument("--top-k", type=int, default=5, help="Number of results (default: 5)")
    parser.add_argument("--bm25-index", type=Path, default=DEFAULT_BM25_INDEX)
    parser.add_argument("--dense-index", type=Path, default=DEFAULT_DENSE_INDEX)
    parser.add_argument("--bm25-weight", type=float, default=1.0, help="0 turns BM25 off (default: 1)")
    parser.add_argument("--dense-weight", type=float, default=1.0, help="0 turns dense search off (default: 1)")
    args = parser.parse_args()
    if args.bm25_weight < 0 or args.dense_weight < 0:
        parser.error("weights must be 0 or more")

    searcher = HybridSearcher.from_files(args.bm25_index, args.dense_index,
                                         bm25_weight=args.bm25_weight, dense_weight=args.dense_weight)
    format_search_results(searcher.search(args.query, top_k=args.top_k), args.query)


if __name__ == "__main__":
    main()
