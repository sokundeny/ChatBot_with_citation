"""Hybrid search with both indexes in Qdrant: BM25 and dense search run there, then RRF combines them.

Results have the same keys as HybridSearcher's, so the chatbot works with either. Build the index first:
    python scripts/index_qdrant.py --build
Then, from the backend folder:
    python -m app.services.qdrant_search --query "how does noise destroy entanglement?"
"""
import argparse
from contextlib import nullcontext
import sys

from ..config import qdrant_settings
from .hybrid_search import CANDIDATES, format_search_results, reciprocal_rank_fusion  # also finds the scripts

from index_qdrant import QdrantIndex, open_client


class QdrantSearcher:
    def __init__(self, index: QdrantIndex, bm25_weight: float = 1.0, dense_weight: float = 1.0):
        self.index = index
        self.weights = {"bm25": bm25_weight, "dense": dense_weight}
        index.settings  # stop at start-up, not at the first question, when the collection is missing

    @classmethod
    def from_settings(cls, **options):
        settings = qdrant_settings()
        client = open_client(settings["url"], settings["path"], settings["api_key"])
        return cls(QdrantIndex(client, settings["collection"], exact=settings["exact"]), **options)

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        if not query.strip() or top_k < 1:
            return []
        candidates = max(CANDIDATES, top_k)
        use_bm25, use_dense = self.weights["bm25"] > 0, self.weights["dense"] > 0
        # The embedding model handles one question at a time. A Qdrant server can answer many searches
        # at once, but local mode cannot.
        query_vector = None
        if use_dense:
            with self.index.lock:
                query_vector = self.index.encode_query(query)
        with self.index.lock if self.index.local else nullcontext():
            rankings = {
                "bm25": self.index.search_bm25(query, top_k=candidates) if use_bm25 else [],
                "dense": self.index.search_vector(query_vector, top_k=candidates) if use_dense else [],
            }
        return reciprocal_rank_fusion(rankings, self.weights)[:top_k]


def main():
    # Windows cannot print symbols like "ρ" to a file or pipe without this
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--query", required=True, help="Question to search for")
    parser.add_argument("--top-k", type=int, default=5, help="Number of results (default: 5)")
    parser.add_argument("--bm25-weight", type=float, default=1.0, help="0 turns BM25 off (default: 1)")
    parser.add_argument("--dense-weight", type=float, default=1.0, help="0 turns dense search off (default: 1)")
    args = parser.parse_args()
    if args.bm25_weight < 0 or args.dense_weight < 0:
        parser.error("weights must be 0 or more")

    searcher = QdrantSearcher.from_settings(bm25_weight=args.bm25_weight, dense_weight=args.dense_weight)
    format_search_results(searcher.search(args.query, top_k=args.top_k), args.query)


if __name__ == "__main__":
    main()
