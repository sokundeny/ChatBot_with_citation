"""Measure how well TF-IDF, BM25, dense and hybrid search find the right passage.

Each test question in eval/questions.jsonl was written for one chunk, so that chunk is the right answer:
    {"id": "q12", "type": "keyword", "question": "...", "chunk_id": "arxiv:0704.0373#58", "paper_id": "arxiv:0704.0373"}
"keyword" questions use the paper's own terms; "paraphrase" questions say the same thing in other words.

Metrics (higher is better, 1 = perfect):
  Hit@k       share of questions whose chunk is in the top k results (the chatbot reads the top 6)
  MRR@10      average of 1 / rank of the chunk, 0 if it is not in the top 10
  nDCG@10     like MRR, but lower ranks lose less: 1 / log2(rank + 1)
  Paper@k     share of questions with any chunk of the right paper in the top k

Run from the project folder:
    python scripts/evaluate.py                       # indexes from the files
    python scripts/evaluate.py --backend qdrant      # indexes in Qdrant (see README)
Every run is saved to reports/results/<date>_<time>_<backend>.json, with all metrics and each question's rank,
so runs can be compared later. --output chooses another file; --no-save saves nothing.
TF-IDF is only a baseline for comparison: it is always read from data/tfidf_index.json
(python scripts/index_tfidf.py --build), also with --backend qdrant.
"""
import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import subprocess
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_QUESTIONS = PROJECT_ROOT / "eval" / "questions.jsonl"
RESULTS_FOLDER = PROJECT_ROOT / "reports" / "results"
KS = (1, 3, 6, 10)
DEPTH = 10  # results looked at per question
METHODS = ("tfidf", "bm25", "dense", "hybrid")


def read_questions(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as lines:
        questions = [json.loads(line) for line in lines if line.strip()]
    for question in questions:
        missing = {"id", "question", "chunk_id"} - set(question)
        if missing:
            raise ValueError(f"Question {question.get('id', '?')} has no {', '.join(sorted(missing))}.")
        question.setdefault("type", "other")
        question.setdefault("paper_id", question["chunk_id"].split("#")[0])
    return questions


def first_rank(results: list[dict], key: str, value: str) -> int | None:
    """Position (from 1) of the first result whose key equals value; None if it is not there."""
    for rank, hit in enumerate(results, start=1):
        if hit.get(key) == value:
            return rank
    return None


def score_ranks(chunk_ranks: list[int | None], paper_ranks: list[int | None], ks=KS) -> dict:
    """Average the metrics over questions, from the rank of each question's chunk and paper."""
    count = len(chunk_ranks)
    if count == 0:
        return {}
    scores = {}
    for k in ks:
        scores[f"Hit@{k}"] = sum(rank is not None and rank <= k for rank in chunk_ranks) / count
    scores["MRR@10"] = sum(1 / rank for rank in chunk_ranks if rank is not None and rank <= 10) / count
    scores["nDCG@10"] = sum(1 / math.log2(rank + 1) for rank in chunk_ranks if rank is not None and rank <= 10) / count
    for k in (1, 6):
        scores[f"Paper@{k}"] = sum(rank is not None and rank <= k for rank in paper_ranks) / count
    return scores


def run(search, questions: list[dict], depth: int = DEPTH) -> list[dict]:
    """Search every question; returns the rank of its chunk and paper, and the time taken."""
    rows = []
    for question in questions:
        start = time.perf_counter()
        results = search(question["question"], top_k=depth)
        seconds = time.perf_counter() - start
        rows.append({
            "id": question["id"],
            "type": question["type"],
            "chunk_rank": first_rank(results, "chunk_id", question["chunk_id"]),
            "paper_rank": first_rank(results, "paper_id", question["paper_id"]),
            "seconds": seconds,
        })
    return rows


def summarize(rows: list[dict], ks=KS) -> dict:
    """Metrics for all questions and for each question type."""
    groups = {"all": rows}
    for row in rows:
        groups.setdefault(row["type"], []).append(row)
    return {name: {"questions": len(group),
                   **score_ranks([r["chunk_rank"] for r in group], [r["paper_rank"] for r in group], ks)}
            for name, group in groups.items()}


def results_path(backend: str, when: datetime, folder: Path = RESULTS_FOLDER) -> Path:
    """reports/results/2026-12-22_153012_files.json; seconds in the name, so runs never overwrite each other."""
    return folder / f"{when:%Y-%m-%d_%H%M%S}_{backend}.json"


def code_version() -> str | None:
    """The Git commit the run used, with "+changes" when files were edited since; None without Git."""
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, capture_output=True,
                                text=True, check=True).stdout.strip()
        changed = subprocess.run(["git", "status", "--porcelain"], cwd=PROJECT_ROOT, capture_output=True,
                                 text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return f"{commit}+changes" if changed else commit


def project_path(path: Path) -> str:
    """The path relative to the project folder when it is inside it, so results read the same on any computer."""
    path = Path(path).resolve()
    return path.relative_to(PROJECT_ROOT).as_posix() if path.is_relative_to(PROJECT_ROOT) else str(path)


def save_results(path: Path, record: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def make_searches(backend: str) -> dict:
    """The searches of one backend, each called as search(question, top_k=...)."""
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    sys.path.insert(0, str(PROJECT_ROOT / "backend"))
    from index_tfidf import DEFAULT_INDEX as DEFAULT_TFIDF_INDEX, TFIDFIndex

    if not DEFAULT_TFIDF_INDEX.exists():
        sys.exit(f"{DEFAULT_TFIDF_INDEX} is missing. Build it first: python scripts/index_tfidf.py --build")
    tfidf = TFIDFIndex()
    tfidf.load(DEFAULT_TFIDF_INDEX)
    if backend == "qdrant":
        from app.services.qdrant_search import QdrantSearcher
        searcher = QdrantSearcher.from_settings()
        searches = {"bm25": searcher.index.search_bm25, "dense": searcher.index.search_dense}
    else:
        from app.services.hybrid_search import HybridSearcher
        searcher = HybridSearcher.from_files()
        searches = {"bm25": searcher.bm25.search, "dense": searcher.dense.search}
    return {"tfidf": tfidf.search, **searches, "hybrid": searcher.search}


def print_table(summaries: dict, latency: dict):
    columns = [f"Hit@{k}" for k in KS] + ["MRR@10", "nDCG@10", "Paper@1", "Paper@6"]
    for group in summaries["hybrid"]:
        count = summaries["hybrid"][group]["questions"]
        print(f"\n{group.upper()} QUESTIONS ({count})")
        print(f"{'Method':8}" + "".join(f"{column:>9}" for column in columns) + f"{'ms/q':>8}")
        for method, summary in summaries.items():
            values = "".join(f"{summary[group][column]:9.3f}" for column in columns)
            print(f"{method:8}{values}{latency[method] if group == 'all' else '':>8}")


def main():
    # Windows cannot print symbols like "ρ" to a file or pipe without this
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--backend", choices=("files", "qdrant"), default="files", help="Where the indexes are")
    parser.add_argument("--output", type=Path, help="Save the results to this file instead of reports/results")
    parser.add_argument("--no-save", action="store_true", help="Only print the results")
    args = parser.parse_args()

    started = datetime.now()
    questions = read_questions(args.questions)
    searches = make_searches(args.backend)
    searches["hybrid"]("warm up", top_k=1)  # load the embedding model before timing

    rows, summaries, latency = {}, {}, {}
    for method in METHODS:
        rows[method] = run(searches[method], questions)
        summaries[method] = summarize(rows[method])
        latency[method] = f"{1000 * sum(r['seconds'] for r in rows[method]) / len(questions):.0f}"

    print(f"\nEvaluation of {len(questions)} questions, {args.backend} backend")
    print_table(summaries, latency)
    missed = [r["id"] for r in rows["hybrid"] if r["chunk_rank"] is None]
    print(f"\nHybrid search missed (chunk not in top {DEPTH}): {', '.join(missed) or 'none'}")

    if not args.no_save:
        path = args.output or results_path(args.backend, started)
        save_results(path, {
            "date": started.isoformat(timespec="seconds"),
            "backend": args.backend,
            "code_version": code_version(),
            "questions_file": project_path(args.questions),
            "question_count": len(questions),
            "depth": DEPTH,
            "ms_per_question": {method: float(value) for method, value in latency.items()},
            "summaries": summaries,
            "ranks": rows,
        })
        print(f"Saved to {path}")


if __name__ == "__main__":
    main()
