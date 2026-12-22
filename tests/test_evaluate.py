import json
import math
from pathlib import Path
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from datetime import datetime

from evaluate import (DEFAULT_QUESTIONS, PROJECT_ROOT as EVAL_ROOT, first_rank, project_path, read_questions,
                      results_path, run, save_results, score_ranks, summarize)


def test_first_rank():
    results = [{"chunk_id": "a#1", "paper_id": "a"}, {"chunk_id": "b#0", "paper_id": "b"}, {"chunk_id": "b#3", "paper_id": "b"}]
    assert first_rank(results, "chunk_id", "b#3") == 3
    assert first_rank(results, "paper_id", "b") == 2
    assert first_rank(results, "chunk_id", "c#0") is None


def test_metrics():
    scores = score_ranks([1, 4, None, 11], [1, 2, 7, 1], ks=(1, 6))
    assert scores["Hit@1"] == 0.25 and scores["Hit@6"] == 0.5
    assert math.isclose(scores["MRR@10"], (1 + 1 / 4) / 4)  # rank 11 is outside the top 10
    assert math.isclose(scores["nDCG@10"], (1 + 1 / math.log2(5)) / 4)
    assert scores["Paper@1"] == 0.5 and scores["Paper@6"] == 0.75


def test_run_and_summarize_by_type():
    questions = [{"id": "q1", "type": "keyword", "question": "x", "chunk_id": "a#0", "paper_id": "a"},
                 {"id": "q2", "type": "paraphrase", "question": "y", "chunk_id": "b#1", "paper_id": "b"}]

    def search(question, top_k):
        return [{"chunk_id": "b#0", "paper_id": "b"}, {"chunk_id": "a#0", "paper_id": "a"}][:top_k]

    summary = summarize(run(search, questions))
    assert summary["all"]["questions"] == 2 and summary["all"]["Hit@3"] == 0.5
    assert summary["keyword"]["MRR@10"] == 0.5
    assert summary["paraphrase"]["Hit@10"] == 0 and summary["paraphrase"]["Paper@1"] == 1


def test_read_questions_fills_in_paper_and_type(tmp_path):
    path = tmp_path / "q.jsonl"
    path.write_text(json.dumps({"id": "q1", "question": "x", "chunk_id": "arxiv:1#2"}) + "\n", encoding="utf-8")
    assert read_questions(path) == [{"id": "q1", "question": "x", "chunk_id": "arxiv:1#2",
                                     "type": "other", "paper_id": "arxiv:1"}]
    path.write_text(json.dumps({"id": "q1", "question": "x"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="chunk_id"):
        read_questions(path)


def test_the_question_set_is_well_formed():
    questions = read_questions(DEFAULT_QUESTIONS)
    assert len({q["id"] for q in questions}) == len(questions) >= 50
    assert {q["type"] for q in questions} == {"keyword", "paraphrase"}
    assert all(q["chunk_id"].startswith(q["paper_id"] + "#") for q in questions)


def test_results_are_saved_with_date_and_backend(tmp_path):
    path = results_path("qdrant", datetime(2026, 12, 22, 15, 30, 12), folder=tmp_path / "results")
    assert path == tmp_path / "results" / "2026-12-22_153012_qdrant.json"
    save_results(path, {"backend": "qdrant", "ranks": {"hybrid": [{"id": "q1", "chunk_rank": 2}]}})
    assert json.loads(path.read_text(encoding="utf-8"))["ranks"]["hybrid"][0]["chunk_rank"] == 2


def test_project_path():
    assert project_path(DEFAULT_QUESTIONS) == "eval/questions.jsonl"
    assert project_path(EVAL_ROOT.parent) == str(EVAL_ROOT.parent)
