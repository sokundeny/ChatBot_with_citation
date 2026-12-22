import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from compare_methods import METRICS, compare


def test_equal_methods_show_no_difference():
    scores = np.array([1.0, 0.5, 0.0, 0.25] * 5)
    assert compare(scores, scores) == (0, 0, 0, 1)


def test_clear_improvement_is_significant():
    mean, low, high, p = compare(np.zeros(20), np.ones(20))
    assert (mean, low, high) == (1, 1, 1)
    assert p < 0.001


def test_metrics_from_rank():
    assert METRICS["MRR@10"](4) == 0.25 and METRICS["MRR@10"](None) == 0
    assert METRICS["Hit@6"](6) == 1 and METRICS["Hit@6"](7) == 0 and METRICS["Hit@6"](None) == 0
