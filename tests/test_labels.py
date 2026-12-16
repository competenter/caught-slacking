from pathlib import Path

import numpy as np
import pytest

from slacking.labels import (
    load_train,
    mask_to_segments,
    n_steps,
    oracle_f1,
    segments_to_coverage,
    step_weights,
)

TRAIN = Path(__file__).resolve().parent.parent / "train.json"


def test_n_steps_and_partial_last_step():
    assert n_steps(10.0) == 20
    assert n_steps(10.2) == 21
    w = step_weights(10.2)
    assert len(w) == 21 and w[-1] == pytest.approx(0.2, abs=1e-6) and w[0] == 0.5
    assert w.sum() == pytest.approx(10.2, abs=1e-5)


def test_coverage_fractions():
    cov = segments_to_coverage([(0.25, 1.25)], duration=3.0)
    assert cov[:3].tolist() == pytest.approx([0.5, 1.0, 0.5])
    assert cov[3:].sum() == 0


def test_segment_beyond_duration_is_clipped():
    cov = segments_to_coverage([(1.0, 99.0)], duration=2.0)
    assert len(cov) == 4 and cov.tolist() == [0, 0, 1, 1]


def test_mask_to_segments_roundtrip():
    mask = np.array([0, 1, 1, 0, 0, 1], dtype=bool)
    assert mask_to_segments(mask, duration=3.0) == [(0.5, 1.5), (2.5, 3.0)]


def test_mask_to_segments_clips_to_duration():
    mask = np.array([1, 1, 1], dtype=bool)
    assert mask_to_segments(mask, duration=1.2) == [(0.0, 1.2)]


@pytest.mark.skipif(not TRAIN.exists(), reason="train.json not present")
def test_oracle_matches_research_plan():
    videos = load_train(TRAIN)
    score = oracle_f1(videos, step=0.5)
    assert score == pytest.approx(0.985, abs=0.002), score
